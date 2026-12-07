"""Real-hardware H20 RDMA tests: 1-sided RDMA Read, MR eviction, TCP fallback & speed."""

import ctypes
import gc
import hashlib
import mmap
import os
import secrets
import shutil
import tempfile
import time
import unittest
import uuid
from typing import List, Tuple

import torch
from rtp_llm.resident_weights import ckpt_rdma, store
from rtp_llm.resident_weights.ckpt_reader import CachedShardSource, create_shard_reader
from rtp_llm.resident_weights.ckpt_store import (
    ChunkRef,
    CkptCacheClient,
    CkptCacheDaemon,
    ShardPlan,
    make_file_key,
)
from rtp_llm.resident_weights.test._ckpt_test_util import (
    build_torch_sample_shards,
    stop_daemons,
    sum_pool_stats,
    unique_socket,
    wait_ring_size,
    write_bytes,
)
from rtp_llm.utils import ckpt_file_info
from rtp_llm.utils import database as database_module
from rtp_llm.utils.database import CkptDatabase

_QWEN25_PATH = "/mnt/nas1/hf/Qwen2.5-0.5B-Instruct"


def _sig(t: torch.Tensor) -> Tuple[Tuple[int, ...], torch.dtype, str]:
    raw = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return tuple(t.shape), t.dtype, hashlib.blake2b(raw, digest_size=16).hexdigest()


def _mmap_addr(mm: mmap.mmap) -> int:
    buf_ref = ctypes.c_char.from_buffer(mm)
    addr = ctypes.addressof(buf_ref)
    del buf_ref
    return addr


def _start_cluster(
    tmpdir: str,
    daemons: List[CkptCacheDaemon],
    *,
    transport: str,
    max_cache_bytes: int,
    chunk_threshold_bytes: int,
    sub_chunk_bytes: int,
    prefix: str,
) -> Tuple[List[str], List[CkptCacheDaemon], str]:
    peers_file = os.path.join(tmpdir, f"peers_{prefix}_{uuid.uuid4().hex[:6]}.txt")
    write_bytes(peers_file, b"")
    tok = secrets.token_hex(16)
    sockets = [unique_socket(f"{prefix}{i}") for i in range(4)]
    nodes: List[CkptCacheDaemon] = []
    for i in range(4):
        d = CkptCacheDaemon(
            sockets[i],
            "127.0.0.1",
            0,
            advertise_host="127.0.0.1",
            peers_file=peers_file,
            auth_token=tok,
            allowed_roots=(tmpdir, "/mnt/nas1"),
            transport=transport,
            max_cache_bytes=max_cache_bytes,
            high_watermark=0.98,
            low_watermark=0.85,
            chunk_threshold_bytes=chunk_threshold_bytes,
            sub_chunk_bytes=sub_chunk_bytes,
            heartbeat_interval_s=0.15,
            peer_dead_timeout_s=0.8,
        )
        d.start()
        daemons.append(d)
        nodes.append(d)
    write_bytes(
        peers_file, "".join(f"127.0.0.1:{d.bound_port}\n" for d in nodes).encode()
    )
    wait_ring_size(nodes[0], 4, timeout_s=3.0)
    return sockets, nodes, peers_file


class CkptCacheRdmaHwTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(torch.cuda.is_available(), "CUDA GPU is required on H20_CU13")
        self.tmpdir = tempfile.mkdtemp(prefix="ckpt_rdma_hw_")
        self.daemons: List[CkptCacheDaemon] = []
        ckpt_file_info._FILE_META_CACHE.clear()
        database_module._INDEX_CACHE.clear()
        torch.cuda.empty_cache()

    def tearDown(self) -> None:
        stop_daemons(self.daemons)
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()

    def test_1_rdma_nic_discovery_and_4node_cuda_streaming(self):
        self.assertTrue(ckpt_rdma.is_library_loaded(), "_ckpt_rdma.so failed to load")
        ctx = ckpt_rdma.open_rdma_context()
        self.assertIsNotNone(ctx, "Expected active RDMA NIC on H20_CU13 worker")
        h_tot, h_avail = store._host_memory()
        print(
            f"[ckpt_cache_rdma_hw] dev={ctx.device_name} port={ctx.info.port_num} "
            f"lid={ctx.info.lid} mtu={ctx.info.active_mtu} gid={ctx.info.gid_hex} "
            f"host_tot_gib={h_tot / (1 << 30):.1f} host_avail_gib={h_avail / (1 << 30):.1f}",
            flush=True,
        )
        ctx.close()

        ckpt_dir = os.path.join(self.tmpdir, "syn_ckpt")
        tensors, files = build_torch_sample_shards(ckpt_dir, (4096, 5120))
        moe = tensors["layers.0.moe.w"]
        dense = {k: _sig(v) for k, v in tensors.items() if k != "layers.0.moe.w"}

        sockets, nodes, _ = _start_cluster(
            self.tmpdir,
            self.daemons,
            transport="rdma",
            max_cache_bytes=128 << 20,
            chunk_threshold_bytes=8 << 20,
            sub_chunk_bytes=4 << 20,
            prefix="hrdma",
        )
        for n in nodes:
            self.assertIsNotNone(n._rdma_ctx, f"node {n.peer_id} did not open RDMA")

        alloc_before = torch.cuda.memory_allocated()
        reader = CachedShardSource(CkptCacheClient(sockets[0], 15.0, allow_rdma=True))
        try:
            loaded = dict(
                reader.iter_safetensors(
                    files,
                    "cuda:0",
                    None,
                    {"layers.0.moe.w": "layers.0.exp.{expert_id}.w"},
                )
            )
            torch.cuda.synchronize()
        finally:
            reader.close_all()

        for k, sig in dense.items():
            self.assertEqual(_sig(loaded[k]), sig)
        for e in range(4):
            self.assertEqual(_sig(loaded[f"layers.0.exp.{e}.w"]), _sig(moe[e]))
        del loaded
        gc.collect()
        torch.cuda.empty_cache()
        self.assertEqual(torch.cuda.memory_allocated(), alloc_before)

        st = sum_pool_stats(nodes, ("rdma_hits", "rdma_bytes", "remote_hits"))
        self.assertGreater(st["rdma_hits"], 0)
        self.assertGreater(st["rdma_bytes"], 0)
        self.assertEqual(st["remote_hits"], 0)

    def test_2_rdma_deferred_mr_eviction_and_tcp_fallback(self):
        data0, data1 = os.urandom(2 << 20), os.urandom(2 << 20)
        p0 = write_bytes(os.path.join(self.tmpdir, "c0.safetensors"), data0)
        p1 = write_bytes(os.path.join(self.tmpdir, "c1.safetensors"), data1)

        tok = secrets.token_hex(16)
        srv = CkptCacheDaemon(
            unique_socket("evsrv"),
            "127.0.0.1",
            0,
            advertise_host="127.0.0.1",
            auth_token=tok,
            allowed_roots=(self.tmpdir,),
            transport="rdma",
            max_cache_bytes=2 << 20,
            high_watermark=0.98,
            low_watermark=0.85,
        )
        srv.start()
        self.daemons.append(srv)

        client = CkptCacheClient(
            unique_socket("unused"),
            10.0,
            allow_rdma=True,
            auth_token=tok,
        )
        ctx = client.rdma_context()
        self.assertIsNotNone(ctx)
        buf = mmap.mmap(-1, 2 << 20)
        addr = _mmap_addr(buf)
        mr = ctx.reg_mr(addr, len(data0), local_write=True)
        self.assertIsNotNone(mr)
        try:
            real0 = os.path.realpath(p0)
            st0 = os.stat(real0)
            fkey0 = make_file_key(real0, st0.st_mtime_ns, st0.st_size)
            ref0 = ChunkRef(
                f"{fkey0}:0",
                0,
                len(data0),
                host="127.0.0.1",
                port=srv.bound_port,
                index=0,
            )
            plan0 = ShardPlan(fkey0, real0, st0.st_mtime_ns, st0.st_size, [ref0])

            out = bytearray()
            ok0 = client.read_remote_range_rdma(
                ref0,
                plan0,
                0,
                1 << 20,
                lambda: (addr, mr.lkey, memoryview(buf)),
                lambda boff, _doff, n: out.extend(buf[boff : boff + n]),
            )
            self.assertTrue(ok0)
            self.assertEqual(bytes(out), data0[: 1 << 20])

            st1 = os.stat(p1)
            self.assertTrue(
                srv.pool.fill_from_file(
                    "k1", p1, st1.st_mtime_ns, st1.st_size, 0, len(data1), 0.0
                )
            )
            self.assertEqual(len(srv.pool._deferred_mrs), 1)

            out2 = bytearray()
            ok1 = client.read_remote_range_rdma(
                ref0,
                plan0,
                1 << 20,
                1 << 20,
                lambda: (addr, mr.lkey, memoryview(buf)),
                lambda boff, _doff, n: out2.extend(buf[boff : boff + n]),
            )
            self.assertTrue(ok1)
            self.assertEqual(bytes(out2), data0[1 << 20 :])

            client.release_shard_leases(plan0)
            plan0.close()
            self.assertEqual(len(srv.pool._deferred_mrs), 0)
        finally:
            mr.close()
            buf.close()
            client.close()

        tdir = os.path.join(self.tmpdir, "tcp_fb")
        tensors, files = build_torch_sample_shards(tdir, (1024, 1024))
        sockets, tnodes, _ = _start_cluster(
            self.tmpdir,
            self.daemons,
            transport="tcp",
            max_cache_bytes=64 << 20,
            chunk_threshold_bytes=4 << 20,
            sub_chunk_bytes=2 << 20,
            prefix="htcpfb",
        )
        r_fb = CachedShardSource(CkptCacheClient(sockets[0], 10.0, allow_rdma=True))
        try:
            got = dict(r_fb.iter_safetensors(files, "cuda:0"))
            torch.cuda.synchronize()
            self.assertEqual(_sig(got["embed"]), _sig(tensors["embed"]))
        finally:
            r_fb.close_all()
        fb_st = sum_pool_stats(tnodes, ("rdma_hits", "remote_hits"))
        self.assertEqual(fb_st["rdma_hits"], 0)
        self.assertGreater(fb_st["remote_hits"], 0)

    def test_3_real_qwen25_e2e_rdma_vs_tcp_vs_nas_speed(self):
        if not os.path.isdir(_QWEN25_PATH):
            self.skipTest(f"{_QWEN25_PATH} not mounted")

        def run_load(sr):
            ckpt_file_info._FILE_META_CACHE.clear()
            database_module._INDEX_CACHE.clear()
            t0 = time.perf_counter()
            db = CkptDatabase(_QWEN25_PATH, shard_reader=sr)
            try:
                it = db.fastsafetensors_weights_iterator(
                    "cuda:0", use_tqdm_on_load=False
                )
                sigs = {k: _sig(t) for k, t in it}
            finally:
                db.close()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0, sigs

        nas_ms, base_sigs = run_load(create_shard_reader(socket_name=""))

        sockets_tcp, nodes_tcp, _ = _start_cluster(
            self.tmpdir,
            self.daemons,
            transport="tcp",
            max_cache_bytes=1 << 30,
            chunk_threshold_bytes=128 << 20,
            sub_chunk_bytes=128 << 20,
            prefix="qtcp",
        )
        tcp_sr = create_shard_reader(socket_name=sockets_tcp[0], timeout_s=15.0)
        try:
            tcp_cold_ms, tcp_cold_s = run_load(tcp_sr)
            tcp_warm_ms, tcp_warm_s = run_load(tcp_sr)
        finally:
            tcp_sr.close_all()
        self.assertEqual((tcp_cold_s, tcp_warm_s), (base_sigs, base_sigs))
        tcp_st = sum_pool_stats(nodes_tcp, ("remote_hits", "rdma_hits"))
        self.assertGreater(tcp_st["remote_hits"], 0)
        self.assertEqual(tcp_st["rdma_hits"], 0)
        stop_daemons(self.daemons)

        sockets_rdma, nodes_rdma, _ = _start_cluster(
            self.tmpdir,
            self.daemons,
            transport="rdma",
            max_cache_bytes=1 << 30,
            chunk_threshold_bytes=128 << 20,
            sub_chunk_bytes=128 << 20,
            prefix="qrdma",
        )
        rdma_sr = create_shard_reader(socket_name=sockets_rdma[0], timeout_s=15.0)
        try:
            rdma_cold_ms, rdma_cold_s = run_load(rdma_sr)
            rdma_warm_ms, rdma_warm_s = run_load(rdma_sr)
        finally:
            rdma_sr.close_all()
        self.assertEqual((rdma_cold_s, rdma_warm_s), (base_sigs, base_sigs))

        st = sum_pool_stats(nodes_rdma, ("rdma_hits", "rdma_bytes"))
        self.assertGreater(st["rdma_hits"], 0)
        self.assertGreater(st["rdma_bytes"], 0)
        print(
            f"[ckpt_cache_rdma_bench] model=Qwen2.5-0.5B tensors={len(base_sigs)} "
            f"nas={nas_ms:.1f}ms tcp_cold={tcp_cold_ms:.1f}ms tcp_warm={tcp_warm_ms:.1f}ms "
            f"tcp_remote_hits={tcp_st['remote_hits']} "
            f"rdma_cold={rdma_cold_ms:.1f}ms rdma_warm={rdma_warm_ms:.1f}ms "
            f"rdma_hits={st['rdma_hits']} rdma_mib={st['rdma_bytes'] / (1 << 20):.1f}",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
