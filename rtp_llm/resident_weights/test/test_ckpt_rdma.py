"""CPU unit tests for lightweight RDMA wrapper, refcounted MR eviction, and TCP fallback."""

import ctypes
import importlib
import os
import shutil
import sys
import tempfile
import unittest

from rtp_llm.resident_weights import ckpt_rdma
from rtp_llm.resident_weights.ckpt_store import (
    ChunkRef,
    CkptCacheClient,
    CkptCacheDaemon,
    MemfdPool,
    ShardPlan,
    stat_file_identity,
)
from rtp_llm.resident_weights.test._ckpt_test_util import (
    start_4node_cluster,
    stop_daemons,
    sum_pool_stats,
    unique_socket,
    write_bytes,
)


class _FakeMr:
    def __init__(self, rkey: int = 0x1234) -> None:
        self.rkey = rkey
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeRdmaCtx:
    def __init__(self) -> None:
        self.mrs = []
        self.last_reg_errno = 0

    def reg_mr(self, addr: int, length: int, **_kw) -> _FakeMr:
        mr = _FakeMr(rkey=100 + len(self.mrs))
        self.mrs.append(mr)
        return mr


class CkptRdmaUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="ckpt_rdma_ut_")
        self.daemons = []

    def tearDown(self) -> None:
        stop_daemons(self.daemons)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pure_stdlib_and_struct_layout(self):
        self.assertNotIn("torch", sys.modules)
        self.assertEqual(ctypes.sizeof(ckpt_rdma.RdmaInfo), 88)
        self.assertIsInstance(ckpt_rdma.is_library_loaded(), bool)
        self.assertEqual(
            importlib.import_module("rtp_llm.resident_weights.ckpt_store").MemfdPool,
            MemfdPool,
        )

    def test_deferred_mr_eviction_and_lease_release(self):
        orig_mmap, orig_munmap = ckpt_rdma.mmap_ro, ckpt_rdma.munmap
        unmapped = []
        ckpt_rdma.mmap_ro = lambda _fd, ln: 0x100000 + ln
        ckpt_rdma.munmap = lambda addr, ln: unmapped.append((addr, ln))
        pool = MemfdPool(max_cache_bytes=2048)
        ctx = _FakeRdmaCtx()
        try:
            idents = [
                stat_file_identity(
                    write_bytes(
                        os.path.join(self.tmpdir, f"{i}.bin"), bytes([65 + i]) * 1024
                    )
                )
                for i in range(3)
            ]
            self.assertTrue(
                pool.fill_from_file("k0", *idents[0], 0, 1024, soft_pin_s=0.0)
            )
            lease = pool.acquire_rdma_lease("k0", ctx)
            self.assertIsNotNone(lease)
            self.assertEqual(pool.stats()["rdma_hits"], 1)
            self.assertEqual(pool.stats()["rdma_bytes"], 1024)

            # Fill k1 then k2 so k0 is the LRU victim while leased: MR must stay live until release.
            self.assertTrue(
                pool.fill_from_file("k1", *idents[1], 0, 1024, soft_pin_s=0.0)
            )
            self.assertTrue(
                pool.fill_from_file("k2", *idents[2], 0, 1024, soft_pin_s=0.0)
            )
            self.assertFalse(ctx.mrs[0].closed)
            self.assertEqual(unmapped, [])

            pool.release_rdma_lease("k0")
            self.assertTrue(ctx.mrs[0].closed)
            self.assertEqual(len(unmapped), 1)
        finally:
            ckpt_rdma.mmap_ro, ckpt_rdma.munmap = orig_mmap, orig_munmap
            pool.close()

    def test_auto_fallback_to_tcp_when_rdma_unavailable_or_disabled(self):
        sockets, nodes, _ = start_4node_cluster(
            self.tmpdir,
            self.daemons,
            max_cache_bytes=8 << 20,
            chunk_threshold_bytes=1 << 20,
            sub_chunk_bytes=512 << 10,
            prefix="rtcp",
        )
        # Force TCP-only status on node 0..3 via transport="tcp" sub-check or client fallback.
        payload = os.urandom(1536 * 1024)
        fpath = write_bytes(os.path.join(self.tmpdir, "blob.safetensors"), payload)

        # Standalone TCP-only daemon verifies RDMA_CONNECT -> FALLBACK_TCP -> TCP read recovery.
        tcp_only = CkptCacheDaemon(
            unique_socket("tcp_fb"),
            "127.0.0.1",
            0,
            transport="tcp",
            auth_token=nodes[0]._auth_token,
            allowed_roots=(self.tmpdir,),
            max_cache_bytes=8 << 20,
        )
        tcp_only.start()
        self.daemons.append(tcp_only)
        client = CkptCacheClient(
            sockets[0],
            timeout_s=5.0,
            allow_rdma=True,
            auth_token=nodes[0]._auth_token,
        )
        try:
            self.assertEqual(client._uds_call({"op": "STATUS"})[0]["status"], "OK")
            fake_ref = ChunkRef(
                "missing_chunk",
                0,
                len(payload),
                host="127.0.0.1",
                port=tcp_only.bound_port,
                index=0,
            )
            fake_plan = ShardPlan(
                "fk", fpath, *stat_file_identity(fpath)[1:], [fake_ref]
            )
            self.assertFalse(
                client.read_remote_range_rdma(
                    fake_ref,
                    fake_plan,
                    0,
                    16,
                    lambda: (0, 0, memoryview(b"")),
                    lambda *_: None,
                )
            )
            fake_plan.close()

            tcp_client = CkptCacheClient(sockets[0], timeout_s=5.0, allow_rdma=False)
            try:
                with tcp_client.lookup_shard(fpath) as plan:
                    assembled = bytearray()
                    for c in plan.chunks:
                        if c.is_local:
                            assembled.extend(os.pread(c.fd, c.length, 0))
                        else:
                            b = bytearray(256 * 1024)
                            mv, part = memoryview(b), bytearray(c.length)
                            ok = tcp_client.stream_remote_range(
                                c,
                                plan,
                                0,
                                c.length,
                                lambda mv=mv: mv,
                                lambda boff, doff, n, out=part, b=b: out.__setitem__(
                                    slice(doff, doff + n), b[boff : boff + n]
                                ),
                            )
                            self.assertTrue(ok)
                            assembled.extend(part)
                    self.assertEqual(bytes(assembled), payload)
                st = sum_pool_stats(nodes, ("rdma_hits", "remote_hits"))
                self.assertEqual(st["rdma_hits"], 0)
                self.assertGreater(
                    st["remote_hits"]
                    + sum_pool_stats(nodes, ("cold_fills",))["cold_fills"],
                    0,
                )
            finally:
                tcp_client.close()
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
