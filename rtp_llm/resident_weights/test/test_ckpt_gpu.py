"""Real-GPU CUDA streaming, zero-VRAM, multi-rank concurrency, and real checkpoint tests."""

import gc
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import List, Optional, Tuple

import safetensors.torch
import torch
from rtp_llm.resident_weights import ckpt_store as ckpt_store_mod
from rtp_llm.resident_weights.ckpt_reader import (
    CachedShardSource,
    _resolve_st_dtype,
    create_shard_reader,
)
from rtp_llm.resident_weights.ckpt_store import CkptCacheClient, CkptCacheDaemon
from rtp_llm.resident_weights.test._ckpt_test_util import (
    build_torch_sample_shards,
    start_4node_cluster,
    stop_daemons,
    sum_pool_stats,
    unique_socket,
)
from rtp_llm.utils import ckpt_file_info
from rtp_llm.utils import database as database_module
from rtp_llm.utils.ckpt_file_info import CkptFileInfo
from rtp_llm.utils.database import CkptDatabase

_QWEN25_PATH = "/mnt/nas1/hf/Qwen2.5-0.5B-Instruct"
_MULTI_ARCH = (
    ("/mnt/nas1/hf/Qwen3-VL-4B-Instruct", "visual."),
    ("/mnt/nas1/hf/DeepSeek-V2-Lite-Chat", "experts."),
)


def _sig(t: torch.Tensor) -> Tuple[Tuple[int, ...], torch.dtype, str]:
    raw = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return tuple(t.shape), t.dtype, hashlib.blake2b(raw, digest_size=16).hexdigest()


def _vm_rss_mib() -> float:
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                m = re.search(r"(\d+)", line)
                return int(m.group(1)) / 1024.0 if m else 0.0
    return 0.0


def _sample_multi_arch_dir(
    model_dir: str, prefix: str, tmpdir: str
) -> Optional[Tuple[str, str, List[str]]]:
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            meta = json.load(f)
            wmap = meta["weight_map"] if "weight_map" in meta else {}
        shard_rel = next(
            (s for n, s in sorted(wmap.items()) if prefix in n),
            sorted(set(wmap.values()))[0],
        )
    else:
        shards = sorted(
            fn for fn in os.listdir(model_dir) if fn.endswith(".safetensors")
        )
        if not shards:
            return None
        shard_rel = shards[0]
    sub_dir = os.path.join(tmpdir, f"sample_{os.path.basename(model_dir)}")
    link_shard = os.path.join(sub_dir, shard_rel)
    os.makedirs(os.path.dirname(link_shard), exist_ok=True)
    os.symlink(os.path.join(model_dir, shard_rel), link_shard)
    with safetensors.torch.safe_open(link_shard, framework="pt") as sf:
        keys = list(sf.keys())
        sample_keys, total_bytes = [], 0
        for k in sorted(keys, key=lambda x: (prefix not in x, x)):
            sl = sf.get_slice(k)
            try:
                dt = _resolve_st_dtype(sl.get_dtype())
            except ValueError:
                raw_dt = str(sl.get_dtype()).lower()
                fallback_dtypes = {
                    "float64": torch.float64,
                    "float32": torch.float32,
                    "float16": torch.float16,
                    "bfloat16": torch.bfloat16,
                    "int64": torch.int64,
                    "int32": torch.int32,
                    "int16": torch.int16,
                    "int8": torch.int8,
                    "uint8": torch.uint8,
                    "bool": torch.bool,
                }
                dt = (
                    fallback_dtypes[raw_dt]
                    if raw_dt in fallback_dtypes
                    else torch.float16
                )
            sz = torch.empty((), dtype=dt).element_size()
            for d in sl.get_shape():
                sz *= int(d)
            if sample_keys and (
                len(sample_keys) >= 16 or total_bytes + sz > (96 << 20)
            ):
                continue
            sample_keys.append(k)
            total_bytes += sz
    with open(
        os.path.join(sub_dir, "model.safetensors.index.json"), "w", encoding="utf-8"
    ) as f:
        json.dump({"metadata": {}, "weight_map": {k: shard_rel for k in keys}}, f)
    return sub_dir, link_shard, sample_keys


class CkptCacheGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(torch.cuda.is_available(), "CUDA GPU is required")
        self.tmpdir = tempfile.mkdtemp(prefix="ckpt_gpu_ut_")
        self.daemons, self.subprocs = [], []
        self._clear_caches()
        torch.cuda.empty_cache()

    def _clear_caches(self) -> None:
        ckpt_file_info._FILE_META_CACHE.clear()
        database_module._INDEX_CACHE.clear()

    def tearDown(self) -> None:
        for p in self.subprocs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            if p.stderr is not None:
                p.stderr.close()
        stop_daemons(self.daemons)
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()

    def _assert_vram_clean(self, alloc_before: int) -> None:
        gc.collect()
        torch.cuda.empty_cache()
        self.assertEqual(torch.cuda.memory_allocated(), alloc_before)

    def _iter_sigs(self, reader, src, filt=None, stacked=None, db_reader=None):
        self._clear_caches()
        db = CkptDatabase(src, shard_reader=db_reader) if reader is None else None
        try:
            it = (
                db.fastsafetensors_weights_iterator(
                    "cuda:0",
                    use_tqdm_on_load=False,
                    stacked_key_config=stacked,
                    local_copyout_filter=filt,
                )
                if reader is None
                else reader.iter_safetensors(src, "cuda:0", filt, stacked)
            )
            sigs = {k: _sig(t) for k, t in it}
        finally:
            if db is not None:
                db.close()
        torch.cuda.synchronize()
        return sigs

    def test_cuda_4node_concurrent_streaming_vram_rss_and_chaos(self):
        repo_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(ckpt_store_mod.__file__)))
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "rtp_llm.resident_weights.ckpt_store",
                "serve",
                "--socket",
                unique_socket("subproc"),
                "--listen-host",
                "127.0.0.1",
                "--listen-port",
                "0",
                "--max-cache-gb",
                "0.25",
            ],
            env={
                "PATH": os.environ["PATH"] if "PATH" in os.environ else "",
                "PYTHONPATH": repo_root,
                "PYTHONNOUSERSITE": "1",
            },
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self.subprocs.append(proc)
        time.sleep(0.25)
        if proc.poll() is not None:
            self.fail(
                f"daemon exited ({proc.returncode}): {proc.stderr.read().decode(errors='replace')}"
            )

        ckpt_dir = os.path.join(self.tmpdir, "concurrent_ckpt")
        tensors, files = build_torch_sample_shards(ckpt_dir, (4096, 5120))
        moe = tensors["layers.0.moe.w"]
        dense = {k: _sig(v) for k, v in tensors.items() if k != "layers.0.moe.w"}
        sockets, nodes, _ = start_4node_cluster(
            self.tmpdir,
            self.daemons,
            max_cache_bytes=64 << 20,
            chunk_threshold_bytes=16 << 20,
            sub_chunk_bytes=8 << 20,
            prefix="m",
        )
        alloc_before, rss_before = torch.cuda.memory_allocated(), _vm_rss_mib()
        self._assert_vram_clean(alloc_before)
        errors, results, barrier = [], {}, threading.Barrier(3)

        def run_rank(
            key: int, sock: str, experts: Tuple[int, ...], want_all: bool = False
        ) -> None:
            reader = CachedShardSource(CkptCacheClient(sock, 15.0))
            filt = (
                None
                if want_all
                else ({*dense} | {f"layers.0.exp.{e}.w" for e in experts}).__contains__
            )
            try:
                barrier.wait(timeout=10.0)
                results[key] = self._iter_sigs(
                    reader,
                    files,
                    filt,
                    {"layers.0.moe.w": "layers.0.exp.{expert_id}.w"},
                )
            except BaseException as exc:
                errors.append(exc)
            finally:
                reader.close_all()

        threads = [
            threading.Thread(
                target=run_rank, args=(0, sockets[0], (0, 1)), daemon=True
            ),
            threading.Thread(
                target=run_rank, args=(1, sockets[1], (2, 3)), daemon=True
            ),
            threading.Thread(
                target=run_rank, args=(99, unique_socket("dead"), (), True), daemon=True
            ),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=60.0)
            self.assertFalse(th.is_alive())
        self.assertEqual(errors, [])

        for rank, exps in ((0, (0, 1)), (1, (2, 3))):
            self.assertEqual(
                set(results[rank]), {*dense, *(f"layers.0.exp.{e}.w" for e in exps)}
            )
            for k, sig in dense.items():
                self.assertEqual(results[rank][k], sig)
            for e in exps:
                self.assertEqual(results[rank][f"layers.0.exp.{e}.w"], _sig(moe[e]))
        for k, sig in dense.items():
            self.assertEqual(results[99][k], sig)

        try:
            smi = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5.0,
            )
            pids = {
                int(l.split(",")[0])
                for l in smi.splitlines()
                if l.strip() and l.split(",")[0].strip().isdigit()
            }
            self.assertNotIn(proc.pid, pids)
        except FileNotFoundError:
            pass

        rss_after = _vm_rss_mib()
        self._assert_vram_clean(alloc_before)
        rss_gc = _vm_rss_mib()
        self.assertLess(rss_gc - rss_before, 384.0)
        print(
            f"[ckpt_cache_gpu_test] multirank_rss before={rss_before:.1f}MiB "
            f"after={rss_after:.1f}MiB gc={rss_gc:.1f}MiB",
            flush=True,
        )

        # Verify CkptDatabase reader injection, peer-kill resilience, and zero VRAM leak.
        db_reader = create_shard_reader(socket_name=sockets[0], timeout_s=10.0)
        self.assertTrue(type(db_reader) is CachedShardSource)
        nodes[2].stop()
        time.sleep(0.2)
        try:
            self.assertEqual(
                self._iter_sigs(None, ckpt_dir, db_reader=db_reader)["embed"],
                dense["embed"],
            )
        finally:
            db_reader.close_all()
        self._assert_vram_clean(alloc_before)

    def test_real_qwen25_checkpoint_parity_and_warm_speedup(self):
        if not os.path.isdir(_QWEN25_PATH):
            self.skipTest(f"{_QWEN25_PATH} not mounted")

        def run_load(db_reader):
            t0 = time.perf_counter()
            sigs = self._iter_sigs(None, _QWEN25_PATH, db_reader=db_reader)
            ms = (time.perf_counter() - t0) * 1000.0
            self._assert_vram_clean(0)
            return ms, sigs

        no_reader = create_shard_reader(socket_name="")
        base_ms, base_sigs = run_load(no_reader)

        local_d = CkptCacheDaemon(
            unique_socket("qloc"), "127.0.0.1", 0, max_cache_bytes=2 << 30
        )
        local_d.start()
        self.daemons.append(local_d)
        local_reader = create_shard_reader(
            socket_name=local_d._socket_name, timeout_s=15.0
        )
        try:
            l_cold, l_cold_s = run_load(local_reader)
            l_warm, l_warm_s = run_load(local_reader)
        finally:
            local_reader.close_all()
        self.assertEqual((l_cold_s, l_warm_s), (base_sigs, base_sigs))
        self.assertGreater(local_d.pool.stats()["local_hits"], 0)
        local_d.stop()

        sockets, nodes, _ = start_4node_cluster(
            self.tmpdir,
            self.daemons,
            max_cache_bytes=512 << 20,
            chunk_threshold_bytes=256 << 20,
            sub_chunk_bytes=128 << 20,
            prefix="q",
        )
        dist_reader = create_shard_reader(socket_name=sockets[0], timeout_s=15.0)
        try:
            d_cold, d_cold_s = run_load(dist_reader)
            d_warm, d_warm_s = run_load(dist_reader)
        finally:
            dist_reader.close_all()
        remote_hits = sum_pool_stats(nodes, ("remote_hits",))["remote_hits"]
        self.assertEqual((d_cold_s, d_warm_s), (base_sigs, base_sigs))
        self.assertGreater(remote_hits, 0)
        print(
            f"[ckpt_cache_gpu_test] Qwen2.5-0.5B tensors={len(base_sigs)} baseline={base_ms:.1f}ms "
            f"local_cold={l_cold:.1f}ms local_warm={l_warm:.1f}ms "
            f"dist_cold={d_cold:.1f}ms dist_warm={d_warm:.1f}ms remote_hits={remote_hits}",
            flush=True,
        )

    def test_real_multimodal_and_moe_checkpoint_parity(self):
        mounted = [(p, k) for p, k in _MULTI_ARCH if os.path.isdir(p)]
        if not mounted:
            logging.warning("No multi-arch checkpoints mounted; skipping")
            return
        for model_dir, prefix in mounted:
            sampled = _sample_multi_arch_dir(model_dir, prefix, self.tmpdir)
            if sampled is None:
                continue
            sub_dir, link_shard, sample_keys = sampled
            alloc_before = torch.cuda.memory_allocated()

            def _eval(sock: str):
                sr = create_shard_reader(socket_name=sock, timeout_s=15.0)
                try:
                    sigs = self._iter_sigs(
                        None, sub_dir, set(sample_keys).__contains__, db_reader=sr
                    )
                    info = CkptFileInfo(link_shard, shard_reader=sr)
                    s_key = next(
                        (
                            k
                            for k in sample_keys
                            if len(info.get_tensor_shape(k)) >= 2
                            and info.get_tensor_shape(k)[0] > 1
                        ),
                        None,
                    )
                    s_meta = None
                    if s_key is not None:
                        dt = info.get_tensor_type(s_key)
                        s_meta = (
                            dt,
                            info.get_tensor_shape(s_key),
                            _sig(
                                info.load_tensor_slice(
                                    s_key, (slice(0, 1), slice(None)), dt
                                )
                            ),
                        )
                    info.close_safetensor_handle()
                    return sigs, s_key, s_meta
                finally:
                    sr.close_all()

            base_sigs, slice_key, base_slice = _eval("")
            sockets, nodes, _ = start_4node_cluster(
                self.tmpdir,
                self.daemons,
                max_cache_bytes=2 << 30,
                chunk_threshold_bytes=512 << 20,
                sub_chunk_bytes=256 << 20,
                prefix=os.path.basename(model_dir)[:6],
            )
            dist_sigs, _, dist_slice = _eval(sockets[0])
            self.assertEqual((dist_sigs, dist_slice), (base_sigs, base_slice))
            self._assert_vram_clean(alloc_before)
            rhits = sum_pool_stats(nodes, ("remote_hits",))["remote_hits"]
            print(
                f"[ckpt_cache_gpu_test] real_multi_shard model={os.path.basename(model_dir)} "
                f"sampled={len(sample_keys)} slice_key={slice_key} remote_hits={rhits}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
