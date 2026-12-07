"""Reader tests: safetensors dtypes, slices, MoE splits, invalidation, fail-open, 4-node E2E."""

import json
import os
import shutil
import struct
import tempfile
import unittest

import safetensors.torch
import torch
from rtp_llm.resident_weights.ckpt_reader import (
    CachedShardSource,
    LocalFileSource,
    configure_ckpt_cache,
    get_shard_reader,
)
from rtp_llm.resident_weights.ckpt_store import CkptCacheDaemon
from rtp_llm.resident_weights.test._ckpt_test_util import (
    build_torch_sample_shards,
    start_4node_cluster,
    stop_daemons,
    unique_socket,
)
from rtp_llm.utils import ckpt_file_info
from rtp_llm.utils import database as database_module
from rtp_llm.utils.ckpt_file_info import CkptFileInfo
from rtp_llm.utils.database import CkptDatabase


class CkptCacheReaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="ckpt_reader_ut_")
        self.daemons = []
        ckpt_file_info._FILE_META_CACHE.clear()
        database_module._INDEX_CACHE.clear()
        configure_ckpt_cache("none", "rtp_llm_ckpt_cache", 15.0)

    def tearDown(self) -> None:
        configure_ckpt_cache("none", "rtp_llm_ckpt_cache", 15.0)
        stop_daemons(self.daemons)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_local_cache_all_dtypes_slices_moe_and_invalidation(self):
        daemon = CkptCacheDaemon(
            unique_socket("local"), "127.0.0.1", 0, max_cache_bytes=128 << 20
        )
        daemon.start()
        self.daemons.append(daemon)

        ckpt_dir = os.path.join(self.tmpdir, "ckpt_dir")
        expected, files = build_torch_sample_shards(ckpt_dir, (4, 6))
        configure_ckpt_cache("local", daemon._socket_name, 5.0)
        self.assertIsInstance(get_shard_reader(), CachedShardSource)

        db = CkptDatabase(ckpt_dir)
        for name, exp in expected.items():
            self.assertEqual(db.get_tensor_shape(name), exp.shape)
            got = db.load_tensor(name, data_type=None)[0]
            self.assertEqual((got.dtype, got.shape), (exp.dtype, exp.shape))
            if exp.numel() > 0:
                self.assertTrue(
                    torch.equal(
                        got.reshape(-1).view(torch.uint8),
                        exp.reshape(-1).view(torch.uint8),
                    )
                )

        for sl, name, dt, ref in (
            (
                (slice(1, 3), slice(None)),
                "w_f32",
                torch.float32,
                expected["w_f32"][1:3, :],
            ),
            (
                (slice(None), slice(2, 5)),
                "w_f32",
                torch.float32,
                expected["w_f32"][:, 2:5],
            ),
            ((2,), "w_i64", torch.int64, expected["w_i64"][2]),
        ):
            self.assertTrue(torch.equal(db.load_tensor_slice(name, sl, dt), ref))

        s0 = files[0]
        info0 = CkptFileInfo(s0)
        self.assertTrue(
            torch.equal(info0.load_tensors("cpu")["w_f16"], expected["w_f16"])
        )
        self.assertEqual(db.get_tensor_type("w_f32"), torch.float32)
        self.assertGreaterEqual(info0.get_tensor_read_order("w_f32"), 0)
        info0.close_safetensor_handle()

        want = {"w_f16", "w_bool", "w_empty", "layers.0.exp.1.w1", "layers.0.exp.3.w1"}
        loaded = dict(
            db.fastsafetensors_weights_iterator(
                "cpu",
                use_tqdm_on_load=False,
                stacked_key_config={"layers.0.moe.w": "layers.0.exp.{expert_id}.w1"},
                local_copyout_filter=want.__contains__,
            )
        )
        self.assertEqual(set(loaded), want)
        self.assertEqual(loaded["w_empty"].shape, (0, 4))
        for k, exp in (
            ("w_f16", expected["w_f16"]),
            ("w_bool", expected["w_bool"]),
            ("layers.0.exp.1.w1", expected["layers.0.moe.w"][1]),
            ("layers.0.exp.3.w1", expected["layers.0.moe.w"][3]),
        ):
            self.assertTrue(torch.equal(loaded[k], exp))

        # Rewrite shard + tick mtime -> invalidates cache; then stop daemon -> fail-open.
        s0_new = {
            **safetensors.torch.load_file(s0),
            "w_f32": torch.ones((4, 6), dtype=torch.float32) * 7.0,
        }
        old_mtime = os.stat(s0).st_mtime_ns
        safetensors.torch.save_file(s0_new, s0)
        os.utime(s0, ns=(old_mtime + 10_000_000, old_mtime + 10_000_000))
        for _ in range(2):
            ckpt_file_info._FILE_META_CACHE.clear()
            self.assertTrue(
                torch.equal(
                    CkptDatabase(ckpt_dir).load_tensor(
                        "w_f32", data_type=torch.float32
                    )[0],
                    s0_new["w_f32"],
                )
            )
            daemon.stop()

    def test_4node_distributed_large_streaming_parity(self):
        sockets, _nodes, _ = start_4node_cluster(
            self.tmpdir,
            self.daemons,
            max_cache_bytes=64 << 20,
            chunk_threshold_bytes=12 << 20,
            sub_chunk_bytes=6 << 20,
            prefix="e2e",
        )
        dist_dir = os.path.join(self.tmpdir, "dist_ckpt")
        os.makedirs(dist_dir, exist_ok=True)
        large_t, extra_t = torch.arange(3_000_000, dtype=torch.float32).reshape(
            1500, 2000
        ), torch.randn(1024, 1024, dtype=torch.float32)
        moe_w = torch.randn(4, 256, 256, dtype=torch.bfloat16)
        s_a, s_b, pt_file = (
            os.path.join(dist_dir, n)
            for n in ("part-a.safetensors", "part-b.safetensors", "legacy.pt")
        )
        safetensors.torch.save_file({"embed": large_t, "norm": extra_t}, s_a)
        safetensors.torch.save_file({"moe.w": moe_w}, s_b)
        torch.save({"legacy": torch.tensor([1, 2, 3])}, pt_file)

        configure_ckpt_cache("none", sockets[0], 5.0)
        self.assertIsInstance(get_shard_reader(), LocalFileSource)
        self.assertTrue(
            torch.equal(CkptFileInfo(s_a).load_tensors("cpu")["embed"], large_t)
        )

        configure_ckpt_cache("distributed", sockets[0], 5.0)
        out = dict(
            CkptDatabase(dist_dir).fastsafetensors_weights_iterator(
                "cpu",
                use_tqdm_on_load=False,
                stacked_key_config={"moe.w": "moe.exp.{expert_id}.w"},
                local_copyout_filter={
                    "embed",
                    "norm",
                    "moe.exp.0.w",
                    "moe.exp.2.w",
                }.__contains__,
            )
        )
        self.assertEqual(set(out), {"embed", "norm", "moe.exp.0.w", "moe.exp.2.w"})
        for k, exp in (
            ("embed", large_t),
            ("norm", extra_t),
            ("moe.exp.0.w", moe_w[0]),
            ("moe.exp.2.w", moe_w[2]),
        ):
            self.assertTrue(torch.equal(out[k], exp))
        self.assertTrue(
            torch.equal(
                CkptFileInfo(pt_file).load_tensor("legacy", torch.int64),
                torch.tensor([1, 2, 3]),
            )
        )

    def test_f8_e8m0_scale_round_trip(self):
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is None:
            self.skipTest("torch.float8_e8m0fnu unavailable in this torch build")
        daemon = CkptCacheDaemon(
            unique_socket("e8m0"), "127.0.0.1", 0, max_cache_bytes=64 << 20
        )
        daemon.start()
        self.daemons.append(daemon)
        ckpt_dir = os.path.join(self.tmpdir, "e8m0_ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        raw = bytes(range(24))
        hdr = json.dumps(
            {
                "moe.scale": {
                    "dtype": "F8_E8M0",
                    "shape": [4, 6],
                    "data_offsets": [0, len(raw)],
                }
            }
        ).encode("utf-8")
        hdr += b" " * ((8 - len(hdr) % 8) % 8)
        st_path = os.path.join(ckpt_dir, "model-00001-of-00001.safetensors")
        with open(st_path, "wb") as f:
            f.write(struct.pack("<Q", len(hdr)) + hdr + raw)

        configure_ckpt_cache("local", daemon._socket_name, 5.0)
        db = CkptDatabase(ckpt_dir)
        got_load = db.load_tensor("moe.scale", data_type=None)[0]
        got_iter = dict(
            db.fastsafetensors_weights_iterator("cpu", use_tqdm_on_load=False)
        )["moe.scale"]
        exp = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(4, 6)
        for got in (got_load, got_iter):
            self.assertEqual((got.dtype, got.shape), (e8m0, (4, 6)))
            self.assertTrue(torch.equal(got.view(torch.uint8), exp))
        self.assertEqual(daemon.pool.stats()["bypasses"], 0)


if __name__ == "__main__":
    unittest.main()
