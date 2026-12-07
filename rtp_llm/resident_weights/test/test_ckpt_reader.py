"""Reader tests: safetensors dtypes, slices, MoE splits, invalidation, fail-open, 4-node E2E."""

import json
import os
import shutil
import struct
import tempfile
import types
import unittest
from unittest.mock import patch

import safetensors.torch
import torch
from rtp_llm.resident_weights.ckpt_reader import (
    CachedShardSource,
    LocalFileSource,
    create_shard_reader,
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
from rtp_llm.utils.ckpt_file_info import (
    CachedSafetensorsReader,
    CkptFileInfo,
    LocalSafetensorsReader,
    TorchCheckpointReader,
)
from rtp_llm.utils.database import CkptDatabase


class CkptCacheReaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="ckpt_reader_ut_")
        self.daemons = []
        ckpt_file_info._FILE_META_CACHE.clear()
        database_module._INDEX_CACHE.clear()

    def tearDown(self) -> None:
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
        cfg = types.SimpleNamespace(socket=daemon._socket_name)
        reader = create_shard_reader(cfg, timeout_s=5.0)
        self.assertTrue(reader.is_cache_backed())
        self.assertTrue(type(reader) is CachedShardSource)

        db = CkptDatabase(ckpt_dir, ckpt_cache_config=cfg)
        try:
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
            info0 = CkptFileInfo(s0, shard_reader=reader)
            self.assertTrue(type(info0._reader) is CachedSafetensorsReader)
            self.assertTrue(
                torch.equal(info0.load_tensors("cpu")["w_f16"], expected["w_f16"])
            )
            self.assertEqual(db.get_tensor_type("w_f32"), torch.float32)
            self.assertGreaterEqual(info0.get_tensor_read_order("w_f32"), 0)
            info0.close_safetensor_handle()

            want = {
                "w_f16",
                "w_bool",
                "w_empty",
                "layers.0.exp.1.w1",
                "layers.0.exp.3.w1",
            }
            loaded = dict(
                db.fastsafetensors_weights_iterator(
                    "cpu",
                    use_tqdm_on_load=False,
                    stacked_key_config={
                        "layers.0.moe.w": "layers.0.exp.{expert_id}.w1"
                    },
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
        finally:
            db.close()
            reader.close_all()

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
            db_re = CkptDatabase(ckpt_dir, ckpt_cache_config=cfg)
            try:
                self.assertTrue(
                    torch.equal(
                        db_re.load_tensor("w_f32", data_type=torch.float32)[0],
                        s0_new["w_f32"],
                    )
                )
            finally:
                db_re.close()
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

        local_sr = create_shard_reader(socket_name="")
        self.assertFalse(local_sr.is_cache_backed())
        self.assertTrue(type(local_sr) is LocalFileSource)
        local_info = CkptFileInfo(s_a, shard_reader=local_sr)
        self.assertTrue(type(local_info._reader) is LocalSafetensorsReader)
        self.assertTrue(torch.equal(local_info.load_tensors("cpu")["embed"], large_t))

        dist_sr = create_shard_reader(socket_name=sockets[0], timeout_s=5.0)
        db_dist = CkptDatabase(dist_dir, shard_reader=dist_sr)
        try:
            out = dict(
                db_dist.fastsafetensors_weights_iterator(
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
        finally:
            db_dist.close()
            dist_sr.close_all()
        self.assertEqual(set(out), {"embed", "norm", "moe.exp.0.w", "moe.exp.2.w"})
        for k, exp in (
            ("embed", large_t),
            ("norm", extra_t),
            ("moe.exp.0.w", moe_w[0]),
            ("moe.exp.2.w", moe_w[2]),
        ):
            self.assertTrue(torch.equal(out[k], exp))
        pt_info = CkptFileInfo(pt_file, shard_reader=local_sr)
        self.assertTrue(type(pt_info._reader) is TorchCheckpointReader)
        self.assertTrue(
            torch.equal(
                pt_info.load_tensor("legacy", torch.int64),
                torch.tensor([1, 2, 3]),
            )
        )

    def test_f8_e8m0_scale_round_trip(self):
        try:
            e8m0 = torch.float8_e8m0fnu
        except AttributeError:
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

        e8m0_sr = create_shard_reader(socket_name=daemon._socket_name, timeout_s=5.0)
        db = CkptDatabase(ckpt_dir, shard_reader=e8m0_sr)
        try:
            got_load = db.load_tensor("moe.scale", data_type=None)[0]
            got_iter = dict(
                db.fastsafetensors_weights_iterator("cpu", use_tqdm_on_load=False)
            )["moe.scale"]
        finally:
            db.close()
            e8m0_sr.close_all()
        exp = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(4, 6)
        for got in (got_load, got_iter):
            self.assertEqual((got.dtype, got.shape), (e8m0, (4, 6)))
            self.assertTrue(torch.equal(got.view(torch.uint8), exp))
        self.assertEqual(daemon.pool.stats()["bypasses"], 0)

    def test_corrupted_remote_chunk_fails_open_without_tainting_tensor(self):
        import base64
        import socket
        import threading

        from rtp_llm.resident_weights import ckpt_store as cs

        ckpt_dir = os.path.join(self.tmpdir, "corrupt_ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        expected = torch.arange(4096, dtype=torch.float32).reshape(64, 64)
        st_path = os.path.join(ckpt_dir, "model.safetensors")
        safetensors.torch.save_file({"w": expected}, st_path)
        ident = cs.stat_file_identity(st_path)
        self.assertIsNotNone(ident)
        real, mtime_ns, size_bytes = ident
        tok = "tamper_tok"
        stop_ev = threading.Event()

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(8)
        srv.settimeout(0.2)
        port = srv.getsockname()[1]

        def serve_bad() -> None:
            while not stop_ev.is_set():
                try:
                    c, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with c:
                    req, _ = cs.read_tcp_header(c, token=tok)
                    if req["op"] == "GET_RANGE":
                        bad_payload = b"\xff" * size_bytes
                        good_digest = b"\x00" * 16
                        cs.write_tcp_frame(
                            c,
                            {
                                "status": "OK",
                                "payload_len": len(bad_payload),
                                "aligned_start": 0,
                                "digest_block_bytes": size_bytes,
                                "block_digests": base64.b64encode(good_digest).decode(
                                    "ascii"
                                ),
                            },
                            payload=bad_payload,
                            token=tok,
                        )

        th = threading.Thread(target=serve_bad, daemon=True)
        th.start()
        try:
            client = cs.CkptCacheClient(
                unique_socket("corrupt_unused"),
                timeout_s=2.0,
                allow_rdma=False,
                auth_token=tok,
            )
            fkey = cs.make_file_key(real, mtime_ns, size_bytes)
            bad_ref = cs.ChunkRef(
                f"{fkey}:0", 0, size_bytes, host="127.0.0.1", port=port, index=0
            )
            bad_plan = cs.ShardPlan(fkey, real, mtime_ns, size_bytes, [bad_ref])
            buf = bytearray(size_bytes)
            copied = []
            ok = client.stream_remote_range(
                bad_ref,
                bad_plan,
                0,
                size_bytes,
                lambda mv=memoryview(buf): mv,
                lambda _boff, _doff, n: copied.append(n),
            )
            self.assertFalse(ok)
            self.assertEqual(copied, [])

            # Also verify fail-open end-to-end when CachedShardSource falls back to local file.
            client.lookup_shard = lambda _p: cs.ShardPlan(
                fkey,
                real,
                mtime_ns,
                size_bytes,
                [
                    cs.ChunkRef(
                        f"{fkey}:0",
                        0,
                        size_bytes,
                        host="127.0.0.1",
                        port=port,
                        index=0,
                    )
                ],
            )
            reader = CachedShardSource(client)
            got = dict(reader.iter_safetensors([st_path], "cpu"))
            self.assertTrue(torch.equal(got["w"], expected))
            reader.close_all()
        finally:
            stop_ev.set()
            srv.close()

    def test_database_skips_stub_files_and_non_unanimous_ranks(self):
        sock_name = unique_socket("gate_unanimous")
        d = CkptCacheDaemon(
            sock_name, max_cache_bytes=64 << 20, allowed_roots=[self.tmpdir]
        )
        d.start()
        self.daemons.append(d)
        reader_cfg = create_shard_reader(
            socket_name=sock_name, timeout_s=5.0, unavailable_cooldown_s=30.0
        )
        db_stub = CkptDatabase(None, shard_reader=reader_cfg)
        db_stub.pretrain_file_list = [
            types.SimpleNamespace(file_name="missing_stub.safetensors")
        ]
        try:
            with patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}):
                with patch.object(
                    db_stub,
                    "_legacy_fastsafetensors_weights_iterator",
                    return_value=iter([]),
                ) as legacy_mock:
                    list(db_stub.fastsafetensors_weights_iterator("cpu", False))
                    legacy_mock.assert_called_once()

            sh = os.path.join(self.tmpdir, "real.safetensors")
            safetensors.torch.save_file({"w": torch.ones(2)}, sh)
            db_real = CkptDatabase(None, shard_reader=reader_cfg)
            db_real.pretrain_file_list = [
                CkptFileInfo(file_name=sh, shard_reader=reader_cfg)
            ]
            with patch(
                "rtp_llm.resident_weights.ckpt_reader.all_ranks_true",
                return_value=False,
            ) as gate_mock, patch.dict(
                os.environ, {"FASTSAFETENSORS_NOGDS": "1"}
            ), patch.object(
                db_real,
                "_legacy_fastsafetensors_weights_iterator",
                return_value=iter([]),
            ) as legacy_mock:
                list(db_real.fastsafetensors_weights_iterator("cpu", False))
                gate_mock.assert_called_once_with(True, "cpu")
                legacy_mock.assert_called_once()
        finally:
            reader_cfg.close_all()

    def test_lookup_shard_timeout_does_not_trigger_cooldown(self):
        import socket

        import rtp_llm.resident_weights.ckpt_store as cs

        sock_name = unique_socket("timeout_no_cd")
        d = CkptCacheDaemon(
            sock_name, max_cache_bytes=64 << 20, allowed_roots=[self.tmpdir]
        )
        d.start()
        self.daemons.append(d)
        sh = os.path.join(self.tmpdir, "slow.safetensors")
        safetensors.torch.save_file({"w": torch.ones(4)}, sh)

        client = cs.CkptCacheClient(
            sock_name, timeout_s=1.0, unavailable_cooldown_s=60.0
        )
        self.assertTrue(client.probe())
        with patch.object(
            client, "_uds_call", side_effect=socket.timeout("slow cold fill")
        ):
            self.assertIsNone(client.lookup_shard(sh))
        self.assertTrue(client.probe())
        self.assertIsNotNone(client.lookup_shard(sh))


if __name__ == "__main__":
    unittest.main()
