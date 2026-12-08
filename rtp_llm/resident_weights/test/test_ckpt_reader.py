"""Reader tests: dtypes, slices, MoE, invalidation, fail-open & 4-node E2E."""

import base64, json, os, socket, struct, threading, types, unittest
from unittest.mock import patch
import safetensors.torch, torch
from rtp_llm.resident_weights import ckpt_store as cs
from rtp_llm.resident_weights.ckpt_reader import CachedShardSource, create_shard_reader
from rtp_llm.resident_weights.test import _ckpt_test_util as tu
from rtp_llm.utils import ckpt_file_info as cfi, database as db_mod
from rtp_llm.utils.database import CkptDatabase

join = os.path.join


class CkptCacheReaderTest(tu.CkptTestBase):
    def setUp(self):
        super().setUp()
        cfi._FILE_META_CACHE.clear()
        db_mod._INDEX_CACHE.clear()

    def test_local_dtypes_slices_moe_and_invalidation(self):
        d = tu.make_daemon(tu.unique_socket("local"), max_cache_bytes=128 << 20)
        d.start()
        self.daemons.append(d)
        cdir = join(self.tmpdir, "ckpt_dir")
        exp_t, files = tu.build_torch_sample_shards(cdir, (4, 6))
        cfg = types.SimpleNamespace(socket=d._socket_name)
        sr = create_shard_reader(cfg, timeout_s=5.0)
        self.assertTrue(sr.is_cache_backed() and type(sr) is CachedShardSource)
        db = CkptDatabase(cdir, ckpt_cache_config=cfg)
        try:
            for nm, exp in exp_t.items():
                self.assertEqual(db.get_tensor_shape(nm), exp.shape)
                got = db.load_tensor(nm, data_type=None)[0]
                self.assertEqual((got.dtype, got.shape), (exp.dtype, exp.shape))
                if exp.numel() > 0:
                    g8 = got.reshape(-1).view(torch.uint8)
                    self.assertTrue(torch.equal(g8, exp.reshape(-1).view(torch.uint8)))
            sl_cases = (
                (
                    (slice(1, 3), slice(None)),
                    "w_f32",
                    torch.float32,
                    exp_t["w_f32"][1:3, :],
                ),
                (
                    (slice(None), slice(2, 5)),
                    "w_f32",
                    torch.float32,
                    exp_t["w_f32"][:, 2:5],
                ),
                ((2,), "w_i64", torch.int64, exp_t["w_i64"][2]),
            )
            for sl, nm, dt, ref in sl_cases:
                with self.subTest(nm=nm, sl=sl):
                    self.assertTrue(torch.equal(db.load_tensor_slice(nm, sl, dt), ref))
            s0 = files[0]
            info0 = cfi.CkptFileInfo(s0, shard_reader=sr)
            self.assertIs(type(info0._reader), cfi.CachedSafetensorsReader)
            self.assertTrue(
                torch.equal(info0.load_tensors("cpu")["w_f32"], exp_t["w_f32"])
            )
            self.assertGreaterEqual(info0.get_tensor_read_order("w_f32"), 0)
            info0.close_safetensor_handle()
            want = {"w_bool", "w_empty", "layers.0.exp.1.w1", "layers.0.exp.3.w1"}
            stk = {"layers.0.moe.w": "layers.0.exp.{expert_id}.w1"}
            ld = dict(
                db.fastsafetensors_weights_iterator(
                    "cpu", False, stk, want.__contains__
                )
            )
            self.assertEqual(set(ld), want)
            self.assertTrue(
                torch.equal(ld["layers.0.exp.1.w1"], exp_t["layers.0.moe.w"][1])
            )
        finally:
            db.close()
            sr.close_all()

        s0_new = {**safetensors.torch.load_file(s0), "w_f32": torch.ones((4, 6)) * 7.0}
        mt = os.stat(s0).st_mtime_ns
        safetensors.torch.save_file(s0_new, s0)
        os.utime(s0, ns=(mt + 10_000_000, mt + 10_000_000))
        for _ in range(2):
            cfi._FILE_META_CACHE.clear()
            db2 = CkptDatabase(cdir, ckpt_cache_config=cfg)
            try:
                got2 = db2.load_tensor("w_f32", data_type=torch.float32)[0]
                self.assertTrue(torch.equal(got2, s0_new["w_f32"]))
            finally:
                db2.close()
            d.stop()

    def test_4node_streaming_e8m0_and_per_rank_fail_open(self):
        socks, nodes = self.c4(max_cache_bytes=64 << 20, prefix="e2e")
        ddir = join(self.tmpdir, "dist")
        os.makedirs(ddir)
        lt = torch.arange(3_000_000, dtype=torch.float32).reshape(1500, 2000)
        mw = torch.randn(4, 256, 256, dtype=torch.bfloat16)
        sa, sb, pt = (join(ddir, n) for n in ("a.safetensors", "b.safetensors", "l.pt"))
        safetensors.torch.save_file({"embed": lt}, sa)
        safetensors.torch.save_file({"moe.w": mw}, sb)
        torch.save({"legacy": torch.tensor([1, 2, 3])}, pt)
        lsr = create_shard_reader(socket_name="")
        self.assertFalse(lsr.is_cache_backed())
        self.assertIs(
            type(cfi.CkptFileInfo(sa, shard_reader=lsr)._reader),
            cfi.LocalSafetensorsReader,
        )
        pi = cfi.CkptFileInfo(pt, shard_reader=lsr)
        self.assertIs(type(pi._reader), cfi.TorchCheckpointReader)
        self.assertTrue(
            torch.equal(pi.load_tensor("legacy", torch.int64), torch.tensor([1, 2, 3]))
        )
        dsr = create_shard_reader(socket_name=socks[0], timeout_s=5.0)
        db = CkptDatabase(ddir, shard_reader=dsr)
        try:
            wf = {"embed", "moe.exp.0.w", "moe.exp.2.w"}.__contains__
            out = dict(
                db.fastsafetensors_weights_iterator(
                    "cpu", False, {"moe.w": "moe.exp.{expert_id}.w"}, wf
                )
            )
        finally:
            db.close()
            dsr.close_all()
        self.assertEqual(set(out), {"embed", "moe.exp.0.w", "moe.exp.2.w"})
        self.assertTrue(
            torch.equal(out["embed"], lt) and torch.equal(out["moe.exp.2.w"], mw[2])
        )
        t32 = {f"w{i:02d}": torch.randn(16, 16) for i in range(32)}
        tcli = cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False)
        for ti in range(16):
            tpath = join(ddir, f"win_{ti}.safetensors")
            safetensors.torch.save_file(t32, tpath)
            pl = tcli.lookup_shard(tpath)
            if pl is not None and pl.chunks and not pl.chunks[0].is_local:
                pl.close()
                break
        from rtp_llm.resident_weights import ckpt_reader as cr

        tsr = CachedShardSource(tcli)
        try:
            self.assertEqual(len(dict(tsr.iter_safetensors([tpath], "cpu"))), 32)
            r0 = tu.sum_pool_stats(nodes, ("remote_hits",))["remote_hits"]
            tsr2 = CachedShardSource(
                cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False)
            )
            tsr3 = CachedShardSource(
                cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False)
            )
            try:
                out32 = dict(tsr2.iter_safetensors([tpath], "cpu"))
                dr = tu.sum_pool_stats(nodes, ("remote_hits",))["remote_hits"] - r0
                r1 = tu.sum_pool_stats(nodes, ("remote_hits",))["remote_hits"]
                lt32 = {k: tsr3.load_tensor(tpath, k, None) for k in t32}
                dr_lt = tu.sum_pool_stats(nodes, ("remote_hits",))["remote_hits"] - r1
                self.assertEqual(dr_lt, 1)
                self.assertTrue(all(torch.equal(lt32[k], v) for k, v in t32.items()))
                tsr3.close_file(tpath)
                self.assertEqual(len(tsr3._win_cache), 0)
            finally:
                tsr2.close_all()
                tsr3.close_all()
        finally:
            tsr.close_all()
        self.assertTrue(
            dr == 1 and all(torch.equal(out32[k], v) for k, v in t32.items())
        )
        big = {
            "a": torch.arange(180000, dtype=torch.float32),
            "b": torch.arange(360000, dtype=torch.float32),
            "c": torch.arange(160000, dtype=torch.float32),
        }
        bcli = cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False)
        for ti in range(16):
            bpath = join(ddir, f"span_win_{ti}.safetensors")
            safetensors.torch.save_file(big, bpath)
            bpl = bcli.lookup_shard(bpath)
            if bpl is not None and bpl.chunks and not bpl.chunks[0].is_local:
                bpl.close()
                break
        bc = CachedShardSource(bcli)
        try:
            with patch.object(cr, "_WIN_BYTES", 1 << 20):
                for k, v in big.items():
                    self.assertTrue(torch.equal(bc.load_tensor(bpath, k, None), v))
        finally:
            bc.close_all()
        if "float8_e8m0fnu" in vars(torch):
            e8d = join(self.tmpdir, "e8")
            os.makedirs(e8d)
            hdr = json.dumps(
                {"s": {"dtype": "F8_E8M0", "shape": [4, 6], "data_offsets": [0, 24]}}
            ).encode()
            hdr += b" " * ((8 - len(hdr) % 8) % 8)
            with open(join(e8d, "m.safetensors"), "wb") as f:
                f.write(struct.pack("<Q", len(hdr)) + hdr + bytes(range(24)))
            e8r = create_shard_reader(socket_name=socks[0], timeout_s=5.0)
            de8 = CkptDatabase(e8d, shard_reader=e8r)
            try:
                g = dict(de8.fastsafetensors_weights_iterator("cpu", False))["s"]
                self.assertEqual((g.dtype, g.shape), (torch.float8_e8m0fnu, (4, 6)))
            finally:
                de8.close()
                e8r.close_all()
        dead = create_shard_reader(socket_name=tu.unique_socket("dead"), timeout_s=0.5)
        try:
            dbd = CkptDatabase(None, shard_reader=dead)
            dbd.pretrain_file_list = [cfi.CkptFileInfo(file_name=sa, shard_reader=dead)]
            self.assertTrue(
                torch.equal(
                    dict(dbd.fastsafetensors_weights_iterator("cpu", False))["embed"],
                    lt,
                )
            )
            dbs = CkptDatabase(None, shard_reader=dead)
            dbs.pretrain_file_list = [
                types.SimpleNamespace(file_name="missing.safetensors")
            ]
            with patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}), patch.object(
                dbs, "_legacy_fastsafetensors_weights_iterator", return_value=iter([])
            ) as leg:
                list(dbs.fastsafetensors_weights_iterator("cpu", False))
                leg.assert_called_once()
        finally:
            dead.close_all()

    def test_corrupted_remote_chunk_fails_open(self):
        st_p = self.wb("corrupt.safetensors", b"")
        exp = torch.arange(4096, dtype=torch.float32).reshape(64, 64)
        safetensors.torch.save_file({"w": exp}, st_p)
        srv = socket.create_server(("127.0.0.1", 0), reuse_port=False)
        srv.settimeout(0.2)
        ev, sz = threading.Event(), os.path.getsize(st_p)

        def serve():
            while not ev.is_set():
                try:
                    c, _ = srv.accept()
                except (socket.timeout, OSError):
                    continue
                with c:
                    if cs.read_tcp_header(c, token="tok")[0]["op"] == "GET_RANGE":
                        digs = base64.b64encode(b"\x00" * 16).decode()
                        rep = dict(
                            status="OK",
                            payload_len=sz,
                            aligned_start=0,
                            digest_block_bytes=sz,
                            block_digests=digs,
                        )
                        cs.write_tcp_frame(c, rep, payload=b"\xff" * sz, token="tok")

        threading.Thread(target=serve, daemon=True).start()
        try:
            cli = cs.CkptCacheClient(
                tu.unique_socket("bad"), 2.0, False, auth_token="tok"
            )
            _fk, ref, pl = tu.make_remote_plan(st_p, "127.0.0.1", srv.getsockname()[1])
            copied, mv = [], memoryview(bytearray(sz))
            self.assertFalse(
                cli.stream_remote_range(
                    ref, pl, 0, sz, lambda: mv, lambda _a, _b, n: copied.append(n)
                )
            )
            self.assertEqual(copied, [])
            cli.lookup_shard = lambda _p: pl
            rdr = CachedShardSource(cli)
            self.assertTrue(
                torch.equal(dict(rdr.iter_safetensors([st_p], "cpu"))["w"], exp)
            )
            rdr.close_all()
        finally:
            ev.set()
            srv.close()


if __name__ == "__main__":
    unittest.main()
