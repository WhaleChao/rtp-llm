"""Pure-stdlib unit, multi-NIC RDMA ABI/MR, security & 4-node chaos tests."""

from contextlib import ExitStack
import ctypes
import fcntl
import importlib
import os
import socket
import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

from rtp_llm.resident_weights import ckpt_rdma, ckpt_store as cs, store
from rtp_llm.resident_weights.test import _ckpt_test_util as tu

join = os.path.join


def _fake_redis(zs, lock):
    class _P:
        ops = None

        def __init__(self):
            self.ops = []

        __getattr__ = lambda s, op: lambda *a: s.ops.append((op, *a))

        def execute(self):
            with lock:
                out = []
                for op, k, *a in self.ops:
                    c = zs.setdefault(k, {})
                    if op == "zadd":
                        c.update({m: float(s) for m, s in a[0].items()})
                        out.append(len(a[0]))
                    elif op == "zremrangebyscore":
                        cut = float(a[1][1:])
                        dead = [m for m, s in c.items() if s < cut]
                        [c.pop(m, None) for m in dead]
                        out.append(len(dead))
                    else:
                        lo = float(a[0][1:]) if op == "zrangebyscore" else None
                        out.append(
                            True
                            if lo is None
                            else sorted(m for m, s in c.items() if s >= lo)
                        )
                return out

    class _R:
        from_url = classmethod(lambda c, _u, **_k: c())
        pipeline, close = (lambda s: _P()), (lambda s: None)

        def zrem(self, k, *ms):
            with lock:
                c = zs[k] if k in zs else {}
                return sum(1 for m in ms if c.pop(m, None) is not None)

    return types.SimpleNamespace(Redis=_R)


def _read_plan(cli, pl, owners=None) -> bytes:
    out = bytearray()
    for c in pl.chunks:
        if c.is_local:
            owners is not None and owners.add("local")
            out.extend(os.pread(c.fd, c.length, 0))
            continue
        owners is not None and owners.add(f"{c.host}:{c.port}")
        buf, part = bytearray(256 * 1024), bytearray(c.length)
        mv = memoryview(buf)
        cb = lambda bo, do, n, p=part, b=buf: p.__setitem__(
            slice(do, do + n), b[bo : bo + n]
        )
        assert cli.stream_remote_range(c, pl, 0, c.length, lambda mv=mv: mv, cb)
        out.extend(part)
    return bytes(out)


class ProtocolPoolAndRdmaTest(tu.CkptTestBase):
    def test_stdlib_framing_hrw_and_rdma_abi(self):
        self.assertNotIn("torch", sys.modules)
        self.assertEqual(ctypes.sizeof(ckpt_rdma.RdmaInfo), 88)
        self.assertIs(type(ckpt_rdma.is_library_loaded()), bool)
        if ckpt_rdma._LIB is not None:
            self.assertIs(ckpt_rdma._LIB.ckpt_rdma_open.restype, ctypes.c_void_p)
        self.assertIs(
            importlib.import_module("rtp_llm.resident_weights.ckpt_store").MemfdPool,
            cs.MemfdPool,
        )
        c1, c2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        rfd, wfd = os.pipe()
        try:
            os.write(wfd, b"hello-memfd")
            os.close(wfd)
            wfd = -1
            store.send_message(c1, {"op": "TEST", "n": 1}, fds=[rfd])
            hdr, rfds = store.recv_message(c2)
            self.assertEqual(
                (hdr["op"], os.read(rfds[0], 32)), ("TEST", b"hello-memfd")
            )
            store._close(rfds)
            cs.write_tcp_frame(c1, {"op": "PING", "x": 42}, b"payload")
            th, pay = cs.read_tcp_frame(c2)
            self.assertEqual((th["op"], th["x"], pay), ("PING", 42, b"payload"))
        finally:
            cs.close_fds((wfd, rfd))
            c1.close()
            c2.close()
        ps = [cs.make_peer(f"p{i}", "127.0.0.1", 61000 + i, 9, 9, 0) for i in range(4)]
        ow = {cs.select_owner(f"k-{i}", ps, 9)["peer_id"] for i in range(64)}
        a, b = (
            cs.select_owner("k-10", s, 9)["peer_id"] for s in (ps, list(reversed(ps)))
        )
        self.assertEqual((len(ow), a), (4, b))

    def test_sealed_lru_single_flight_watermark_and_deferred_mr(self):
        high = False
        wm = cs.MemfdPool(
            4096,
            0.80,
            0.60,
            sample_fn=lambda u: (850 if high and u > 600 else 400, 1000),
        )
        try:
            for i in range(3):
                idn = cs.stat_file_identity(self.wb(f"w{i}.bin", bytes([65 + i]) * 300))
                self.assertTrue(wm.fill_from_file(f"wk{i}", *idn, 0, 300))
            high = True
            self.assertGreaterEqual(wm.evict_to_watermark(), 300)
            self.assertLessEqual(wm.stats()["mem_used_bytes"], 600)
        finally:
            wm.close()
        unmap, closed, pool = [], [], cs.MemfdPool(max_bytes=2048)
        idns = [
            cs.stat_file_identity(self.wb(f"{c}.bin", c.encode() * 1024)) for c in "abc"
        ]
        with patch.object(ckpt_rdma, "mmap_ro", lambda _f, l: 0x1000 + l), patch.object(
            ckpt_rdma, "munmap", lambda a, l: unmap.append((a, l))
        ), patch.object(
            ckpt_rdma, "reg_mr", lambda c, *_a, **_k: (c + 1, 9, 100, 0)
        ), patch.object(
            ckpt_rdma, "dereg_mr", closed.append
        ):
            loads, lk, bar, res = 0, threading.Lock(), threading.Barrier(6), []

            def loader(p, m, s, off, ln):
                nonlocal loads
                with lk:
                    loads += 1
                time.sleep(0.03)
                return cs.create_sealed_memfd_from_file(p, m, s, off, ln)

            ths = [
                threading.Thread(
                    target=lambda: (
                        bar.wait(),
                        res.append(
                            pool.fill_from_file("k1", *idns[0], 0, 1024, loader)
                        ),
                    )
                )
                for _ in range(6)
            ]
            [t.start() for t in ths]
            [t.join() for t in ths]
            self.assertEqual((res, loads), ([True] * 6, 1))
            self.assertIsNotNone(pool.acquire_rdma_lease("k1", 77))
            fd1, sz1 = pool.dup_for_read("k1", False)
            self.assertEqual((sz1, fcntl.fcntl(fd1, 1034) & 0xF), (1024, 0xF))
            with self.assertRaises(OSError):
                os.write(fd1, b"X")
            self.assertTrue(
                pool.fill_from_file("k2", *idns[1], 0, 1024)
                and pool.fill_from_file("k3", *idns[2], 0, 1024)
            )
            self.assertIsNone(pool.dup_for_read("k1"))
            self.assertEqual((os.pread(fd1, 1024, 0), closed), (b"a" * 1024, []))
            os.close(fd1)
            pool.release_rdma_lease("k1")
            self.assertEqual((len(closed), len(unmap)), (1, 1))
            pool.close()

    def test_multi_nic_4rail_striping_and_legacy_1rail_fallback(self):
        sz = 4 << 20
        blob = os.urandom(sz)
        real, mt, fsz = cs.stat_file_identity(self.wb("m.safetensors", blob))
        fk, tok, s_infs = cs.make_file_key(real, mt, fsz), "m_tok", []
        for i in range(4):
            inf = ckpt_rdma.RdmaInfo()
            inf.dev_name = f"mlx5_bond_{i}".encode()
            inf.gid = (ctypes.c_uint8 * 16)(*([1] * 15 + [i + 1]))
            s_infs.append((100 + i, inf))
        c_infs = [(200 + i, s_infs[i][1]) for i in range(4)]
        rmem, src, calls = bytearray(blob), bytearray(sz), []
        rb = ctypes.addressof((ctypes.c_char * sz).from_buffer(rmem))
        la = ctypes.addressof((ctypes.c_char * sz).from_buffer(src))
        lks = {cp: 500 + cp for cp, _ in c_infs}
        fqpc = lambda cp, inf: (
            9000 + cp,
            {
                "qpn": cp,
                "psn": 1,
                "lid": 0,
                "gid": inf.gid_hex,
                "mtu": 3,
                "dev": inf.device_name,
            },
        )

        def fmul(ops, _t):
            calls.append(list(ops))
            [ctypes.memmove(d, ctypes.c_void_p(r), n) for _, d, _, r, _, n in ops]

        nop = lambda *_: None
        pm = {
            "open_ctxs": lambda s="", **_: c_infs if not s else [c_infs[0]],
            "close_ctx": nop,
            "mmap_ro": lambda *_: rb,
            "munmap": nop,
            "reg_mr": lambda c, *_a, **_k: (300 + c, 11, 700 + c, 0),
            "dereg_mr": nop,
            "qp_create": fqpc,
            "qp_connect": nop,
            "qp_destroy": nop,
            "qp_read": lambda q, d, lk, r, rk, n, t: fmul([(q, d, lk, r, rk, n)], t),
            "qp_read_multi": fmul,
        }
        with ExitStack() as es:
            [es.enter_context(patch.object(ckpt_rdma, k, fn)) for k, fn in pm.items()]
            kw = dict(auth_token=tok, allowed_roots=(self.tmpdir,), transport="rdma")
            try:
                srv = tu.make_daemon(tu.unique_socket("mn"), **kw)
                srv.start()
                self.daemons.append(srv)
                cli = cs.CkptCacheClient(
                    tu.unique_socket("mc"), 5.0, True, auth_token=tok
                )
                ref = cs.ChunkRef(
                    f"{fk}:0", 0, fsz, host="127.0.0.1", port=srv.bound_port
                )
                pl, got, mv = (
                    cs.ShardPlan(fk, real, mt, fsz, [ref]),
                    bytearray(),
                    memoryview(src),
                )
                ok = cli.read_remote_range_rdma(
                    ref,
                    pl,
                    0,
                    sz,
                    lambda: (la, lks, mv),
                    lambda b, _d, n: got.extend(src[b : b + n]),
                )
                self.assertTrue(ok and bytes(got) == blob)
                self.assertEqual(
                    (len(calls), len(calls[0]), len({x[0] for x in calls[0]})),
                    (1, 4, 4),
                )
                cli.release_shard_leases(pl)
                cli.close()
                srv1 = tu.make_daemon(tu.unique_socket("mn1"), **kw)
                with patch.object(ckpt_rdma, "open_ctxs", return_value=[s_infs[0]]):
                    srv1.start()
                self.daemons.append(srv1)
                c1 = cs.CkptCacheClient(
                    tu.unique_socket("mo"), 5.0, True, auth_token=tok
                )
                r1 = cs.ChunkRef(
                    f"{fk}:0", 0, fsz, host="127.0.0.1", port=srv1.bound_port
                )
                pl1 = cs.ShardPlan(fk, real, mt, fsz, [r1])
                g1, lk0 = bytearray(), lks[c_infs[0][0]]
                cb1 = lambda b, _d, n: g1.extend(src[b : b + n])
                ok1 = c1.read_remote_range_rdma(
                    r1, pl1, 0, sz, lambda: (la, lk0, mv), cb1
                )
                self.assertTrue(ok1 and bytes(g1) == blob)
                c1.release_shard_leases(pl1)
                c1.close()
                pl1.close()
                pl.close()
            finally:
                tu.stop_daemons(self.daemons)


class DistributedClusterTest(tu.CkptTestBase):
    def test_4node_sharding_tcp_fallback_and_chaos(self):
        socks, nodes = self.c4(max_cache_bytes=4 << 20, peer_dead_timeout_s=0.6)
        blobs = [
            (
                self.wb(f"s{i}.safetensors", bytes([70 + i]) * 262144),
                bytes([70 + i]) * 262144,
            )
            for i in range(6)
        ]
        cli, owners = cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False), set()
        for r in range(2):
            for p, exp in blobs:
                with cli.lookup_shard(p) as pl:
                    self.assertEqual(_read_plan(cli, pl, owners), exp)
            r == 0 and self.assertGreaterEqual(len(owners), 3)
        st = tu.sum_pool_stats(nodes, ("remote_hits", "cold_fills"))
        self.assertTrue(st["cold_fills"] > 0 and st["remote_hits"] > 0)
        tok = nodes[0]._auth_token
        tsrv = tu.make_daemon(
            tu.unique_socket("tfb"),
            transport="tcp",
            auth_token=tok,
            allowed_roots=(self.tmpdir,),
        )
        tsrv.start()
        self.daemons.append(tsrv)
        rcli, p0 = cs.CkptCacheClient(socks[0], 5.0, True, auth_token=tok), blobs[0][0]
        fr = cs.ChunkRef("missing", 0, 16, host="127.0.0.1", port=tsrv.bound_port)
        fpl = cs.ShardPlan("fk", p0, *cs.stat_file_identity(p0)[1:], [fr])
        self.assertFalse(
            rcli.read_remote_range_rdma(
                fr, fpl, 0, 16, lambda: (0, 0, memoryview(b"")), lambda *_: 0
            )
        )
        fpl.close()
        rcli.close()
        vp = nodes[2].bound_port
        nodes[2].stop()
        tu.wait_ring_size(nodes[0], 3, 2.0)
        for p, _e in blobs:
            with cli.lookup_shard(p) as pl:
                self.assertTrue(all(c.port != vp for c in pl.chunks if not c.is_local))
        ps_s = [",".join(f"127.0.0.1:{n.bound_port}" for n in nodes)]
        re = tu.make_daemon(
            socks[2],
            advertise_host="127.0.0.1",
            auth_token=tok,
            listen_port=vp,
            allowed_roots=(self.tmpdir,),
            peer_dead_timeout_s=0.6,
            peers=ps_s,
        )
        re.start()
        self.daemons[2] = re
        tu.wait_ring_size(nodes[0], 4, 2.0)
        self.assertIsNone(
            cs.CkptCacheClient(tu.unique_socket("m"), 1.0).lookup_shard(p0)
        )

    def test_redis_zset_peer_discovery_and_pool_isolation(self):
        zs, zlk = {}, threading.Lock()
        env = {"UT_R": "redis://s:p%23w@127.0.0.1:6379/1", "UT_A": "PA", "UT_B": "PB"}
        with patch.dict(sys.modules, {"redis": _fake_redis(zs, zlk)}), patch.dict(
            os.environ, env
        ):
            ds = []
            for i, pe in (
                (0, "UT_A"),
                (1, "UT_A"),
                (2, "UT_A"),
                (3, "UT_A"),
                (4, "UT_B"),
            ):
                d = tu.make_daemon(
                    tu.unique_socket(f"r{i}"),
                    auth_token="tok",
                    allowed_roots=(self.tmpdir,),
                    redis_uri_env="UT_R",
                    redis_pool_env=pe,
                    peer_dead_timeout_s=2.0,
                )
                d.start()
                self.daemons.append(d)
                ds.append(d)
            tu.wait_ring_size(ds[0], 4, 3.0)
            self.assertEqual(
                (len(ds[0]._active_ring(True)), len(ds[4]._active_ring(True))), (4, 1)
            )
            rep = cs.CkptCacheClient(ds[0]._socket_name, 2.0, False)._uds_call(
                {"op": "STATUS"}
            )[0]
            self.assertEqual(rep["redis_pool"], "ckpt_cache:pool:PA")
            ds[3].stop()
            with zlk:
                self.assertEqual(len(zs["ckpt_cache:pool:PA"]), 3)

    def test_security_auth_allowlist_path_and_digest_gates(self):
        loc = cs.CkptCacheDaemon(tu.unique_socket("notcp"), max_cache_bytes=1 << 20)
        loc.start()
        self.daemons.append(loc)
        self.assertEqual(
            (loc.bound_port, loc._tcp_sock, loc._listen_host), (0, None, "127.0.0.1")
        )
        rd, od = join(self.tmpdir, "allowed"), join(self.tmpdir, "outside")
        os.makedirs(rd)
        os.makedirs(od)
        gd = os.urandom(64 * 1024)
        gp, tp = self.wb("allowed/good.safetensors", gd), self.wb("allowed/s.txt", b"s")
        ep, sp = self.wb("outside/evil.safetensors", b"evil"), join(
            rd, "escape.safetensors"
        )
        os.symlink(ep, sp)
        tok = "cluster-shared-secret"
        srv = tu.make_daemon(
            tu.unique_socket("sec"),
            auth_token=tok,
            allowed_roots=(rd,),
            peers=("127.0.0.1:61239",),
            peer_dead_timeout_s=0.3,
        )
        srv.start()
        self.daemons.append(srv)

        def tcall(req, ctok=""):
            with socket.create_connection(("127.0.0.1", srv.bound_port), 2.0) as s:
                cs.write_tcp_frame(s, req, token=ctok)
                return cs.read_tcp_frame(s)[0]

        stale = {
            "op": "HEARTBEAT",
            "peer": {},
            "protocol": cs.PROTOCOL_VERSION,
            "auth_ts": time.time() - 3600.0,
            "auth_nonce": "s",
        }
        stale["auth"] = cs._frame_mac(stale, tok)
        bp = cs._sign_frame({"op": "HEARTBEAT", "peer": {}}, tok)
        bp["protocol"] = 999
        for req, ct in (
            ({"op": "GET_RANGE", "path": gp}, ""),
            ({"op": "HEARTBEAT", "peer": {}}, "bad"),
            (bp, ""),
            (stale, ""),
        ):
            self.assertEqual(tcall(req, ct)["error"], "unauthorized")
        for pid, h, port in (
            ("127.0.0.1:61999", "127.0.0.1", 61999),
            ("10.9.9.9:61239", "10.9.9.9", 61239),
            ("127.0.0.1:69999", "127.0.0.1", 61239),
        ):
            self.assertEqual(
                tcall({"op": "HEARTBEAT", "peer": tu.peer_dict(h, port, pid)}, tok)[
                    "error"
                ],
                "peer_not_allowed",
            )
        self.assertEqual(
            tcall({"op": "HEARTBEAT", "peer": tu.peer_dict("127.0.0.1", 61239)}, tok)[
                "status"
            ],
            "OK",
        )
        time.sleep(0.35)
        self.assertEqual(len(srv._active_ring(True)), 1)
        [
            srv._record_peer(tu.peer_dict("127.0.0.1", 20000 + i))
            for i in range(cs._MAX_LIVE_PEERS + 10)
        ]
        self.assertEqual(len(srv._live_peers), cs._MAX_LIVE_PEERS)
        for bad in (join(rd, "..", "outside", "evil.safetensors"), sp, ep, tp):
            req = {
                "op": "GET_RANGE",
                "path": bad,
                "chunk_index": 0,
                "rel_offset": 0,
                "length": 4,
            }
            self.assertEqual(tcall(req, tok)["status"], "BYPASS")
            self.assertIsNone(
                cs.CkptCacheClient(srv._socket_name, 2.0).lookup_shard(bad)
            )
        idn = cs.stat_file_identity(gp)
        fk = cs.make_file_key(*idn)
        pl = cs.ShardPlan(
            fk,
            gp,
            idn[1],
            idn[2],
            [cs.ChunkRef(f"{fk}:0", 0, len(gd), host="127.0.0.1", port=srv.bound_port)],
        )
        self.assertEqual(
            _read_plan(
                cs.CkptCacheClient(tu.unique_socket("sc"), 2.0, False, auth_token=tok),
                pl,
            ),
            gd,
        )

    def test_cooldown_protocol_mismatch_and_timeout_fallback(self):
        sock, p = tu.unique_socket("unavail"), self.wb("w.safetensors", b"hello-ckpt")
        cli = cs.CkptCacheClient(sock, 5.0, unavailable_cooldown_s=0.35)
        calls, orig = 0, cli._uds_call

        def counted(req, timeout_s=None):
            nonlocal calls
            calls += 1
            return orig(req, timeout_s=timeout_s)

        cli._uds_call = counted
        with self.assertLogs(level="WARNING") as cm:
            self.assertEqual((cli.lookup_shard(p), cli.lookup_shard(p)), (None, None))
        self.assertEqual((len(cm.output), calls), (1, 1))
        time.sleep(0.4)
        d = tu.make_daemon(sock)
        d.start()
        self.daemons.append(d)
        cli._uds_call = orig
        with patch.object(cli, "_uds_call", side_effect=socket.timeout("slow")):
            self.assertIsNone(cli.lookup_shard(p))
        with cli.lookup_shard(p) as pl:
            self.assertTrue(pl and len(pl.chunks) == 1 and pl.chunks[0].is_local)
        mm = cs.CkptCacheClient(tu.unique_socket("mm"), 5.0, unavailable_cooldown_s=5.0)
        mm._uds_call = lambda _r, timeout_s=None: (
            {"status": "OK", "protocol": 999},
            [],
        )
        with self.assertLogs(level="WARNING") as mml:
            self.assertEqual((mm.lookup_shard(p), mm.lookup_shard(p)), (None, None))
        self.assertTrue(len(mml.output) == 1 and "protocol mismatch" in mml.output[0])


if __name__ == "__main__":
    unittest.main()
