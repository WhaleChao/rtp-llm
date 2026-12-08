"""Pure-stdlib unit, multi-NIC RDMA ABI/MR, security & 4-node chaos tests."""

import ctypes, fcntl, importlib, os, socket, sys, threading, time, types, unittest
from unittest.mock import MagicMock, patch
from rtp_llm.resident_weights import ckpt_rdma, ckpt_store as cs, store
from rtp_llm.resident_weights.test import _ckpt_test_util as tu


def _fake_redis(zs, lock):
    class _R:
        @classmethod
        def from_url(cls, _u, **k):
            assert k["protocol"] == 2
            return cls()

        pipeline, close = (lambda s: s), (lambda s: None)

        def __init__(s):
            s.ops = []

        def _q(s, op, *a):
            s.ops.append((op, *a))
            return s

        zadd = lambda s, k, m: s._q("zadd", k, m)
        zremrangebyscore = lambda s, k, _a, b: s._q("rem", k, float(b[1:]))
        expire = lambda s, k, _t: s._q("exp", k)
        zrangebyscore = lambda s, k, a, _b: s._q("rng", k, float(a[1:]))

        def zrem(s, k, *ms):
            with lock:
                c = zs[k] if k in zs else {}
                return sum(1 for m in ms if c.pop(m, None) is not None)

        def execute(s):
            ops, s.ops, out = s.ops, [], []
            with lock:
                for op, k, *a in ops:
                    c = zs.setdefault(k, {})
                    if op == "zadd":
                        c.update({m: float(v) for m, v in a[0].items()})
                        out.append(len(a[0]))
                    elif op == "rem":
                        [c.pop(m, None) for m in [m for m, v in c.items() if v < a[0]]]
                        out.append(0)
                    else:
                        out.append(
                            sorted(m for m, v in c.items() if v >= a[0])
                            if op == "rng"
                            else True
                        )
            return out

    return types.SimpleNamespace(Redis=_R)


def _read_plan(cli, pl, owners=None):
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
        mod = importlib.import_module("rtp_llm.resident_weights.ckpt_store")
        self.assertIs(mod.MemfdPool, cs.MemfdPool)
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
        a = cs.select_owner("k-10", ps, 9)["peer_id"]
        b = cs.select_owner("k-10", list(reversed(ps)), 9)["peer_id"]
        self.assertEqual((len(ow), a), (4, b))

    def test_sealed_lru_single_flight_watermark_and_deferred_mr(self):
        high = False
        sfn = lambda u: (850 if high and u > 600 else 400, 1000)
        wm = cs.MemfdPool(4096, 0.80, 0.60, sample_fn=sfn)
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
        pm = dict(
            mmap_ro=lambda _f, l: 0x1000 + l,
            munmap=lambda a, l: unmap.append((a, l)),
            reg_mr=lambda c, *_a, **_k: (c + 1, 9, 100, 0),
            dereg_mr=closed.append,
        )
        with patch.multiple(ckpt_rdma, **pm):
            loads, lk, bar, res = 0, threading.Lock(), threading.Barrier(6), []

            def loader(p, m, s, off, ln):
                nonlocal loads
                with lk:
                    loads += 1
                time.sleep(0.03)
                return cs.create_sealed_memfd_from_file(p, m, s, off, ln)

            go = lambda: (
                bar.wait(),
                res.append(pool.fill_from_file("k1", *idns[0], 0, 1024, loader)),
            )
            ths = [threading.Thread(target=go) for _ in range(6)]
            [t.start() for t in ths]
            [t.join() for t in ths]
            self.assertEqual((res, loads), ([True] * 6, 1))
            self.assertIsNotNone(pool.acquire_rdma_lease("k1", 77))
            fd1, sz1 = pool.dup_for_read("k1", False)
            self.assertEqual((sz1, fcntl.fcntl(fd1, 1034) & 0xF), (1024, 0xF))
            with self.assertRaises(OSError):
                os.write(fd1, b"X")
            self.assertTrue(pool.fill_from_file("k2", *idns[1], 0, 1024))
            self.assertTrue(pool.fill_from_file("k3", *idns[2], 0, 1024))
            self.assertIsNone(pool.dup_for_read("k1"))
            self.assertEqual((os.pread(fd1, 1024, 0), closed), (b"a" * 1024, []))
            os.close(fd1)
            pool.release_rdma_lease("k1")
            self.assertEqual((len(closed), len(unmap)), (1, 1))
            l1 = pool.acquire_rdma_lease("k1", 77)
            if l1 is None:
                self.assertTrue(pool.fill_from_file("k1", *idns[0], 0, 1024))
                l1 = pool.acquire_rdma_lease("k1", 77)
            self.assertTrue(pool.fill_from_file("k2", *idns[1], 0, 1024))
            self.assertTrue(pool.fill_from_file("k3", *idns[2], 0, 1024))
            self.assertEqual(len(pool._deferred_mrs), 1)
            self.assertTrue(pool.fill_from_file("k1", *idns[0], 0, 1024))
            l2 = pool.acquire_rdma_lease("k1", 77)
            self.assertTrue(pool.fill_from_file("k2", *idns[1], 0, 1024))
            self.assertTrue(pool.fill_from_file("k3", *idns[2], 0, 1024))
            self.assertEqual(len(pool._deferred_mrs), 2)
            self.assertTrue(pool.fill_from_file("k1", *idns[0], 0, 1024))
            l3 = pool.acquire_rdma_lease("k1", 77)
            self.assertNotEqual(l1[3], l2[3])
            self.assertNotEqual(l2[3], l3[3])
            pool.release_rdma_lease("k1", l1[3])
            self.assertEqual((len(closed), len(pool._deferred_mrs)), (2, 1))
            self.assertEqual(pool._rdma_mrs["k1"][4], 1)
            pool.release_rdma_lease("k1", l2[3])
            self.assertEqual((len(closed), len(pool._deferred_mrs)), (3, 0))
            self.assertEqual(pool._rdma_mrs["k1"][4], 1)
            pool.release_rdma_lease("k1", l3[3])
            self.assertEqual(pool._rdma_mrs["k1"][4], 0)
            pool.release_rdma_lease("other", l3[3])
            pool.release_rdma_lease("k1", -1)
            l4 = pool.acquire_rdma_lease("k1", 77)
            self.assertEqual(l4[3], l3[3])
            pool.release_rdma_lease("k1", l4[3])
            pool._deferred_mrs[9999] = [-1, 0, 0, {}, 0, True, False, 9999, "k1"]
            pool._mr_by_id[9999] = pool._deferred_mrs[9999]
            pool.clear()
            self.assertEqual((pool._deferred_mrs, pool._mr_by_id), ({}, {}))
            pool.close()

    def test_rdma_session_deferred_mr_stale_release_and_leak_free(self):
        tok = "rdma_sess_tok"
        files = [self.wb(f"f{i}.safetensors", bytes([65 + i]) * 1024) for i in range(3)]
        ids = [cs.stat_file_identity(p) for p in files]
        fks = [cs.make_file_key(*ident) for ident in ids]
        cks = [f"{fk}:0" for fk in fks]
        sinfo = ckpt_rdma.RdmaInfo()
        sinfo.dev_name = b"mlx5_0"
        sinfo.gid = (ctypes.c_uint8 * 16)(*([1] * 16))
        lk, next_addr, next_mr = threading.Lock(), 0x10000, 1000
        mmaps, unmaps, regs, deregs = [], [], [], []
        live_fds, counts = set(), [0, 0]
        orig_open, orig_dup = os.open, os.dup
        orig_memfd, orig_close_fds = cs._MEMFD, cs.close_fds

        def tracked_open(path, flags, *a, **kw):
            fd = orig_open(path, flags, *a, **kw)
            if type(path) is str and path.startswith((self.tmpdir, "/proc/self/fd/")):
                with lk:
                    live_fds.add(fd)
                    counts[0] += 1
            return fd

        def tracked_dup(fd):
            nfd = orig_dup(fd)
            with lk:
                live_fds.add(nfd)
                counts[0] += 1
            return nfd

        def tracked_memfd(name, flags):
            fd = orig_memfd(name, flags)
            if fd >= 0:
                with lk:
                    live_fds.add(fd)
                    counts[0] += 1
            return fd

        def tracked_close_fds(fds):
            fl = [fd for fd in fds if fd >= 0]
            with lk:
                for fd in fl:
                    if fd in live_fds:
                        live_fds.remove(fd)
                        counts[1] += 1
            orig_close_fds(fl)

        def fake_mmap(_fd, ln):
            nonlocal next_addr
            with lk:
                addr = next_addr
                next_addr += 0x1000
                mmaps.append((addr, ln))
            return addr

        def fake_munmap(addr, ln):
            with lk:
                unmaps.append((addr, ln))

        def fake_reg(cp, *_a, **_k):
            nonlocal next_mr
            with lk:
                mp = next_mr
                next_mr += 1
                regs.append(mp)
            return mp, 11, 700 + cp, 0

        def fake_dereg(mp):
            with lk:
                deregs.append(mp)

        nop = lambda *_: None
        pm = dict(
            open_ctxs=lambda *_a, **_k: [(100, sinfo)],
            close_ctx=nop,
            rail_key=lambda _inf: "eth0",
            qp_create=lambda cp, inf: (
                9000 + cp,
                {
                    "qpn": cp,
                    "psn": 1,
                    "lid": 0,
                    "gid": inf.gid_hex,
                    "mtu": 3,
                    "dev": "eth0",
                },
            ),
            qp_connect=nop,
            qp_destroy=nop,
            mmap_ro=fake_mmap,
            munmap=fake_munmap,
            reg_mr=fake_reg,
            dereg_mr=fake_dereg,
        )
        with (
            patch.multiple(ckpt_rdma, **pm),
            patch.object(os, "open", tracked_open),
            patch.object(os, "dup", tracked_dup),
            patch.object(cs, "_MEMFD", tracked_memfd),
            patch.object(cs, "close_fds", tracked_close_fds),
        ):
            srv = tu.make_daemon(
                tu.unique_socket("rsess"),
                auth_token=tok,
                allowed_roots=(self.tmpdir,),
                transport="rdma",
                max_cache_bytes=2048,
            )
            srv.start()
            self.daemons.append(srv)
            try:
                with socket.create_connection(("127.0.0.1", srv.bound_port), 2.0) as s:

                    def rpc(req):
                        cs.write_tcp_frame(s, req, token=tok)
                        return cs.read_tcp_frame(s, token=tok)[0]

                    hs = rpc(
                        {
                            "op": "RDMA_CONNECT",
                            "qpn": 1,
                            "psn": 1,
                            "lid": 0,
                            "gid": "00" * 16,
                            "mtu": 3,
                            "dev": "eth0",
                        }
                    )
                    self.assertEqual(hs["status"], "OK")
                    r1 = rpc(
                        {
                            "op": "RDMA_LEASE",
                            "path": files[0],
                            "file_key": fks[0],
                            "chunk_index": 0,
                        }
                    )
                    self.assertEqual((r1["status"], r1["chunk_key"]), ("OK", cks[0]))
                    l1 = r1["lease_id"]
                    self.assertGreater(l1, 0)
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 1)

                    self.assertTrue(
                        srv.pool.fill_from_file(
                            cks[1], *ids[1], 0, 1024, file_key=fks[1]
                        )
                    )
                    self.assertTrue(
                        srv.pool.fill_from_file(
                            cks[2], *ids[2], 0, 1024, file_key=fks[2]
                        )
                    )
                    self.assertNotIn(cks[0], srv.pool._rdma_mrs)
                    self.assertEqual(list(srv.pool._deferred_mrs), [l1])
                    self.assertEqual(len(unmaps), 0)

                    self.assertTrue(
                        srv.pool.fill_from_file(
                            cks[0], *ids[0], 0, 1024, file_key=fks[0]
                        )
                    )
                    r2 = rpc(
                        {
                            "op": "RDMA_LEASE",
                            "path": files[0],
                            "file_key": fks[0],
                            "chunk_index": 0,
                        }
                    )
                    self.assertEqual(r2["status"], "OK")
                    l2 = r2["lease_id"]
                    self.assertNotEqual(l1, l2)
                    self.assertEqual(list(srv.pool._deferred_mrs), [l1])
                    self.assertEqual(set(srv.pool._mr_by_id), {l1, l2})

                    rel1 = rpc(
                        {"op": "RDMA_RELEASE", "chunk_key": cks[0], "lease_id": l1}
                    )
                    self.assertEqual(rel1["status"], "OK")
                    self.assertEqual(srv.pool._deferred_mrs, {})
                    self.assertEqual(set(srv.pool._mr_by_id), {l2})
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 1)
                    self.assertEqual((len(unmaps), len(deregs)), (1, 1))

                    stale = rpc(
                        {"op": "RDMA_RELEASE", "chunk_key": cks[0], "lease_id": l1}
                    )
                    self.assertEqual(stale["status"], "OK")
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 1)
                    self.assertEqual((len(unmaps), len(deregs)), (1, 1))

                    xkey = rpc(
                        {"op": "RDMA_RELEASE", "chunk_key": cks[1], "lease_id": l2}
                    )
                    self.assertEqual(xkey["status"], "OK")
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 1)

                    rel2 = rpc(
                        {"op": "RDMA_RELEASE", "chunk_key": cks[0], "lease_id": l2}
                    )
                    self.assertEqual(rel2["status"], "OK")
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 0)
                    srv.pool.clear()
                    self.assertEqual(
                        (
                            srv.pool._deferred_mrs,
                            srv.pool._mr_by_id,
                            srv.pool._rdma_mrs,
                        ),
                        ({}, {}, {}),
                    )

                    r3 = rpc(
                        {
                            "op": "RDMA_LEASE",
                            "path": files[0],
                            "file_key": fks[0],
                            "chunk_index": 0,
                        }
                    )
                    l3 = r3["lease_id"]
                    srv.pool.clear()
                    self.assertEqual(list(srv.pool._deferred_mrs), [l3])
                    leg = rpc({"op": "RDMA_RELEASE", "chunk_key": cks[0]})
                    self.assertEqual(leg["status"], "OK")
                    self.assertEqual(
                        (srv.pool._deferred_mrs, srv.pool._mr_by_id), ({}, {})
                    )
            finally:
                srv.stop()
                self.daemons.remove(srv)
            self.assertEqual(
                (srv.pool._deferred_mrs, srv.pool._mr_by_id, srv.pool._rdma_mrs),
                ({}, {}, {}),
            )
            self.assertEqual(sorted(mmaps), sorted(unmaps))
            self.assertEqual(sorted(regs), sorted(deregs))
            self.assertGreater(counts[0], 0)
            self.assertEqual((counts[0], live_fds), (counts[1], set()))

    def test_multi_nic_4rail_striping_and_legacy_1rail_fallback(self):
        sz, calls = 4 << 20, []
        blob, tok, s_infs, c_infs = os.urandom(sz), "m_tok", [], []
        fp = self.wb("m.safetensors", blob)
        vmap = {}
        for i in range(4):
            si, ci = ckpt_rdma.RdmaInfo(), ckpt_rdma.RdmaInfo()
            sd, cd = f"mlx5_{10 + i}".encode(), f"mlx5_{20 + i}".encode()
            si.dev_name, ci.dev_name = sd, cd
            si.gid = (ctypes.c_uint8 * 16)(*([1] * 15 + [i + 1]))
            ci.gid = (ctypes.c_uint8 * 16)(*([2] * 15 + [i + 1]))
            s_infs.append((100 + i, si))
            c_infs.append((200 + i, ci))
            vmap[cd.decode()] = f"eth{i}"
            vmap[sd.decode()] = f"eth{(i + 2) % 4}"
        rmem, src = bytearray(blob), bytearray(sz)
        rb = ctypes.addressof((ctypes.c_char * sz).from_buffer(rmem))
        la = ctypes.addressof((ctypes.c_char * sz).from_buffer(src))
        lks = {cp: 500 + cp for cp, _ in c_infs}
        fmul = lambda ops, _t: (
            calls.append(list(ops)),
            [ctypes.memmove(d, ctypes.c_void_p(r), n) for _, d, _, r, _, n in ops],
        )
        nop = lambda *_: None
        pm = dict(
            close_ctx=nop,
            mmap_ro=lambda *_: rb,
            munmap=nop,
            reg_mr=lambda c, *_a, **_k: (300 + c, 11, 700 + c, 0),
            dereg_mr=nop,
            rail_key=lambda inf: vmap[inf.device_name],
            qp_create=lambda cp, inf: (
                9000 + cp,
                {
                    "qpn": cp,
                    "psn": 1,
                    "lid": 0,
                    "gid": inf.gid_hex,
                    "mtu": 3,
                    "dev": vmap[inf.device_name],
                },
            ),
            qp_connect=nop,
            qp_destroy=nop,
            qp_read=lambda q, d, lk, r, rk, n, t: fmul([(q, d, lk, r, rk, n)], t),
            qp_read_multi=fmul,
        )
        with patch.multiple(ckpt_rdma, **pm):
            for idx, (sc, cl, lk) in enumerate(
                ((s_infs, c_infs, lks), ([s_infs[0]], [c_infs[0]], lks[c_infs[0][0]]))
            ):
                calls.clear()
                with patch.object(ckpt_rdma, "open_ctxs", side_effect=[sc, cl]):
                    srv = tu.make_daemon(
                        tu.unique_socket(f"mn{idx}"),
                        auth_token=tok,
                        allowed_roots=(self.tmpdir,),
                        transport="rdma",
                    )
                    srv.start()
                    self.daemons.append(srv)
                    cli = cs.CkptCacheClient(
                        tu.unique_socket(f"mc{idx}"), 5.0, True, auth_token=tok
                    )
                    _fk, ref, pl = tu.make_remote_plan(fp, "127.0.0.1", srv.bound_port)
                    got, mv = bytearray(), memoryview(src)
                    cb = lambda b, _d, n: got.extend(src[b : b + n])
                    ok = cli.read_remote_range_rdma(
                        ref, pl, 0, sz, lambda: (la, lk, mv), cb
                    )
                    self.assertTrue(ok and bytes(got) == blob)
                    if idx == 0:
                        self.assertEqual(
                            (len(calls), len(calls[0]), len({x[0] for x in calls[0]})),
                            (1, 4, 4),
                        )
                        self.assertEqual(
                            {(q, rk) for q, _, _, _, rk, _ in calls[0]},
                            {(9200, 802), (9201, 803), (9202, 800), (9203, 801)},
                        )
                    cli.release_shard_leases(pl)
                    cli.close()
                    pl.close()
                    srv.stop()
                    self.daemons.remove(srv)


class DistributedClusterTest(tu.CkptTestBase):
    def test_4node_sharding_tcp_fallback_and_chaos(self):
        socks, nodes = self.c4(max_cache_bytes=4 << 20, peer_dead_timeout_s=0.6)
        blobs = [
            (
                self.wb(f"s{i}.safetensors", bytes([70 + i]) * 65536),
                bytes([70 + i]) * 65536,
            )
            for i in range(16)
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
        _fk, fr, fpl = tu.make_remote_plan(p0, "127.0.0.1", tsrv.bound_port)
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
        rd, od = os.path.join(self.tmpdir, "allowed"), os.path.join(
            self.tmpdir, "outside"
        )
        os.makedirs(rd)
        os.makedirs(od)
        gd = os.urandom(64 * 1024)
        gp, tp = self.wb("allowed/good.safetensors", gd), self.wb("allowed/s.txt", b"s")
        ep, sp = self.wb("outside/evil.safetensors", b"evil"), os.path.join(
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
        bp = {**cs._sign_frame({"op": "HEARTBEAT", "peer": {}}, tok), "protocol": 999}
        for req, ct in (
            ({"op": "GET_RANGE", "path": gp}, ""),
            ({"op": "HEARTBEAT", "peer": {}}, "bad"),
            (bp, ""),
            (stale, ""),
        ):
            with self.subTest(op=req["op"], tok=ct):
                self.assertEqual(tcall(req, ct)["error"], "unauthorized")
        for pid, h, pt in (
            ("127.0.0.1:61999", "127.0.0.1", 61999),
            ("10.9.9.9:61239", "10.9.9.9", 61239),
            ("127.0.0.1:69999", "127.0.0.1", 61239),
        ):
            with self.subTest(pid=pid):
                self.assertEqual(
                    tcall({"op": "HEARTBEAT", "peer": tu.peer_dict(h, pt, pid)}, tok)[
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
        for bad in (os.path.join(rd, "..", "outside", "evil.safetensors"), sp, ep, tp):
            with self.subTest(bad=bad):
                self.assertEqual(
                    tcall(
                        {
                            "op": "GET_RANGE",
                            "path": bad,
                            "chunk_index": 0,
                            "rel_offset": 0,
                            "length": 4,
                        },
                        tok,
                    )["status"],
                    "BYPASS",
                )
                self.assertIsNone(
                    cs.CkptCacheClient(srv._socket_name, 2.0).lookup_shard(bad)
                )
        _fk, _ref, pl = tu.make_remote_plan(gp, "127.0.0.1", srv.bound_port)
        self.assertEqual(
            _read_plan(
                cs.CkptCacheClient(tu.unique_socket("sc"), 2.0, False, auth_token=tok),
                pl,
            ),
            gd,
        )
        ucli = cs.CkptCacheClient(srv._socket_name, 2.0, unavailable_cooldown_s=5.0)
        with patch(
            "rtp_llm.resident_weights.store._peer_uid", return_value=os.getuid() + 1
        ):
            with self.assertLogs(level="WARNING") as ul:
                self.assertEqual(
                    (ucli.lookup_shard(gp), ucli.lookup_shard(gp)), (None, None)
                )
            self.assertTrue(len(ul.output) == 1 and "peer UID differs" in ul.output[0])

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

    def test_parallel_memfd_fill_bypass_reason_and_rdma_idle_reconnect(self):
        payload = bytes((i * 13 + 7) & 0xFF for i in range(256 << 10))
        par_p = self.wb("parallel.safetensors", payload)
        par_idn = cs.stat_file_identity(par_p)
        with patch.object(cs, "_PARALLEL_FILL_THRESHOLD", 64 << 10), patch.object(
            cs, "_PARALLEL_FILL_STRIPE", 48 << 10
        ):
            rfd = cs.create_sealed_memfd_from_file(
                par_idn[0], par_idn[1], par_idn[2], 0, par_idn[2]
            )
        try:
            self.assertGreaterEqual(rfd, 0)
            self.assertEqual(fcntl.fcntl(rfd, 1034), cs._SEALS)
            got = bytearray()
            while len(got) < len(payload):
                got.extend(os.pread(rfd, len(payload) - len(got), len(got)))
            self.assertEqual(bytes(got), payload)
        finally:
            if rfd >= 0:
                os.close(rfd)

        small_p = self.wb("small.safetensors", b"a" * 1024)
        big_p = self.wb("big.safetensors", b"b" * 8192)
        d = tu.make_daemon(
            tu.unique_socket("why"),
            max_cache_bytes=4096,
            allowed_roots=(self.tmpdir,),
        )
        d.start()
        self.daemons.append(d)
        cli = cs.CkptCacheClient(d._socket_name, 2.0)
        with self.assertLogs(level="INFO") as fill_logs:
            with cli.lookup_shard(small_p) as pl:
                self.assertIsNotNone(pl)
        self.assertTrue(any("ckpt_store cold_fill" in l for l in fill_logs.output))
        with self.assertLogs(level="WARNING") as by_logs:
            self.assertIsNone(cli.lookup_shard(big_p))
        self.assertEqual(cli.last_lookup_status(), "bypass")
        self.assertEqual(cli.last_bypass_reason(), "size_exceeds_max_cache")
        self.assertTrue(any("size_exceeds_max_cache" in l for l in by_logs.output))

        fk, ref, plan = tu.make_remote_plan(small_p, "127.0.0.1", 61234)
        blk = 4096
        dig = cs._hash_blocks(memoryview(b"\x00" * 1024), 1024, blk, fk)
        rcli = cs.CkptCacheClient(tu.unique_socket("rc"), 2.0, True, auth_token="tok")
        peers = [
            [None, [(100, 1)], threading.Lock(), {}, 0],
            [None, [(100, 2)], threading.Lock(), {}, 0],
        ]
        peer_calls = 0

        def fake_peer(_h, _p):
            nonlocal peer_calls
            peer_calls += 1
            return peers[0 if peer_calls == 1 else 1]

        def fake_lease(peer, _key, _ref, _plan):
            if peer[1][0][1] == 1:
                raise EOFError("resident weight store connection closed")
            return (4096, [9], 1024, blk, dig, 1)

        buf = bytearray(1024)
        mv = memoryview(buf)
        try:
            with patch.object(
                rcli, "_get_rdma_peer", side_effect=fake_peer
            ), patch.object(
                rcli, "_get_rdma_lease", side_effect=fake_lease
            ), patch.object(
                cs.ckpt_rdma, "qp_read_multi", return_value=None
            ), patch.object(
                rcli, "_drop_rdma_peer", return_value=None
            ):
                ok = rcli.read_remote_range_rdma(
                    ref,
                    plan,
                    0,
                    1024,
                    lambda: (8192, 7, mv),
                    lambda _bo, _dst, _n: None,
                )
        finally:
            mv.release()
        self.assertTrue(ok)
        self.assertEqual(peer_calls, 2)
        self.assertEqual(rcli.last_rdma_status(), "ok")

    def test_connection_error_reconnect_peer_cooldown_local_fast_timeout_and_parallel_reg(
        self,
    ):
        small_p = self.wb("cd.safetensors", b"x" * 2048)
        fk, ref, plan = tu.make_remote_plan(small_p, "127.0.0.1", 61234)
        blk = 4096
        dig = cs._hash_blocks(memoryview(b"\x00" * 2048), 2048, blk, fk)

        # 1. ConnectionError triggers single reconnect on idle RDMA session.
        ccli = cs.CkptCacheClient(tu.unique_socket("crec"), 2.0, True, auth_token="tok")
        peers = [
            [None, [(100, 1)], threading.Lock(), {}, 0],
            [None, [(100, 2)], threading.Lock(), {}, 0],
        ]
        p_idx = [0]

        def next_peer(_h, _p):
            p = peers[min(p_idx[0], len(peers) - 1)]
            p_idx[0] += 1
            return p

        def lease_conn_err(peer, _k, _r, _pl):
            if peer[1][0][1] == 1:
                raise ConnectionError("resident weight store connection closed")
            return (4096, [9], 2048, blk, dig, 1)

        buf = bytearray(2048)
        mv = memoryview(buf)
        try:
            with patch.object(
                ccli, "_get_rdma_peer", side_effect=next_peer
            ), patch.object(
                ccli, "_get_rdma_lease", side_effect=lease_conn_err
            ), patch.object(
                cs.ckpt_rdma, "qp_read_multi", return_value=None
            ), patch.object(
                ccli, "_drop_rdma_peer", return_value=None
            ):
                ok = ccli.read_remote_range_rdma(
                    ref, plan, 0, 2048, lambda: (8192, 7, mv), lambda _a, _b, _c: None
                )
            self.assertTrue(ok)
            self.assertEqual(p_idx[0], 2)
            self.assertEqual(ccli.last_rdma_status(), "ok")

            # 2. Peer timeout cooldown skips peer, probes after expiry, and clears on success.
            cd_cli = cs.CkptCacheClient(
                tu.unique_socket("cd"),
                30.0,
                True,
                auth_token="tok",
                peer_timeout_cooldown_s=0.15,
            )
            fake_sock = MagicMock()
            peer_obj = [fake_sock, [(100, 1)], threading.Lock(), {}, 0]
            mode = ["timeout"]

            def lease_mode(_p, _k, _r, _pl):
                if mode[0] == "timeout":
                    raise TimeoutError("timed out")
                return (4096, [9], 2048, blk, dig, 2)

            with patch.object(
                cd_cli, "_get_rdma_peer", return_value=peer_obj
            ) as gp_m, patch.object(
                cd_cli, "_get_rdma_lease", side_effect=lease_mode
            ), patch.object(
                cs.ckpt_rdma, "qp_read_multi", return_value=None
            ), patch.object(
                cd_cli, "_drop_rdma_peer", return_value=None
            ):
                self.assertFalse(
                    cd_cli.read_remote_range_rdma(
                        ref,
                        plan,
                        0,
                        2048,
                        lambda: (8192, 7, mv),
                        lambda _a, _b, _c: None,
                    )
                )
                self.assertEqual(cd_cli.last_rdma_status(), "timeout")
                calls_after_tmo = gp_m.call_count
                # Immediate second call skips connecting due to cooldown.
                self.assertFalse(
                    cd_cli.read_remote_range_rdma(
                        ref,
                        plan,
                        0,
                        2048,
                        lambda: (8192, 7, mv),
                        lambda _a, _b, _c: None,
                    )
                )
                self.assertEqual(cd_cli.last_rdma_status(), "cooldown")
                self.assertEqual(gp_m.call_count, calls_after_tmo)
                # Wait past cooldown; probe runs with PEER_PROBE_TIMEOUT_S and clears cooldown.
                time.sleep(0.20)
                mode[0] = "ok"
                self.assertTrue(
                    cd_cli.read_remote_range_rdma(
                        ref,
                        plan,
                        0,
                        2048,
                        lambda: (8192, 7, mv),
                        lambda _a, _b, _c: None,
                    )
                )
                self.assertEqual(cd_cli.last_rdma_status(), "ok")
                self.assertGreaterEqual(gp_m.call_count, calls_after_tmo + 1)
                self.assertEqual(
                    fake_sock.settimeout.call_args_list[-1][0][0],
                    cs.PEER_PROBE_TIMEOUT_S,
                )
                self.assertTrue(
                    cd_cli.read_remote_range_rdma(
                        ref,
                        plan,
                        0,
                        2048,
                        lambda: (8192, 7, mv),
                        lambda _a, _b, _c: None,
                    )
                )
                self.assertEqual(fake_sock.settimeout.call_args_list[-1][0][0], 30.0)
        finally:
            mv.release()

        # 3. Local LOOKUP_SHARD timeout tightens to LOCAL_LOOKUP_FAST_TIMEOUT_S and resets on hit.
        lcli = cs.CkptCacheClient(
            tu.unique_socket("ltmo"), 60.0, False, peer_timeout_cooldown_s=30.0
        )
        seen_tos = []

        def fake_uds(_req, timeout_s=None):
            seen_tos.append(timeout_s)
            if len(seen_tos) <= 3:
                raise TimeoutError("timed out")
            # Return a minimal local fd ChunkRef descriptor
            rfd = os.open(small_p, os.O_RDONLY)
            return (
                {
                    "status": "OK",
                    "protocol": cs.PROTOCOL_VERSION,
                    "chunks": [
                        {
                            "chunk_key": f"{fk}:0",
                            "index": 0,
                            "offset": 0,
                            "length": 2048,
                            "fd_index": 0,
                        }
                    ],
                },
                [rfd],
            )

        with patch.object(lcli, "_uds_call", side_effect=fake_uds):
            self.assertIsNone(lcli.lookup_shard(small_p))
            self.assertIsNone(lcli.lookup_shard(small_p))
            self.assertIsNone(lcli.lookup_shard(small_p))
            with lcli.lookup_shard(small_p) as hit_pl:
                self.assertIsNotNone(hit_pl)
            with lcli.lookup_shard(small_p) as hit_pl2:
                self.assertIsNotNone(hit_pl2)
        self.assertEqual(
            seen_tos, [60.0, 60.0, cs.LOCAL_LOOKUP_FAST_TIMEOUT_S, cs.LOCAL_LOOKUP_FAST_TIMEOUT_S, 60.0]
        )

        # 4. MemfdPool._reg_ctx_list parallel registration & rollback.
        reg_seen, dereg_seen = [], []

        def mock_reg(cp, _addr, _len, lw=False, rr=True):
            del lw, rr
            reg_seen.append(cp)
            if cp == 3:
                return 0, 0, 0, 12
            return cp * 10, cp, cp * 100, 0

        def mock_dereg(mp):
            dereg_seen.append(mp)

        with patch.object(cs.ckpt_rdma, "reg_mr", side_effect=mock_reg), patch.object(
            cs.ckpt_rdma, "dereg_mr", side_effect=mock_dereg
        ):
            ok_p, mrs_p, err_p = cs.MemfdPool._reg_ctx_list(
                [1, 2, 4], 0x1000, cs._PARALLEL_FILL_THRESHOLD, False
            )
            self.assertTrue(ok_p)
            self.assertEqual(err_p, 0)
            self.assertEqual(sorted(mrs_p.keys()), [1, 2, 4])
            ok_f, mrs_f, err_f = cs.MemfdPool._reg_ctx_list(
                [1, 2, 3, 4], 0x1000, cs._PARALLEL_FILL_THRESHOLD, False
            )
            self.assertFalse(ok_f)
            self.assertEqual(mrs_f, {})
            self.assertEqual(err_f, 12)
            self.assertEqual(sorted(dereg_seen), [10, 20, 40])


if __name__ == "__main__":
    unittest.main()
