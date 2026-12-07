"""Pure-stdlib unit & 4-node cluster chaos tests for `ckpt_store`."""

import fcntl
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest

from rtp_llm.resident_weights import ckpt_store as cs
from rtp_llm.resident_weights import store
from rtp_llm.resident_weights.ckpt_store import (
    CkptCacheClient,
    CkptCacheDaemon,
    MemfdPool,
    PeerInfo,
)
from rtp_llm.resident_weights.test._ckpt_test_util import (
    start_4node_cluster,
    stop_daemons,
    sum_pool_stats,
    unique_socket,
    wait_ring_size,
    write_bytes,
)


class ProtocolAndPoolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="ckpt_pool_ut_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pure_stdlib_and_framing(self):
        self.assertNotIn("torch", sys.modules)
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
            cs.write_tcp_frame(c1, {"op": "PING", "x": 42}, b"payload-bytes")
            thdr, payload = cs.read_tcp_frame(c2)
            self.assertEqual(
                (thdr["op"], thdr["x"], payload), ("PING", 42, b"payload-bytes")
            )
        finally:
            cs.close_fds((wfd, rfd))
            c1.close()
            c2.close()

    def test_hrw_zero_free_floor_and_subchunking(self):
        self.assertEqual(cs.plan_chunks(0, 4096, 2048), [])
        self.assertEqual(cs.plan_chunks(1024, 4096, 2048), [(0, 0, 1024)])
        self.assertEqual(
            cs.plan_chunks(5 << 20, 2 << 20, 2 << 20),
            [(0, 0, 2 << 20), (1, 2 << 20, 2 << 20), (2, 4 << 20, 1 << 20)],
        )
        peers = [
            PeerInfo(f"p{i}", "127.0.0.1", 61000 + i, 1000, 1000, 0) for i in range(4)
        ]
        self.assertEqual(
            len({cs.select_owner(f"k-{i}", peers, 1000).peer_id for i in range(64)}), 4
        )
        self.assertEqual(
            cs.select_owner("k-10", peers, 1000).peer_id,
            cs.select_owner("k-10", list(reversed(peers)), 1000).peer_id,
        )

    def test_sealed_readonly_lru_and_single_flight(self):
        pool = MemfdPool(max_cache_bytes=2048)
        try:
            idents = [
                cs.stat_file_identity(
                    write_bytes(
                        os.path.join(self.tmpdir, f"{c}.bin"), c.encode() * 1024
                    )
                )
                for c in "abcd"
            ]
            loads, lock, barrier, results = (
                0,
                threading.Lock(),
                threading.Barrier(6),
                [],
            )

            def loader(p, m, s, off, ln):
                nonlocal loads
                with lock:
                    loads += 1
                time.sleep(0.03)
                return cs.create_sealed_memfd_from_file(p, m, s, off, ln)

            def worker():
                barrier.wait()
                results.append(
                    pool.fill_from_file("k1", *idents[0], 0, 1024, 0.0, loader)
                )

            threads = [threading.Thread(target=worker) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual((results, loads), ([True] * 6, 1))

            fd1, sz1 = pool.dup_for_read("k1", soft_pin_s=0.0)
            self.assertEqual((sz1, fcntl.fcntl(fd1, 1034) & 0x000F), (1024, 0x000F))
            with self.assertRaises(OSError):
                os.write(fd1, b"X")
            for idx, k in ((1, "k2"), (2, "k3")):
                self.assertTrue(
                    pool.fill_from_file(k, *idents[idx], 0, 1024, soft_pin_s=0.0)
                )
            self.assertIsNone(pool.dup_for_read("k1"))
            self.assertEqual(os.pread(fd1, 1024, 0), b"a" * 1024)
            os.close(fd1)

            for k in ("k2", "k3"):
                self.assertIsNotNone(pool.dup_for_read(k, soft_pin_s=30.0))
            self.assertFalse(pool.fill_from_file("k4", *idents[3], 0, 1024))
        finally:
            pool.close()

    def test_watermark_eviction(self):
        limit, high = 1000, False
        pool = MemfdPool(
            4096,
            0.80,
            0.60,
            sample_memory_fn=lambda u: (
                (850 if u > 600 else 500) if high else 400,
                limit,
            ),
        )
        try:
            for idx in range(3):
                ident = cs.stat_file_identity(
                    write_bytes(
                        os.path.join(self.tmpdir, f"w{idx}.bin"),
                        bytes([65 + idx]) * 300,
                    )
                )
                self.assertTrue(
                    pool.fill_from_file(f"wk{idx}", *ident, 0, 300, soft_pin_s=0.0)
                )
            high = True
            self.assertGreaterEqual(pool.evict_to_watermark(), 300)
            self.assertLessEqual(pool.stats()["mem_used_bytes"], 600)
        finally:
            pool.close()


class DistributedClusterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="ckpt_cluster_ut_")
        self.daemons = []

    def tearDown(self) -> None:
        stop_daemons(self.daemons)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_4node_sharding_1rtt_get_range_and_chaos_recovery(self):
        sockets, nodes, peers_file = start_4node_cluster(
            self.tmpdir,
            self.daemons,
            max_cache_bytes=2048 * 1024,
            chunk_threshold_bytes=1 << 20,
            sub_chunk_bytes=512 * 1024,
            peer_dead_timeout_s=0.6,
        )
        blobs = [
            (
                write_bytes(
                    os.path.join(self.tmpdir, f"s{i}.safetensors"),
                    (bytes([70 + i]) * 1024) * 600,
                ),
                (bytes([70 + i]) * 1024) * 600,
            )
            for i in range(4)
        ]
        big_data = b"".join(bytes([97 + (k % 26)]) * 4096 for k in range(384))
        big_p = write_bytes(os.path.join(self.tmpdir, "big.safetensors"), big_data)
        blobs.append((big_p, big_data))

        client = CkptCacheClient(sockets[0], timeout_s=5.0)
        owners = set()
        for round_idx in range(2):
            for path, expected in blobs:
                with client.lookup_shard(path) as plan:
                    self.assertIsNotNone(plan)
                    assembled = bytearray()
                    for c in plan.chunks:
                        if c.is_local:
                            owners.add("local")
                            assembled.extend(os.pread(c.fd, c.length, 0))
                        else:
                            owners.add(f"{c.host}:{c.port}")
                            buf = bytearray(256 * 1024)
                            mv, part = memoryview(buf), bytearray(c.length)
                            ok = client.stream_remote_range(
                                c,
                                plan,
                                0,
                                c.length,
                                lambda mv=mv: mv,
                                lambda boff, doff, n, out=part, b=buf: out.__setitem__(
                                    slice(doff, doff + n), b[boff : boff + n]
                                ),
                            )
                            self.assertTrue(ok)
                            assembled.extend(part)
                    self.assertEqual(bytes(assembled), expected)
            if round_idx == 0:
                self.assertGreaterEqual(len(owners), 3)
        st = sum_pool_stats(nodes, ("remote_hits", "cold_fills"))
        self.assertGreater(st["cold_fills"], 0)
        self.assertGreater(st["remote_hits"], 0)

        victim_port = nodes[2].bound_port
        nodes[2].stop()
        wait_ring_size(nodes[0], 3, 2.0)
        self.assertEqual(len(nodes[0]._active_ring(True)), 3)
        with client.lookup_shard(big_p) as plan_ok:
            for c in plan_ok.chunks:
                if not c.is_local:
                    self.assertNotEqual(c.port, victim_port)

        restarted = CkptCacheDaemon(
            sockets[2],
            "127.0.0.1",
            victim_port,
            advertise_host="127.0.0.1",
            peers_file=peers_file,
            auth_token=nodes[0]._auth_token,
            allowed_roots=(self.tmpdir,),
            max_cache_bytes=2048 * 1024,
            chunk_threshold_bytes=1 << 20,
            sub_chunk_bytes=512 * 1024,
            heartbeat_interval_s=0.15,
            peer_dead_timeout_s=0.6,
        )
        restarted.start()
        self.daemons[2] = restarted
        wait_ring_size(nodes[0], 4, 2.0)
        self.assertEqual(len(nodes[0]._active_ring(True)), 4)

        self.assertIsNone(
            CkptCacheClient(unique_socket("missing"), 1.0).lookup_shard(big_p)
        )
        tiny = CkptCacheDaemon(
            unique_socket("tiny"), "127.0.0.1", 0, max_cache_bytes=64 * 1024
        )
        tiny.start()
        self.daemons.append(tiny)
        self.assertIsNone(
            CkptCacheClient(tiny._socket_name, 1.0).lookup_shard(blobs[0][0])
        )

    def test_redis_zset_peer_auto_discovery_and_pool_isolation(self):
        zsets, zlock = {}, threading.Lock()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(32)
        srv.settimeout(0.2)
        rport = srv.getsockname()[1]
        stop_ev = threading.Event()

        def handle_conn(conn: socket.socket) -> None:
            authed = False
            with conn:
                rf = conn.makefile("rb")
                while not stop_ev.is_set():
                    hdr = rf.readline()
                    if not hdr or not hdr.startswith(b"*"):
                        break
                    argc = int(hdr[1:].strip())
                    args = []
                    for _ in range(argc):
                        sz = int(rf.readline()[1:].strip())
                        args.append(rf.read(sz).decode("utf-8"))
                        rf.read(2)
                    cmd = args[0].upper()
                    if cmd == "AUTH":
                        if args[1:] == ["svc", "p#w"]:
                            authed = True
                            conn.sendall(b"+OK\r\n")
                        else:
                            conn.sendall(b"-ERR invalid password\r\n")
                    elif not authed:
                        conn.sendall(b"-NOAUTH Authentication required.\r\n")
                    elif cmd == "SELECT":
                        conn.sendall(b"+OK\r\n")
                    elif cmd == "ZADD":
                        with zlock:
                            zsets.setdefault(args[1], {})[args[3]] = float(args[2])
                        conn.sendall(b":1\r\n")
                    elif cmd == "ZREMRANGEBYSCORE":
                        lo = float(args[3].lstrip("("))
                        with zlock:
                            cur = zsets[args[1]] if args[1] in zsets else {}
                            dead = [m for m, sc in cur.items() if sc < lo]
                            for m in dead:
                                cur.pop(m, None)
                        conn.sendall(f":{len(dead)}\r\n".encode())
                    elif cmd == "EXPIRE":
                        conn.sendall(b":1\r\n")
                    elif cmd == "ZRANGEBYSCORE":
                        lo = float(args[2].lstrip("("))
                        with zlock:
                            cur = zsets[args[1]] if args[1] in zsets else {}
                            members = sorted(m for m, sc in cur.items() if sc >= lo)
                        out = [f"*{len(members)}\r\n".encode()]
                        for m in members:
                            mb = m.encode()
                            out.append(f"${len(mb)}\r\n".encode() + mb + b"\r\n")
                        conn.sendall(b"".join(out))
                    elif cmd == "ZREM":
                        with zlock:
                            cur = zsets[args[1]] if args[1] in zsets else {}
                            cnt = sum(
                                1 for m in args[2:] if cur.pop(m, None) is not None
                            )
                        conn.sendall(f":{cnt}\r\n".encode())
                    else:
                        conn.sendall(b"-ERR unsupported\r\n")

        def accept_loop() -> None:
            while not stop_ev.is_set():
                try:
                    c, _ = srv.accept()
                    threading.Thread(target=handle_conn, args=(c,), daemon=True).start()
                except socket.timeout:
                    continue
                except OSError:
                    break

        threading.Thread(target=accept_loop, daemon=True).start()
        os.environ["UT_CKPT_REDIS_URI"] = f"redis://svc:p%23w@127.0.0.1:{rport}/1"
        os.environ["UT_CKPT_POOL_A"] = "POOL_A"
        os.environ["UT_CKPT_POOL_B"] = "POOL_B"
        try:
            pool_a = []
            for i in range(4):
                d = CkptCacheDaemon(
                    unique_socket(f"ra{i}"),
                    "127.0.0.1",
                    0,
                    advertise_host="127.0.0.1",
                    auth_token="ut_redis_tok",
                    allowed_roots=(self.tmpdir,),
                    redis_uri_env="UT_CKPT_REDIS_URI",
                    redis_pool_env="UT_CKPT_POOL_A",
                    heartbeat_interval_s=0.15,
                    peer_dead_timeout_s=2.0,
                    max_cache_bytes=1 << 20,
                )
                d.start()
                self.daemons.append(d)
                pool_a.append(d)
            other = CkptCacheDaemon(
                unique_socket("rb0"),
                "127.0.0.1",
                0,
                advertise_host="127.0.0.1",
                auth_token="ut_redis_tok",
                allowed_roots=(self.tmpdir,),
                redis_uri_env="UT_CKPT_REDIS_URI",
                redis_pool_env="UT_CKPT_POOL_B",
                heartbeat_interval_s=0.15,
                peer_dead_timeout_s=2.0,
                max_cache_bytes=1 << 20,
            )
            other.start()
            self.daemons.append(other)
            wait_ring_size(pool_a[0], 4, timeout_s=3.0)
            self.assertEqual(len(pool_a[0]._active_ring(True)), 4)
            self.assertEqual(len(other._active_ring(True)), 1)
            self.assertEqual(
                CkptCacheClient(
                    pool_a[0]._socket_name, timeout_s=2.0, allow_rdma=False
                )._uds_call({"op": "STATUS"})[0]["redis_pool"],
                "ckpt_cache:pool:POOL_A",
            )
            pool_a[3].stop()
            with zlock:
                self.assertEqual(len(zsets["ckpt_cache:pool:POOL_A"]), 3)
        finally:
            stop_ev.set()
            srv.close()
            for k in ("UT_CKPT_REDIS_URI", "UT_CKPT_POOL_A", "UT_CKPT_POOL_B"):
                os.environ.pop(k, None)

    def test_security_auth_allowlist_path_and_digest_gates(self):
        # 1. Local-only mode (no auth_token) never binds a TCP listener.
        local_only = CkptCacheDaemon(
            unique_socket("local_notcp"), max_cache_bytes=1 << 20
        )
        local_only.start()
        self.daemons.append(local_only)
        self.assertEqual(local_only.bound_port, 0)
        self.assertIsNone(local_only._tcp_sock)
        self.assertEqual(local_only._listen_host, "127.0.0.1")

        root_dir = os.path.join(self.tmpdir, "allowed_root")
        outside_dir = os.path.join(self.tmpdir, "outside_root")
        os.makedirs(root_dir, exist_ok=True)
        os.makedirs(outside_dir, exist_ok=True)
        good_data = os.urandom(64 * 1024)
        good_path = write_bytes(os.path.join(root_dir, "good.safetensors"), good_data)
        txt_path = write_bytes(os.path.join(root_dir, "secret.txt"), b"secret")
        out_path = write_bytes(os.path.join(outside_dir, "evil.safetensors"), b"evil")
        sym_escape = os.path.join(root_dir, "escape.safetensors")
        os.symlink(out_path, sym_escape)

        tok = "cluster-shared-secret"
        srv = CkptCacheDaemon(
            unique_socket("sec_srv"),
            "127.0.0.1",
            0,
            advertise_host="127.0.0.1",
            auth_token=tok,
            allowed_roots=(root_dir,),
            peers=("127.0.0.1:61239",),
            peer_dead_timeout_s=0.3,
            max_cache_bytes=4 << 20,
        )
        srv.start()
        self.daemons.append(srv)

        def tcp_call(req: dict, call_tok: str = "") -> dict:
            with socket.create_connection(
                ("127.0.0.1", srv.bound_port), timeout=2.0
            ) as s:
                cs.write_tcp_frame(s, req, token=call_tok)
                hdr, _ = cs.read_tcp_frame(s)
                return hdr

        # 2. Unauthenticated, wrong token, wrong protocol, and stale timestamp rejected.
        self.assertEqual(
            tcp_call({"op": "GET_RANGE", "path": good_path})["error"], "unauthorized"
        )
        self.assertEqual(
            tcp_call({"op": "HEARTBEAT", "peer": {}}, call_tok="wrong-tok")["error"],
            "unauthorized",
        )
        bad_proto = cs._sign_frame({"op": "HEARTBEAT", "peer": {}}, tok)
        bad_proto["protocol"] = 999
        self.assertEqual(tcp_call(bad_proto)["error"], "unauthorized")
        stale = {
            "op": "HEARTBEAT",
            "peer": {},
            "protocol": cs.PROTOCOL_VERSION,
            "auth_ts": time.time() - 3600.0,
            "auth_nonce": "stale",
        }
        stale["auth"] = cs._frame_mac(stale, tok)
        self.assertEqual(tcp_call(stale)["error"], "unauthorized")

        # 3. Authenticated HEARTBEAT from unlisted peer or spoofed source IP/port rejected.
        spoof_peer = {
            "peer_id": "127.0.0.1:61999",
            "host": "127.0.0.1",
            "port": 61999,
            "max_bytes": 100,
            "used_bytes": 0,
            "free_bytes": 100,
        }
        self.assertEqual(
            tcp_call({"op": "HEARTBEAT", "peer": spoof_peer}, call_tok=tok)["error"],
            "peer_not_allowed",
        )
        ip_mismatch = {
            "peer_id": "10.9.9.9:61239",
            "host": "10.9.9.9",
            "port": 61239,
            "max_bytes": 100,
            "used_bytes": 0,
            "free_bytes": 100,
        }
        self.assertEqual(
            tcp_call({"op": "HEARTBEAT", "peer": ip_mismatch}, call_tok=tok)["error"],
            "peer_not_allowed",
        )
        id_mismatch = {
            "peer_id": "127.0.0.1:69999",
            "host": "127.0.0.1",
            "port": 61239,
            "max_bytes": 100,
            "used_bytes": 0,
            "free_bytes": 100,
        }
        self.assertEqual(
            tcp_call({"op": "HEARTBEAT", "peer": id_mismatch}, call_tok=tok)["error"],
            "peer_not_allowed",
        )
        ok_peer = {
            "peer_id": "127.0.0.1:61239",
            "host": "127.0.0.1",
            "port": 61239,
            "max_bytes": 100,
            "used_bytes": 0,
            "free_bytes": 100,
        }
        self.assertEqual(
            tcp_call({"op": "HEARTBEAT", "peer": ok_peer}, call_tok=tok)["status"],
            "OK",
        )
        self.assertEqual(len(srv._live_peers), 1)
        time.sleep(0.4)
        self.assertEqual(len(srv._active_ring(True)), 1)

        # Verify _live_peers enforces _MAX_LIVE_PEERS bound.
        srv2 = CkptCacheDaemon(
            unique_socket("sec_cap"),
            "127.0.0.1",
            0,
            advertise_host="127.0.0.1",
            auth_token=tok,
            allowed_roots=(root_dir,),
            peer_dead_timeout_s=60.0,
            max_cache_bytes=1 << 20,
        )
        srv2.start()
        self.daemons.append(srv2)
        for idx in range(cs._MAX_LIVE_PEERS + 15):
            srv2._record_peer(
                {
                    "peer_id": f"127.0.0.1:{20000 + idx}",
                    "host": "127.0.0.1",
                    "port": 20000 + idx,
                    "max_bytes": 100,
                    "used_bytes": 0,
                    "free_bytes": 100,
                }
            )
        self.assertEqual(len(srv2._live_peers), cs._MAX_LIVE_PEERS)

        # 4. Traversal, symlink escape, and non-safetensors files rejected on GET_RANGE & UDS.
        for bad_path in (
            os.path.join(root_dir, "..", "outside_root", "evil.safetensors"),
            sym_escape,
            out_path,
            txt_path,
        ):
            r = tcp_call(
                {
                    "op": "GET_RANGE",
                    "path": bad_path,
                    "chunk_index": 0,
                    "rel_offset": 0,
                    "length": 4,
                },
                call_tok=tok,
            )
            self.assertEqual(r["status"], "BYPASS", bad_path)
            self.assertIsNone(
                CkptCacheClient(srv._socket_name, 2.0).lookup_shard(bad_path)
            )

        # 5. Valid in-root safetensors chunk succeeds with verified block digests.
        ident = cs.stat_file_identity(good_path)
        fkey = cs.make_file_key(*ident)
        c = CkptCacheClient(unique_socket("sec_cli"), 2.0, False, auth_token=tok)
        ref = cs.ChunkRef(
            f"{fkey}:0",
            0,
            len(good_data),
            host="127.0.0.1",
            port=srv.bound_port,
            index=0,
        )
        plan = cs.ShardPlan(fkey, good_path, ident[1], ident[2], [ref])
        buf, got = bytearray(8192), bytearray(len(good_data))
        ok = c.stream_remote_range(
            ref,
            plan,
            0,
            len(good_data),
            lambda mv=memoryview(buf): mv,
            lambda boff, doff, n, out=got, b=buf: out.__setitem__(
                slice(doff, doff + n), b[boff : boff + n]
            ),
        )
        self.assertTrue(ok)
        self.assertEqual(bytes(got), good_data)

    def test_unavailable_daemon_logs_once_skips_with_cooldown_and_recovers(self):
        sock = unique_socket("unavail_cd")
        p = write_bytes(os.path.join(self.tmpdir, "w.safetensors"), b"hello-ckpt")
        cli = cs.CkptCacheClient(sock, timeout_s=1.0, unavailable_cooldown_s=0.35)
        calls = 0
        orig_call = cli._uds_call

        def counted_call(req, timeout_s=None):
            nonlocal calls
            calls += 1
            return orig_call(req, timeout_s=timeout_s)

        cli._uds_call = counted_call
        with self.assertLogs(level="WARNING") as cm:
            self.assertFalse(cli.probe())
            self.assertFalse(cli.probe())
            self.assertIsNone(cli.lookup_shard(p))
        self.assertEqual(len(cm.output), 1)
        self.assertIn("falling back to direct file loading", cm.output[0])
        self.assertEqual(calls, 1)

        # After cooldown elapses and daemon comes up, client probes and accelerates again.
        time.sleep(0.4)
        d = CkptCacheDaemon(sock, max_cache_bytes=1 << 20)
        d.start()
        self.daemons.append(d)
        self.assertTrue(cli.probe())
        with cli.lookup_shard(p) as plan:
            self.assertIsNotNone(plan)
            self.assertEqual(len(plan.chunks), 1)
            self.assertTrue(plan.chunks[0].is_local)

        # Protocol mismatch triggers warning once + cooldown skip without crashing.
        mismatch_cli = cs.CkptCacheClient(
            unique_socket("proto_mm"), timeout_s=1.0, unavailable_cooldown_s=5.0
        )
        mismatch_cli._uds_call = lambda _req, timeout_s=None: (
            {"status": "OK", "protocol": 999},
            [],
        )
        with self.assertLogs(level="WARNING") as mm_logs:
            self.assertFalse(mismatch_cli.probe())
            self.assertIsNone(mismatch_cli.lookup_shard(p))
        self.assertEqual(len(mm_logs.output), 1)
        self.assertIn("protocol mismatch", mm_logs.output[0])


if __name__ == "__main__":
    unittest.main()
