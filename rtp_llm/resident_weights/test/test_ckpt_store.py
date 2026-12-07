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
                    os.path.join(self.tmpdir, f"s{i}.bin"),
                    (bytes([70 + i]) * 1024) * 600,
                ),
                (bytes([70 + i]) * 1024) * 600,
            )
            for i in range(4)
        ]
        big_data = b"".join(bytes([97 + (k % 26)]) * 4096 for k in range(384))
        big_p = write_bytes(os.path.join(self.tmpdir, "big.bin"), big_data)
        blobs.append((big_p, big_data))

        client = CkptCacheClient(sockets[0], mode="distributed", timeout_s=5.0)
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
                                lambda off, n, out=part, b=buf: out.__setitem__(
                                    slice(off, off + n), b[:n]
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
            CkptCacheClient(unique_socket("missing"), "local", 1.0).lookup_shard(big_p)
        )
        tiny = CkptCacheDaemon(
            unique_socket("tiny"), "127.0.0.1", 0, max_cache_bytes=64 * 1024
        )
        tiny.start()
        self.daemons.append(tiny)
        self.assertIsNone(
            CkptCacheClient(tiny._socket_name, "local", 1.0).lookup_shard(blobs[0][0])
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
                            cur = zsets.get(args[1], {})
                            dead = [m for m, sc in cur.items() if sc < lo]
                            for m in dead:
                                cur.pop(m, None)
                        conn.sendall(f":{len(dead)}\r\n".encode())
                    elif cmd == "EXPIRE":
                        conn.sendall(b":1\r\n")
                    elif cmd == "ZRANGEBYSCORE":
                        lo = float(args[2].lstrip("("))
                        with zlock:
                            members = sorted(
                                m
                                for m, sc in zsets.get(args[1], {}).items()
                                if sc >= lo
                            )
                        out = [f"*{len(members)}\r\n".encode()]
                        for m in members:
                            mb = m.encode()
                            out.append(f"${len(mb)}\r\n".encode() + mb + b"\r\n")
                        conn.sendall(b"".join(out))
                    elif cmd == "ZREM":
                        with zlock:
                            cur = zsets.get(args[1], {})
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


if __name__ == "__main__":
    unittest.main()
