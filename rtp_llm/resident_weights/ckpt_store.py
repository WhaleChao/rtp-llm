"""Pure-stdlib Host-RAM memfd pool, HRW sharding daemon, and fail-open client.

Run standalone via:
    /opt/conda310/bin/python -m rtp_llm.resident_weights.ckpt_store serve --socket ...
"""

import argparse
import ctypes
import fcntl
import hashlib
import json
import logging
import math
import os
import signal
import socket
import struct
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from rtp_llm.resident_weights import store

PROTOCOL_VERSION = 1
FRAME_MAGIC = b"RCPC"
_HDR = struct.Struct("!4sI")

DEFAULT_SOCKET = "rtp_llm_ckpt_cache"
DEFAULT_PORT = 61234
DEFAULT_CHUNK_THRESHOLD_BYTES = 8 << 30
DEFAULT_SUB_CHUNK_BYTES = 256 << 20
CONNECT_TIMEOUT_S = 0.1
DEFAULT_RPC_TIMEOUT_S = 15.0
HEARTBEAT_INTERVAL_S = 5.0
PEER_DEAD_TIMEOUT_S = 15.0
SOFT_PIN_S = 60.0
MAX_HEADER_BYTES = 16 << 20

_SEALS = 0x000F
_FADVISE_OK = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_MEMFD_CREATE = ctypes.CDLL(None, use_errno=True).memfd_create
_MEMFD_CREATE.argtypes = [ctypes.c_char_p, ctypes.c_uint]
_MEMFD_CREATE.restype = ctypes.c_int


class CkptCacheError(RuntimeError):
    """Protocol or framing error inside ckpt_store."""


@dataclass
class PeerInfo:
    peer_id: str
    host: str
    port: int
    max_bytes: int
    used_bytes: int
    free_bytes: int
    epoch: int = 0
    last_seen: float = 0.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any], last_seen: float = 0.0) -> "PeerInfo":
        return cls(
            str(d["peer_id"]),
            str(d["host"]),
            int(d["port"]),
            max(0, int(d["max_bytes"])),
            max(0, int(d["used_bytes"])),
            max(0, int(d["free_bytes"])),
            int(d.get("epoch", 0)),
            last_seen,
        )


@dataclass
class ChunkRef:
    """Unified chunk handle: local when `fd >= 0`, remote TCP peer otherwise."""

    chunk_key: str
    offset: int
    length: int
    fd: int = -1
    host: str = ""
    port: int = 0

    @property
    def is_local(self) -> bool:
        return self.fd >= 0


@dataclass
class ShardPlan:
    """Chunk lookup result from local daemon; owns duplicated local memfd FDs."""

    file_key: str
    path: str
    mtime_ns: int
    size_bytes: int
    chunks: List[ChunkRef]
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            close_fds([c.fd for c in self.chunks if c.is_local])
            for c in self.chunks:
                c.fd = -1

    def __enter__(self) -> "ShardPlan":
        return self

    def __exit__(self, *_a: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def close_fds(fds: Sequence[int]) -> None:
    for fd in fds:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def recv_into_exact(sock: socket.socket, mv: memoryview) -> None:
    pos, total = 0, len(mv)
    while pos < total:
        n = sock.recv_into(mv[pos:])
        if n <= 0:
            raise EOFError(f"unexpected EOF after {pos}/{total} bytes")
        pos += n


def write_tcp_frame(
    sock: socket.socket, header: Dict[str, Any], payload: bytes = b""
) -> None:
    plen = len(payload) if payload else header.get("payload_len", 0)
    hdr = {**header, "payload_len": plen}
    body = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(body) > MAX_HEADER_BYTES:
        raise CkptCacheError(f"header too large: {len(body)}")
    pkt = _HDR.pack(FRAME_MAGIC, len(body)) + body
    sock.sendall(pkt + payload if payload else pkt)


def read_tcp_header(sock: socket.socket) -> Tuple[Dict[str, Any], int]:
    magic, hlen = _HDR.unpack(store._recv_exact(sock, _HDR.size))
    if magic != FRAME_MAGIC or not (0 < hlen <= MAX_HEADER_BYTES):
        raise CkptCacheError(f"invalid frame: {magic!r}, {hlen}")
    header = json.loads(store._recv_exact(sock, hlen).decode("utf-8"))
    plen = int(header.get("payload_len", 0)) if isinstance(header, dict) else -1
    if plen < 0:
        raise CkptCacheError(f"invalid payload_len: {plen}")
    return header, plen


def read_tcp_frame(sock: socket.socket) -> Tuple[Dict[str, Any], bytes]:
    header, plen = read_tcp_header(sock)
    return header, (store._recv_exact(sock, plen) if plen else b"")


def stat_file_identity(path: str) -> Optional[Tuple[str, int, int]]:
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
        return real, st.st_mtime_ns, st.st_size
    except OSError:
        return None


def make_file_key(realpath: str, mtime_ns: int, size_bytes: int) -> str:
    raw = f"{realpath}:{mtime_ns}:{size_bytes}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def plan_chunks(
    size_bytes: int, threshold: int, sub_chunk: int
) -> List[Tuple[int, int, int]]:
    if size_bytes <= 0:
        return []
    if size_bytes <= threshold or sub_chunk <= 0:
        return [(0, 0, size_bytes)]
    return [
        (i, o, min(sub_chunk, size_bytes - o))
        for i, o in enumerate(range(0, size_bytes, sub_chunk))
    ]


def select_owner(
    key: str, peers: Sequence[PeerInfo], target_free: int
) -> Optional[PeerInfo]:
    if not peers:
        return None
    denom, best = max(1, target_free), None
    for p in peers:
        dig = hashlib.blake2b(f"{p.peer_id}:{key}".encode(), digest_size=8).digest()
        h64 = struct.unpack("!Q", dig)[0]
        w = max(0.05, min(1.0, max(0, p.free_bytes) / denom))
        score = w / -math.log(min((h64 + 1) / 2**64, 0.9999999999999999))
        rank = (score, h64, p.peer_id)
        if best is None or rank > best[0]:
            best = (rank, p)
    return best[1] if best is not None else None


def _fadvise(fd: int, offset: int, length: int) -> None:
    if _FADVISE_OK and length > 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def create_sealed_memfd_from_file(
    src_path: str, mtime_ns: int, size_bytes: int, offset: int, length: int
) -> Optional[int]:
    if offset < 0 or length < 0 or offset + length > size_bytes:
        return None
    try:
        src_fd = os.open(src_path, os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        return None
    wfd = ro_fd = -1
    try:
        st0 = os.fstat(src_fd)
        if (st0.st_mtime_ns, st0.st_size) != (mtime_ns, size_bytes):
            return None
        wfd = _MEMFD_CREATE(b"rtp-ckpt-cache", 3)
        if wfd < 0:
            raise OSError(ctypes.get_errno(), "memfd_create")
        os.ftruncate(wfd, length)
        os.lseek(src_fd, offset, os.SEEK_SET)
        rem, adv = length, offset
        while rem > 0:
            chunk = os.read(src_fd, min(8 << 20, rem))
            if not chunk:
                raise EOFError(f"unexpected EOF in {src_path}")
            mv, pos = memoryview(chunk), 0
            while pos < len(mv):
                pos += os.write(wfd, mv[pos:])
            rem -= len(chunk)
            if offset + length - rem - adv >= (64 << 20):
                _fadvise(src_fd, adv, offset + length - rem - adv)
                adv = offset + length - rem
        _fadvise(src_fd, adv, offset + length - adv)
        st1 = os.fstat(src_fd)
        if (st1.st_mtime_ns, st1.st_size) != (mtime_ns, size_bytes):
            return None
        fcntl.fcntl(wfd, 1033, _SEALS)  # F_ADD_SEALS
        ro_fd = os.open(f"/proc/self/fd/{wfd}", os.O_RDONLY | os.O_CLOEXEC)
        ret, ro_fd = ro_fd, -1
        return ret
    except OSError as exc:
        logging.warning("ckpt_store fill failed for %s: %s", src_path, exc)
        return None
    finally:
        close_fds((ro_fd, wfd, src_fd))


def sample_host_memory(pool_used: int, pod_limit: int = 0) -> Tuple[int, int]:
    """Return `(used_bytes, limit_bytes)` via `store._host_memory()`."""
    pod_lim = max(0, int(pod_limit))
    try:
        total, avail = store._host_memory()
        if total > 0:
            lim = min(total, pod_lim) if pod_lim > 0 else total
            used = max(pool_used, lim - avail)
            if lim < total <= lim * 2:
                used = max(used, int(max(0, total - avail) * lim / total))
            return used, lim
    except Exception:
        pass
    return (pool_used, pod_lim) if pod_lim > 0 else (0, 0)


class MemfdPool:
    """Thread-safe Host-RAM LRU cache backed by sealed Linux memfds."""

    def __init__(
        self,
        max_cache_bytes: int,
        high_watermark: float = 0.80,
        low_watermark: float = 0.68,
        pod_memory_limit_bytes: int = 0,
        sample_memory_fn: Optional[Callable[[int], Tuple[int, int]]] = None,
    ) -> None:
        self._max_bytes = max(0, int(max_cache_bytes))
        self._high_wm = max(0.1, min(0.99, float(high_watermark)))
        self._low_wm = max(0.05, min(self._high_wm, float(low_watermark)))
        fn = sample_memory_fn or (
            lambda u: sample_host_memory(u, pod_memory_limit_bytes)
        )
        self._sample_memory = fn
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, List[Any]]" = OrderedDict()
        self._inflight: Dict[str, List[Any]] = {}
        self._used = 0
        self._stats = {
            k: 0
            for k in (
                "local_hits",
                "remote_hits",
                "cold_fills",
                "bypasses",
                "evictions",
            )
        }

    @property
    def max_cache_bytes(self) -> int:
        return self._max_bytes

    def budget_snapshot(self) -> Tuple[int, int, int]:
        with self._lock:
            cap, used = self._max_bytes, self._used
        free_cap = max(0, cap - used)
        h_used, h_lim = self._sample_memory(used)
        if h_lim <= 0:
            return cap, used, free_cap
        return cap, used, min(free_cap, max(0, int(self._high_wm * h_lim) - h_used))

    def dup_for_read(
        self,
        key: str,
        soft_pin_s: float = SOFT_PIN_S,
        is_remote: bool = True,
        count_hit: bool = True,
        clear_pin: bool = False,
    ) -> Optional[Tuple[int, int]]:
        now = time.monotonic()
        with self._lock:
            ent = self._entries.get(key)
            if ent is None:
                return None
            self._entries.move_to_end(key)
            ent[2] = 0.0 if clear_pin else max(ent[2], now + max(0.0, soft_pin_s))
            if count_hit:
                self._stats["remote_hits" if is_remote else "local_hits"] += 1
            return os.dup(ent[0]), ent[1]

    def fill_from_file(
        self,
        key: str,
        src_path: str,
        mtime_ns: int,
        size_bytes: int,
        offset: int,
        length: int,
        soft_pin_s: float = SOFT_PIN_S,
        loader_fn: Callable[
            [str, int, int, int, int], Optional[int]
        ] = create_sealed_memfd_from_file,
    ) -> bool:
        if length < 0 or length > self._max_bytes:
            with self._lock:
                self._stats["bypasses"] += 1
            return False
        leader = False
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                pin = time.monotonic() + soft_pin_s
                self._entries[key][2] = max(self._entries[key][2], pin)
                return True
            st = self._inflight.get(key)
            if st is None:
                st = self._inflight.setdefault(key, [threading.Event(), False])
                leader = True
        if not leader:
            st[0].wait()
            return bool(st[1])
        ok, ro_fd = False, None
        try:
            if self._ensure_headroom(length):
                ro_fd = loader_fn(src_path, mtime_ns, size_bytes, offset, length)
            if ro_fd is not None:
                now = time.monotonic()
                with self._lock:
                    excess = self._used + length - self._max_bytes
                    if self._evict_until_locked(excess, now):
                        old = self._entries.pop(key, None)
                        if old is not None:
                            self._used -= old[1]
                            close_fds((old[0],))
                        self._entries[key] = [ro_fd, length, now + max(0.0, soft_pin_s)]
                        self._used += length
                        self._stats["cold_fills"] += 1
                        ro_fd, ok = None, True
            if not ok:
                with self._lock:
                    self._stats["bypasses"] += 1
            return ok
        finally:
            if ro_fd is not None:
                close_fds((ro_fd,))
            with self._lock:
                self._inflight.pop(key, None)
                st[1] = ok
                st[0].set()

    def _evict_until_locked(self, target_free: int, now: float) -> bool:
        freed = 0
        while freed < target_free:
            victim = next((k for k, e in self._entries.items() if now >= e[2]), None)
            if victim is None:
                return False
            ent = self._entries.pop(victim)
            self._used -= ent[1]
            self._stats["evictions"] += 1
            close_fds((ent[0],))
            freed += ent[1]
        return True

    def _ensure_headroom(self, needed: int) -> bool:
        now = time.monotonic()
        with self._lock:
            excess = self._used + needed - self._max_bytes
            if needed > self._max_bytes or not self._evict_until_locked(excess, now):
                return False
            used = self._used
        for _ in range(2):
            h_used, h_lim = self._sample_memory(used)
            if h_lim <= 0 or h_used + needed <= int(self._high_wm * h_lim):
                return True
            target = max(0, h_used + needed - int(self._low_wm * h_lim))
            with self._lock:
                self._evict_until_locked(target, now)
                used = self._used
        return False

    def evict_to_watermark(self) -> int:
        with self._lock:
            before = self._used
        if before == 0:
            return 0
        self._ensure_headroom(0)
        with self._lock:
            return max(0, before - self._used)

    def clear(self) -> int:
        with self._lock:
            n = len(self._entries)
            close_fds([e[0] for e in self._entries.values()])
            self._entries.clear()
            self._used = 0
            return n

    def close(self) -> None:
        self.clear()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                **self._stats,
                "mem_used_bytes": self._used,
                "max_cache_bytes": self._max_bytes,
                "entry_count": len(self._entries),
            }


def _tcp_rpc(
    host: str,
    port: int,
    req: Dict[str, Any],
    conn_to: float,
    io_to: float,
    keep_open: bool = False,
) -> Any:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(conn_to)
        s.connect((host, port))
        s.settimeout(io_to)
        write_tcp_frame(s, req)
        if keep_open:
            hdr, plen = read_tcp_header(s)
            return s, hdr, plen
        reply, _ = read_tcp_frame(s)
        s.close()
        return reply
    except BaseException:
        s.close()
        raise


def _parse_chunk_desc(
    d: Dict[str, Any], fds: Sequence[int], used: Set[int]
) -> ChunkRef:
    if "fd_index" in d:
        fi = int(d["fd_index"])
        if not (0 <= fi < len(fds)) or fi in used:
            raise CkptCacheError(f"invalid fd_index {fi}")
        used.add(fi)
        return ChunkRef(
            str(d["chunk_key"]), int(d["offset"]), int(d["length"]), fd=fds[fi]
        )
    if "host" in d and "port" in d:
        return ChunkRef(
            str(d["chunk_key"]),
            int(d["offset"]),
            int(d["length"]),
            host=str(d["host"]),
            port=int(d["port"]),
        )
    raise CkptCacheError(f"invalid chunk descriptor: {d!r}")


class CkptCacheClient:
    """Fail-open client talking to local UDS (`store` framing) and remote TCP peers."""

    def __init__(
        self,
        socket_name: str = DEFAULT_SOCKET,
        mode: str = "local",
        timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
    ) -> None:
        self._socket_name = socket_name
        self._mode = mode
        self._timeout_s = max(0.2, float(timeout_s))

    def _uds_call(self, req: Dict[str, Any]) -> Tuple[Dict[str, Any], List[int]]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(CONNECT_TIMEOUT_S)
            s.connect(store._address(self._socket_name))
            dl = time.monotonic() + self._timeout_s
            store.send_message(s, req, deadline=dl)
            return store.recv_message(s, deadline=dl)

    def lookup_shard(self, path: str) -> Optional[ShardPlan]:
        ident = stat_file_identity(path)
        if ident is None:
            return None
        real, mtime_ns, size_bytes = ident
        fkey = make_file_key(real, mtime_ns, size_bytes)
        try:
            reply, fds = self._uds_call(
                {
                    "op": "LOOKUP_SHARD",
                    "path": real,
                    "file_key": fkey,
                    "mtime_ns": mtime_ns,
                    "size_bytes": size_bytes,
                    "mode": self._mode,
                }
            )
        except (OSError, store.StoreError, EOFError, TimeoutError):
            return None
        if reply.get("status") != "OK":
            close_fds(fds)
            return None
        used: Set[int] = set()
        try:
            chunks = [_parse_chunk_desc(d, fds, used) for d in reply.get("chunks", [])]
        except BaseException:
            close_fds(fds)
            return None
        close_fds([fd for i, fd in enumerate(fds) if i not in used])
        return ShardPlan(fkey, real, mtime_ns, size_bytes, chunks)

    def stream_remote_range(
        self,
        ref: ChunkRef,
        plan: ShardPlan,
        rel_offset: int,
        length: int,
        acquire_buf: Callable[[], memoryview],
        on_chunk: Callable[[int, int], None],
    ) -> bool:
        if length == 0:
            return True
        if (
            ref.is_local
            or length < 0
            or rel_offset < 0
            or rel_offset + length > ref.length
        ):
            return False
        conn_to = min(1.0, self._timeout_s)
        req = {
            "op": "GET_RANGE",
            "chunk_key": ref.chunk_key,
            "path": plan.path,
            "mtime_ns": plan.mtime_ns,
            "size_bytes": plan.size_bytes,
            "chunk_offset": ref.offset,
            "chunk_length": ref.length,
            "rel_offset": rel_offset,
            "length": length,
        }
        try:
            s, reply, plen = _tcp_rpc(
                ref.host, ref.port, req, conn_to, self._timeout_s, keep_open=True
            )
            with s:
                if reply.get("status") != "OK" or plen != length:
                    return False
                written = 0
                while written < length:
                    mv = acquire_buf()
                    n = min(len(mv), length - written)
                    recv_into_exact(s, mv[:n])
                    on_chunk(written, n)
                    written += n
                return True
        except (OSError, CkptCacheError, EOFError):
            return False


def _detect_host(peers: Sequence[Tuple[str, int]]) -> str:
    for host, port in list(peers) + [("10.0.0.1", 80)]:
        if host in ("127.0.0.1", "localhost", "::1"):
            return "127.0.0.1"
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((host, port or 80))
                ip = s.getsockname()[0]
                if ip and ip != "0.0.0.0":
                    return ip
        except OSError:
            pass
    return "127.0.0.1"


def _parse_peers(specs: Sequence[str]) -> List[Tuple[str, int]]:
    out = []
    for raw in specs:
        for item in raw.split(","):
            s = item.strip()
            if s and not s.startswith("#"):
                h, p = (s.split("@", 1)[1] if "@" in s else s).rsplit(":", 1)
                out.append((h.strip(), int(p)))
    return out


# (flag_or_None, kwarg_name, cli_type, daemon_default, cli_scale)
_OPT_SPECS: Tuple[Tuple[Optional[str], str, Any, Any, int], ...] = (
    ("--socket", "socket_name", str, DEFAULT_SOCKET, 1),
    ("--listen-host", "listen_host", str, "0.0.0.0", 1),
    ("--listen-port", "listen_port", int, DEFAULT_PORT, 1),
    ("--advertise-host", "advertise_host", str, "", 1),
    ("--peers-file", "peers_file", str, None, 1),
    ("--max-cache-gb", "max_cache_bytes", float, 64.0, 1 << 30),
    ("--pod-memory-limit-gb", "pod_memory_limit_bytes", float, 0.0, 1 << 30),
    ("--high-watermark", "high_watermark", float, 0.80, 1),
    ("--low-watermark", "low_watermark", float, 0.68, 1),
    ("--chunk-threshold-mb", "chunk_threshold_bytes", int, 8192, 1 << 20),
    ("--sub-chunk-mb", "sub_chunk_bytes", int, 256, 1 << 20),
    ("--heartbeat-interval-s", "heartbeat_interval_s", float, HEARTBEAT_INTERVAL_S, 1),
    ("--peer-dead-timeout-s", "peer_dead_timeout_s", float, PEER_DEAD_TIMEOUT_S, 1),
    ("--stats-interval-s", "stats_interval_s", float, 60.0, 1),
    ("--peer-id", "peer_id", str, "", 1),
    (None, "peers", None, (), 1),
    (None, "max_workers", None, 32, 1),
    (None, "sample_memory_fn", None, None, 1),
)
_DAEMON_DEFAULTS = {
    k: (int(v * s) if s > 1 and v is not None else v) for _, k, _, v, s in _OPT_SPECS
}


class CkptCacheDaemon:
    """Native Host-RAM checkpoint shard cache daemon (pure stdlib, zero VRAM)."""

    def __init__(
        self,
        socket_name: str = DEFAULT_SOCKET,
        listen_host: str = "0.0.0.0",
        listen_port: int = DEFAULT_PORT,
        **opts: Any,
    ) -> None:
        unknown = set(opts) - _DAEMON_DEFAULTS.keys()
        if unknown:
            raise TypeError(f"unexpected option(s): {sorted(unknown)}")
        cfg = {
            **_DAEMON_DEFAULTS,
            "socket_name": socket_name,
            "listen_host": listen_host,
            "listen_port": listen_port,
            **opts,
        }
        self._socket_name = cfg["socket_name"]
        self._listen_host = cfg["listen_host"]
        self._listen_port = cfg["listen_port"]
        self._advertise_host = cfg["advertise_host"]
        self._static_peers = _parse_peers(cfg["peers"])
        self._peers_file, self._peers_sig, self._file_peers = (
            cfg["peers_file"],
            None,
            [],
        )
        self._chunk_thresh = max(64 << 10, int(cfg["chunk_threshold_bytes"]))
        self._sub_chunk = max(64 << 10, int(cfg["sub_chunk_bytes"]))
        self._hb_interval = max(0.05, float(cfg["heartbeat_interval_s"]))
        self._dead_timeout = max(0.2, float(cfg["peer_dead_timeout_s"]))
        self._stats_interval = max(1.0, float(cfg["stats_interval_s"]))
        self._requested_id, self._epoch = cfg["peer_id"], int(time.time() * 1000)

        self.pool = MemfdPool(
            cfg["max_cache_bytes"],
            cfg["high_watermark"],
            cfg["low_watermark"],
            cfg["pod_memory_limit_bytes"],
            cfg["sample_memory_fn"],
        )
        self._peers_lock = threading.Lock()
        self._live_peers: Dict[str, PeerInfo] = {}
        self._stop_event = threading.Event()
        self._uds_sock = self._tcp_sock = None
        self._executor = ThreadPoolExecutor(
            max_workers=cfg["max_workers"], thread_name_prefix="ckpt_cache"
        )
        self._threads: List[threading.Thread] = []
        self.bound_port, self.peer_id = 0, ""

    def _configured_peers(self) -> List[Tuple[str, int]]:
        if self._peers_file:
            try:
                st = os.stat(self._peers_file)
                sig = (st.st_mtime_ns, st.st_size)
                if sig != self._peers_sig:
                    with open(self._peers_file, encoding="utf-8") as f:
                        self._file_peers = _parse_peers(f.read().splitlines())
                    self._peers_sig = sig
            except OSError:
                pass
        return self._static_peers + self._file_peers

    def _self_peer(self) -> PeerInfo:
        cap, used, free = self.pool.budget_snapshot()
        return PeerInfo(
            self.peer_id,
            self._advertise_host,
            self.bound_port,
            cap,
            used,
            free,
            self._epoch,
            time.monotonic(),
        )

    def _active_ring(self, distributed: bool) -> List[PeerInfo]:
        me = self._self_peer()
        if not distributed:
            return [me]
        now = time.monotonic()
        with self._peers_lock:
            return [me] + [
                p
                for pid, p in self._live_peers.items()
                if pid != self.peer_id and (now - p.last_seen) <= self._dead_timeout
            ]

    def start(self) -> None:
        tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tcp.bind((self._listen_host, self._listen_port))
        tcp.listen(128)
        tcp.settimeout(0.5)
        self._tcp_sock, self.bound_port = tcp, tcp.getsockname()[1]
        if not self._advertise_host:
            self._advertise_host = _detect_host(self._configured_peers())
        self.peer_id = self._requested_id or f"{self._advertise_host}:{self.bound_port}"

        uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        uds.bind(store._address(self._socket_name))
        uds.listen(128)
        uds.settimeout(0.5)
        self._uds_sock = uds

        for name, fn in (
            ("ckpt_uds", lambda: self._accept_loop(uds, self._handle_uds)),
            ("ckpt_tcp", lambda: self._accept_loop(tcp, self._handle_tcp)),
            ("ckpt_bg", self._background_loop),
        ):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        self._probe_peers_once()

    def stop(self) -> None:
        self._stop_event.set()
        for sock in (self._uds_sock, self._tcp_sock):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        for t in self._threads:
            t.join(timeout=2.0)
        self._executor.shutdown(wait=True)
        self.pool.close()

    def wait_forever(self) -> None:
        while not self._stop_event.is_set():
            self._stop_event.wait(1.0)

    def _accept_loop(
        self, sock: socket.socket, handler: Callable[[socket.socket], None]
    ) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _ = sock.accept()
                self._executor.submit(handler, conn)
            except socket.timeout:
                continue
            except OSError:
                break

    def _handle_uds(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(DEFAULT_RPC_TIMEOUT_S)
            if store._peer_uid(conn) != os.getuid():
                raise PermissionError("UDS peer uid mismatch")
            req, fds = store.recv_message(
                conn, deadline=time.monotonic() + DEFAULT_RPC_TIMEOUT_S
            )
            close_fds(fds)
            op = req.get("op")
            if op == "LOOKUP_SHARD":
                self._lookup_shard(conn, req)
            elif op == "STATUS":
                store.send_message(conn, self._status_payload())
            elif op == "CLEAR":
                store.send_message(conn, {"status": "OK", "cleared": self.pool.clear()})
            elif op == "STOP":
                store.send_message(conn, {"status": "OK"})
                threading.Thread(target=self.stop, daemon=True).start()
            else:
                store.send_message(
                    conn, {"status": "ERR", "error": f"unknown op: {op}"}
                )
        except Exception as exc:
            logging.debug("UDS error: %s", exc)
        finally:
            conn.close()

    def _status_payload(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._peers_lock:
            peers = [
                {**asdict(p), "age_s": round(now - p.last_seen, 2)}
                for p in self._live_peers.values()
                if p.peer_id != self.peer_id
            ]
        st = self.pool.stats()
        hu, hl = self.pool._sample_memory(st["mem_used_bytes"])
        return {
            "status": "OK",
            "protocol": PROTOCOL_VERSION,
            "peer_id": self.peer_id,
            "host": self._advertise_host,
            "port": self.bound_port,
            "stats": st,
            "host_mem_used": hu,
            "host_mem_limit": hl,
            "alive_peers": [p for p in peers if p["age_s"] <= self._dead_timeout],
            "peers": peers,
        }

    def _lookup_shard(self, conn: socket.socket, req: Dict[str, Any]) -> None:
        path, fkey = str(req["path"]), str(req["file_key"])
        mtime_ns, size_bytes = int(req["mtime_ns"]), int(req["size_bytes"])
        chunks = plan_chunks(size_bytes, self._chunk_thresh, self._sub_chunk)
        if not chunks:
            store.send_message(conn, {"status": "BYPASS"})
            return
        ring = self._active_ring(str(req.get("mode", "local")) == "distributed")
        target_free = self.pool.max_cache_bytes or 1
        descs, fds = [], []
        try:
            for idx, off, length in chunks:
                ckey = f"{fkey}:{idx}"
                owner = select_owner(ckey, ring, target_free)
                if owner is None or owner.peer_id == self.peer_id:
                    got = self.pool.dup_for_read(ckey, 0.0, False)
                    if got is None and self.pool.fill_from_file(
                        ckey, path, mtime_ns, size_bytes, off, length, 0.0
                    ):
                        got = self.pool.dup_for_read(ckey, 0.0, False, count_hit=False)
                    if got is None:
                        store.send_message(conn, {"status": "BYPASS"})
                        return
                    descs.append(
                        {
                            "chunk_key": ckey,
                            "offset": off,
                            "length": length,
                            "fd_index": len(fds),
                        }
                    )
                    fds.append(got[0])
                else:
                    descs.append(
                        {
                            "chunk_key": ckey,
                            "offset": off,
                            "length": length,
                            "host": owner.host,
                            "port": owner.port,
                        }
                    )
            store.send_message(conn, {"status": "OK", "chunks": descs}, fds=fds)
        finally:
            close_fds(fds)

    def _record_peer(self, raw_peer: Any) -> None:
        if isinstance(raw_peer, dict) and raw_peer.get("peer_id"):
            peer = PeerInfo.from_dict(raw_peer, last_seen=time.monotonic())
            if peer.peer_id != self.peer_id:
                with self._peers_lock:
                    self._live_peers[peer.peer_id] = peer

    def _handle_tcp(self, conn: socket.socket) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(DEFAULT_RPC_TIMEOUT_S)
            req, _ = read_tcp_header(conn)
            op = req.get("op")
            if op == "HEARTBEAT":
                self._record_peer(req.get("peer"))
                write_tcp_frame(
                    conn, {"status": "OK", "peer": asdict(self._self_peer())}
                )
            elif op == "GET_RANGE":
                self._send_range(conn, req)
            else:
                write_tcp_frame(conn, {"status": "ERR", "error": f"unknown op: {op}"})
        except Exception as exc:
            logging.debug("TCP error: %s", exc)
        finally:
            conn.close()

    def _send_range(self, conn: socket.socket, req: Dict[str, Any]) -> None:
        ckey = str(req["chunk_key"])
        got = self.pool.dup_for_read(ckey, 0.0, True, True, clear_pin=True)
        if got is None:
            path = str(req.get("path", ""))
            filled = bool(path) and self.pool.fill_from_file(
                ckey,
                path,
                int(req["mtime_ns"]),
                int(req["size_bytes"]),
                int(req["chunk_offset"]),
                int(req["chunk_length"]),
                soft_pin_s=0.0,
            )
            if filled:
                got = self.pool.dup_for_read(ckey, 0.0, True, count_hit=False)
            if got is None:
                write_tcp_frame(conn, {"status": "BYPASS", "payload_len": 0})
                return
        dup_fd, size_bytes = got
        rel_off, length = int(req.get("rel_offset", 0)), int(req.get("length", 0))
        try:
            if rel_off < 0 or length < 0 or rel_off + length > size_bytes:
                write_tcp_frame(conn, {"status": "ERR", "error": "range_out_of_bounds"})
                return
            write_tcp_frame(conn, {"status": "OK", "payload_len": length})
            sock_fd, cur_off, rem = conn.fileno(), rel_off, length
            while rem > 0:
                sent = os.sendfile(sock_fd, dup_fd, cur_off, rem)
                if sent <= 0:
                    raise EOFError("os.sendfile returned 0")
                cur_off += sent
                rem -= sent
        finally:
            close_fds((dup_fd,))

    def _probe_peers_once(self) -> None:
        peers = self._configured_peers()
        if not peers:
            return
        self_dict, local = asdict(self._self_peer()), {"127.0.0.1", "localhost"}
        timeout = min(0.5, max(CONNECT_TIMEOUT_S, self._hb_interval / 2.0))
        for host, port in peers:
            if port == self.bound_port and (
                host == self._advertise_host
                or (host in local and self._advertise_host in local)
            ):
                continue
            try:
                resp = _tcp_rpc(
                    host, port, {"op": "HEARTBEAT", "peer": self_dict}, timeout, timeout
                )
                if resp.get("status") == "OK":
                    self._record_peer(resp.get("peer"))
            except (OSError, CkptCacheError, EOFError):
                pass

    def _background_loop(self) -> None:
        last_hb, last_wm, last_stats = 0.0, 0.0, time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            if now - last_hb >= self._hb_interval:
                self._probe_peers_once()
                last_hb = time.monotonic()
            if now - last_wm >= 2.0:
                self.pool.evict_to_watermark()
                last_wm = time.monotonic()
            if now - last_stats >= self._stats_interval:
                st = self.pool.stats()
                logging.info(
                    "ckpt_cache stats: entries=%d mem_gb=%.2f local=%d "
                    "remote=%d fill=%d bypass=%d evict=%d peers=%d",
                    st["entry_count"],
                    st["mem_used_bytes"] / (1 << 30),
                    st["local_hits"],
                    st["remote_hits"],
                    st["cold_fills"],
                    st["bypasses"],
                    st["evictions"],
                    len(self._active_ring(True)),
                )
                last_stats = time.monotonic()
            self._stop_event.wait(0.2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    p = argparse.ArgumentParser(description="RTP-LLM Host-RAM ckpt_cache daemon")
    sub = p.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve")
    for flag, dest, typ, dflt, _scale in _OPT_SPECS:
        if flag is not None:
            serve.add_argument(flag, dest=dest, type=typ, default=dflt)
    serve.add_argument("--peers", action="append", default=[])
    for name in ("status", "clear", "stop"):
        sub.add_parser(name).add_argument("--socket", default=DEFAULT_SOCKET)

    args = p.parse_args(argv)
    if args.cmd != "serve":
        reply = CkptCacheClient(args.socket, timeout_s=5.0)._uds_call(
            {"op": args.cmd.upper()}
        )[0]
        print(reply)
        return 0 if reply.get("status") == "OK" else 1

    kwargs: Dict[str, Any] = {"peers": args.peers}
    for flag, dest, _typ, _dflt, scale in _OPT_SPECS:
        if flag is not None:
            val = getattr(args, dest)
            kwargs[dest] = (
                int(max(0.0, val) * scale) if scale > 1 and val is not None else val
            )
    daemon = CkptCacheDaemon(**kwargs)
    signal.signal(signal.SIGTERM, lambda *_: daemon.stop())
    signal.signal(signal.SIGINT, lambda *_: daemon.stop())
    daemon.start()
    try:
        daemon.wait_forever()
    finally:
        daemon.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
