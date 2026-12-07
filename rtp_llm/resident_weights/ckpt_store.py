"""Pure-stdlib Host-RAM memfd pool, HRW sharding daemon, and fail-open client."""

import argparse
import base64
import ctypes
import fcntl
import hashlib
import hmac
import json
import logging
import math
import mmap
import os
import secrets
import select
import signal
import socket
import stat
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit
from . import ckpt_rdma, store

PROTOCOL_VERSION, FRAME_MAGIC = 2, b"RCPC"
_HDR = struct.Struct("!4sI")
DEFAULT_SOCKET, DEFAULT_PORT = "rtp_llm_ckpt_cache", 61234
DIGEST_BLOCK_BYTES, MAX_HEADER_BYTES = 1 << 20, 16 << 20
CONNECT_TIMEOUT_S, DEFAULT_RPC_TIMEOUT_S, UNAVAILABLE_COOLDOWN_S = 0.1, 60.0, 60.0
HEARTBEAT_INTERVAL_S, PEER_DEAD_TIMEOUT_S = 5.0, 15.0
_MAX_LIVE_PEERS, _AUTH_MAX_SKEW_S, _STATS_INTERVAL_S = 1024, 60.0, 60.0
_REDIS_PREFIX, _SEALS = "ckpt_cache:pool:", 0x000F
_STAT_KEYS = "local_hits remote_hits rdma_hits rdma_bytes cold_fills bypasses evictions"
_FADVISE_OK = False
try:
    _ = (os.posix_fadvise, os.POSIX_FADV_DONTNEED)
    _FADVISE_OK = True
except AttributeError:
    pass
_MEMFD = ctypes.CDLL(None, use_errno=True).memfd_create
_MEMFD.argtypes, _MEMFD.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int

_opt = lambda m, k, d=None: m[k] if k in m else d
_dkey = lambda fk: hashlib.sha256(fk.encode("utf-8")).digest()
_norm_ip = lambda a: a.strip()[7:] if a.strip().startswith("::ffff:") else a.strip()
_destroy_qps = lambda qps: [ckpt_rdma.qp_destroy(q) for q in qps]


def _qclose(obj: Any) -> None:
    if obj is not None:
        try:
            obj.close()
        except Exception:
            pass


def _lazy_pool(lock, cur, div: int, pfx: str) -> ThreadPoolExecutor:
    with lock:
        if cur[0] is None:
            w = min(16, max(4, (os.cpu_count() or 4) // div))
            cur[0] = ThreadPoolExecutor(w, thread_name_prefix=pfx)
        return cur[0]


class CkptCacheError(RuntimeError):
    """Protocol or framing error inside ckpt_store."""


def make_peer(pid, host, port, max_b, used_b, free_b, epoch=0) -> Dict[str, Any]:
    d: Dict[str, Any] = {"peer_id": str(pid), "host": str(host), "port": int(port)}
    d["max_bytes"], d["used_bytes"] = max(0, int(max_b)), max(0, int(used_b))
    d["free_bytes"], d["epoch"] = max(0, int(free_b)), int(epoch)
    return d


@dataclass
class ChunkRef:
    chunk_key: str
    offset: int
    length: int
    fd: int = -1
    host: str = ""
    port: int = 0
    index: int = 0
    is_local = property(lambda s: s.fd >= 0)


@dataclass
class ShardPlan:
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

    __enter__ = lambda s: s
    __exit__ = lambda s, *_a: s.close()
    __del__ = close


def _destroy_mr(rec: list) -> None:
    [ckpt_rdma.dereg_mr(mp) for mp, _rk in rec[3].values()]
    rec[3].clear()
    ckpt_rdma.munmap(rec[1], rec[2])
    rec[1] = 0
    if rec[0] >= 0:
        close_fds((rec[0],))
        rec[0] = -1


def close_fds(fds: Sequence[int]) -> None:
    store._close([fd for fd in fds if fd >= 0])


def recv_into_exact(sock: socket.socket, mv: memoryview) -> None:
    pos = 0
    while pos < len(mv):
        n = sock.recv_into(mv[pos:])
        if n <= 0:
            raise EOFError(f"unexpected EOF after {pos}/{len(mv)} bytes")
        pos += n


def _frame_mac(hdr: Dict[str, Any], tok: str) -> str:
    body = {k: hdr[k] for k in hdr if k != "auth"}
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hmac.new(tok.encode("utf-8"), raw, hashlib.sha256).hexdigest()


def _sign_frame(hdr: Dict[str, Any], tok: str) -> Dict[str, Any]:
    if not tok:
        return hdr
    s = {**hdr, "protocol": PROTOCOL_VERSION, "auth_ts": time.time()}
    s["auth_nonce"] = secrets.token_hex(16)
    s["auth"] = _frame_mac(s, tok)
    return s


def _verify_frame(hdr: Any, tok: str) -> bool:
    if not tok or type(hdr) is not dict or _opt(hdr, "protocol") != PROTOCOL_VERSION:
        return False
    if not all(k in hdr for k in ("auth", "auth_ts", "auth_nonce")):
        return False
    try:
        skew = abs(time.time() - float(hdr["auth_ts"]))
    except (TypeError, ValueError):
        return False
    ok_mac = hmac.compare_digest(_frame_mac(hdr, tok), str(hdr["auth"]))
    return skew <= _AUTH_MAX_SKEW_S and ok_mac


def write_tcp_frame(sock, hdr, payload: bytes = b"", token: str = "") -> None:
    plen = len(payload) if payload else int(_opt(hdr, "payload_len", 0))
    out = _sign_frame({**hdr, "payload_len": plen}, token)
    body = json.dumps(out, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(body) > MAX_HEADER_BYTES:
        raise CkptCacheError(f"header too large: {len(body)}")
    pkt = _HDR.pack(FRAME_MAGIC, len(body)) + body
    sock.sendall(pkt + payload if payload else pkt)


def read_tcp_header(sock, token: str = "") -> Tuple[Dict[str, Any], int]:
    magic, hlen = _HDR.unpack(store._recv_exact(sock, _HDR.size))
    if magic != FRAME_MAGIC or not (0 < hlen <= MAX_HEADER_BYTES):
        raise CkptCacheError(f"invalid frame: {magic!r}, {hlen}")
    hdr = json.loads(store._recv_exact(sock, hlen).decode("utf-8"))
    plen = int(_opt(hdr, "payload_len", 0)) if type(hdr) is dict else -1
    if plen < 0:
        raise CkptCacheError(f"invalid payload_len: {plen}")
    if token and not _verify_frame(hdr, token):
        raise CkptCacheError("invalid frame authentication")
    return hdr, plen


def read_tcp_frame(sock, token: str = "") -> Tuple[Dict[str, Any], bytes]:
    hdr, plen = read_tcp_header(sock, token=token)
    return hdr, (store._recv_exact(sock, plen) if plen else b"")


def _normalize_roots(raw: Any) -> Tuple[str, ...]:
    if not raw:
        return ()
    items = raw.split(",") if type(raw) is str else list(raw)
    return tuple(
        dict.fromkeys(os.path.realpath(str(x).strip()) for x in items if str(x).strip())
    )


def _validate_path_in_roots(path: str, roots: Tuple[str, ...]) -> Optional[str]:
    if not path or not roots:
        return None
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return None
    if not real.endswith(".safetensors"):
        return None
    for root in roots:
        try:
            if os.path.commonpath([root, real]) == root:
                return real
        except ValueError:
            continue
    return None


def _hash_blocks(mv: memoryview, total: int, blk: int, fkey: str, pool=None) -> bytes:
    if total <= 0 or blk <= 0 or not fkey:
        return b""
    key, nb = _dkey(fkey), (total + blk - 1) // blk

    def _slice(b0: int, b1: int) -> bytes:
        out = bytearray()
        for bi in range(b0, b1):
            c = mv[bi * blk : min((bi + 1) * blk, total)]
            out.extend(hashlib.blake2b(c, digest_size=16, key=key).digest())
        return bytes(out)

    w = 1 if (pool is None or nb < 4) else max(1, min(pool._max_workers, nb))
    if w <= 1:
        return _slice(0, nb)
    q, r = divmod(nb, w)
    futs, cur = [], 0
    for i in range(w):
        step = q + (1 if i < r else 0)
        futs.append(pool.submit(_slice, cur, cur + step))
        cur += step
    return b"".join(f.result() for f in futs)


def _compute_digests(fd: int, ln: int, fk: str, blk=DIGEST_BLOCK_BYTES, pool=None):
    if ln <= 0 or not fk:
        return b""
    with mmap.mmap(fd, ln, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ) as mm:
        mv = memoryview(mm)
        try:
            return _hash_blocks(mv, ln, blk, fk, pool)
        finally:
            mv.release()


def _verify_blocks(mv: memoryview, tot: int, blk: int, exp: bytes, fk: str, pool=None):
    if tot == 0:
        return len(exp) == 0
    if blk <= 0 or not fk or len(exp) != ((tot + blk - 1) // blk) * 16:
        return False
    return hmac.compare_digest(_hash_blocks(mv, tot, blk, fk, pool), exp)


def _align_blocks(rel: int, ln: int, rlen: int, blk: int, digs: bytes):
    cnt = (rlen + blk - 1) // blk if rlen and blk > 0 else 0
    if rel < 0 or ln < 0 or rel + ln > rlen or blk <= 0 or len(digs) != cnt * 16:
        return None
    a0 = (rel // blk) * blk if ln else 0
    return a0, (min(rlen, ((rel + ln + blk - 1) // blk) * blk) if ln else 0)


def stat_file_identity(path: str) -> Optional[Tuple[str, int, int]]:
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
        ok = stat.S_ISREG(st.st_mode)
        return (real, st.st_mtime_ns, st.st_size) if ok else None
    except OSError:
        return None


def make_file_key(realpath: str, mtime_ns: int, size_bytes: int) -> str:
    return hashlib.sha256(f"{realpath}:{mtime_ns}:{size_bytes}".encode()).hexdigest()


def select_owner(key: str, peers: Sequence[Dict[str, Any]], target_free: int):
    denom, best = max(1, target_free), None
    for p in peers:
        pid = str(p["peer_id"])
        dig = hashlib.blake2b(f"{pid}:{key}".encode(), digest_size=8).digest()
        h64 = struct.unpack("!Q", dig)[0]
        w = max(0.05, min(1.0, max(0, int(p["free_bytes"])) / denom))
        rank = (w / -math.log(min((h64 + 1) / 2**64, 0.9999999999999999)), h64, pid)
        if best is None or rank > best[0]:
            best = (rank, p)
    return best[1] if best is not None else None


def create_sealed_memfd_from_file(path: str, mt: int, sz: int, off: int, length: int):
    if off < 0 or length < 0 or off + length > sz:
        return None
    sfd = wfd = rfd = -1
    same = lambda: (lambda s: (s.st_mtime_ns, s.st_size) == (mt, sz))(os.fstat(sfd))
    try:
        sfd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        if not same():
            return None
        wfd = _MEMFD(b"rtp-ckpt-cache", 3)
        if wfd < 0:
            raise OSError(ctypes.get_errno(), "memfd_create")
        os.ftruncate(wfd, length)
        os.lseek(sfd, off, os.SEEK_SET)
        rem = length
        while rem > 0:
            buf = os.read(sfd, min(8 << 20, rem))
            if not buf:
                raise EOFError(f"unexpected EOF in {path}")
            mv, pos = memoryview(buf), 0
            while pos < len(mv):
                pos += os.write(wfd, mv[pos:])
            rem -= len(buf)
        if _FADVISE_OK and length > 0:
            try:
                os.posix_fadvise(sfd, off, length, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        if not same():
            return None
        fcntl.fcntl(wfd, 1033, _SEALS)  # F_ADD_SEALS
        rfd = os.open(f"/proc/self/fd/{wfd}", os.O_RDONLY | os.O_CLOEXEC)
        ret, rfd = rfd, -1
        return ret
    except OSError as exc:
        logging.warning("ckpt_store fill failed for %s: %s", path, exc)
        return None
    finally:
        close_fds((rfd, wfd, sfd))


def sample_host_memory(pool_used: int, pod_limit: int = 0) -> Tuple[int, int]:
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
    """Thread-safe Host-RAM LRU cache backed by sealed memfds and refcounted MRs."""

    def __init__(self, max_bytes, hi=0.80, lo=0.68, pod_lim=0, sample_fn=None):
        self._max_bytes = max(0, int(max_bytes))
        self._high_wm = max(0.1, min(0.99, float(hi)))
        self._low_wm = max(0.05, min(self._high_wm, float(lo)))
        self._sample = sample_fn or (lambda u: sample_host_memory(u, pod_lim))
        self._lock, self._reg_lock = threading.Lock(), threading.Lock()
        self._entries: "OrderedDict[str, list]" = OrderedDict()
        self._rdma_mrs, self._deferred_mrs, self._inflight = {}, {}, {}
        self._hp_ref: List[Optional[ThreadPoolExecutor]] = [None]
        self._used, self._stats = 0, {k: 0 for k in _STAT_KEYS.split()}

    max_cache_bytes = property(lambda s: s._max_bytes)
    _hash_pool = property(lambda s: s._hp_ref[0])

    def budget_snapshot(self) -> Tuple[int, int, int]:
        with self._lock:
            cap, used = self._max_bytes, self._used
        hu, hl = self._sample(used)
        fc = max(0, cap - used)
        return (
            (cap, used, fc)
            if hl <= 0
            else (cap, used, min(fc, max(0, int(self._high_wm * hl) - hu)))
        )

    def dup_for_read(self, key: str, is_remote: bool = True, count_hit: bool = True):
        with self._lock:
            ent = _opt(self._entries, key)
            if ent is None:
                return None
            self._entries.move_to_end(key)
            if count_hit:
                self._stats["remote_hits" if is_remote else "local_hits"] += 1
            return os.dup(ent[0]), ent[1]

    def get_block_digests(self, key: str):
        with self._lock:
            ent = _opt(self._entries, key)
            return (DIGEST_BLOCK_BYTES, ent[2], int(ent[1])) if ent else None

    def _detach_mr_locked(self, key: str, garbage: list) -> None:
        rec = self._rdma_mrs.pop(key, None)
        if rec is not None:
            if rec[4] > 0:
                rec[5] = True
                self._deferred_mrs[key] = rec
            else:
                garbage.append(rec)

    def _drop_entry_locked(self, key: str, ent: list, garbage: list) -> None:
        self._used -= ent[1]
        close_fds((ent[0],))
        self._detach_mr_locked(key, garbage)

    def _unpin_locked(self, key: str, rec: list):
        rec[4] = max(0, rec[4] - 1)
        return self._deferred_mrs.pop(key, None) if rec[5] and rec[4] == 0 else None

    def _lease_hit_locked(self, key: str, ptrs: List[int], single: bool):
        rec = _opt(self._rdma_mrs, key)
        if (
            rec is None
            or key not in self._entries
            or not all(p in rec[3] for p in ptrs)
        ):
            return None
        self._entries.move_to_end(key)
        rec[4] += 1
        self._stats["rdma_hits"] += 1
        self._stats["rdma_bytes"] += rec[2]
        rks = rec[3][ptrs[0]][1] if single else [rec[3][p][1] for p in ptrs]
        return rec[1], rks, rec[2]

    @staticmethod
    def _reg_ctx_list(ptrs: List[int], addr: int, length: int, lw: bool):
        mrs = {}
        for cp in ptrs:
            mp, _lk, rk, err = ckpt_rdma.reg_mr(cp, addr, length, lw=lw, rr=True)
            if not mp:
                [ckpt_rdma.dereg_mr(m) for m, _ in mrs.values()]
                return False, {}, err
            mrs[cp] = (mp, rk)
        return True, mrs, 0

    def acquire_rdma_lease(self, key: str, ctx_ptrs):
        single = type(ctx_ptrs) is int
        ptrs = [ctx_ptrs] if single else list(ctx_ptrs)
        if not ptrs or any(p <= 0 for p in ptrs):
            return None
        uniq = list(dict.fromkeys(ptrs))
        with self._lock:
            hit = self._lease_hit_locked(key, ptrs, single)
            if hit is not None or _opt(self._entries, key) is None:
                return hit
        dup_fd, own_addr, ln, new_mrs, pinned = -1, 0, 0, {}, None
        try:
            with self._reg_lock:
                with self._lock:
                    hit = self._lease_hit_locked(key, ptrs, single)
                    if hit is not None:
                        return hit
                    ent = _opt(self._entries, key)
                    if ent is None or ent[1] <= 0:
                        return None
                    rec = _opt(self._rdma_mrs, key)
                    if rec is not None:
                        rec[4] += 1
                        pinned, raddr, ln, is_rw = rec, rec[1], rec[2], bool(rec[6])
                        miss = [p for p in uniq if p not in rec[3]]
                    else:
                        dup_fd, ln = os.dup(ent[0]), int(ent[1])
                if pinned is not None:
                    ok, new_mrs, err = self._reg_ctx_list(miss, raddr, ln, is_rw)
                else:
                    ok, err, is_rw = False, 12, False
                    for fn, lw in (
                        (ckpt_rdma.mmap_ro, False),
                        (ckpt_rdma.mmap_priv_rw, True),
                    ):
                        addr = fn(dup_fd, ln)
                        if addr:
                            ok, new_mrs, err = self._reg_ctx_list(uniq, addr, ln, lw)
                            if ok:
                                own_addr, is_rw = addr, lw
                                break
                            ckpt_rdma.munmap(addr, ln)
                if not ok:
                    logging.warning("RDMA reg_mr fail %s len=%d err=%d", key, ln, err)
                    return None
                with self._lock:
                    if key not in self._entries or (
                        pinned and _opt(self._rdma_mrs, key) is not pinned
                    ):
                        return None
                    if pinned is not None:
                        pinned[3].update(new_mrs)
                        rec, pinned = pinned, None
                    else:
                        rec = [dup_fd, own_addr, ln, new_mrs, 1, False, is_rw]
                        self._rdma_mrs[key] = rec
                        dup_fd, own_addr = -1, 0
                    new_mrs = {}
                    self._entries.move_to_end(key)
                    self._stats["rdma_hits"] += 1
                    self._stats["rdma_bytes"] += ln
                    rks = rec[3][ptrs[0]][1] if single else [rec[3][p][1] for p in ptrs]
                    return rec[1], rks, rec[2]
        finally:
            if pinned is not None:
                with self._lock:
                    dead = self._unpin_locked(key, pinned)
                if dead is not None:
                    _destroy_mr(dead)
            [ckpt_rdma.dereg_mr(m) for m, _ in new_mrs.values()]
            if own_addr:
                ckpt_rdma.munmap(own_addr, ln)
            close_fds((dup_fd,))

    def release_rdma_lease(self, key: str) -> None:
        dead = None
        with self._lock:
            rec = _opt(self._rdma_mrs, key) or _opt(self._deferred_mrs, key)
            if rec is not None:
                dead = self._unpin_locked(key, rec)
        if dead is not None:
            _destroy_mr(dead)

    def fill_from_file(
        self,
        key,
        path,
        mt,
        sz,
        off,
        ln,
        loader_fn=create_sealed_memfd_from_file,
        file_key="",
    ):
        if ln < 0 or ln > self._max_bytes:
            with self._lock:
                self._stats["bypasses"] += 1
            return False
        leader = False
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return True
            st = _opt(self._inflight, key)
            if st is None:
                st = self._inflight.setdefault(key, [threading.Event(), False])
                leader = True
        if not leader:
            st[0].wait()
            return bool(st[1])
        ok, ro_fd, garbage = False, None, []
        try:
            if self._ensure_headroom(ln):
                ro_fd = loader_fn(path, mt, sz, off, ln)
            if ro_fd is not None:
                fk = file_key or make_file_key(os.path.realpath(path), mt, sz)
                hp = (
                    _lazy_pool(self._lock, self._hp_ref, 4, "ckpt_hash")
                    if ln >= DIGEST_BLOCK_BYTES * 4
                    else None
                )
                digs = _compute_digests(ro_fd, ln, fk, pool=hp)
                with self._lock:
                    if self._evict_locked(self._used + ln - self._max_bytes, garbage):
                        old = self._entries.pop(key, None)
                        if old is not None:
                            self._drop_entry_locked(key, old, garbage)
                        self._entries[key] = [ro_fd, ln, digs]
                        self._used += ln
                        self._stats["cold_fills"] += 1
                        ro_fd, ok = None, True
            if not ok:
                with self._lock:
                    self._stats["bypasses"] += 1
            return ok
        finally:
            [_destroy_mr(r) for r in garbage]
            close_fds((ro_fd,) if ro_fd is not None else ())
            with self._lock:
                self._inflight.pop(key, None)
                st[1] = ok
                st[0].set()

    def _evict_locked(self, target_free: int, garbage: list) -> bool:
        freed = 0
        while freed < target_free and self._entries:
            victim, ent = self._entries.popitem(last=False)
            self._stats["evictions"] += 1
            self._drop_entry_locked(victim, ent, garbage)
            freed += ent[1]
        return freed >= target_free

    def _ensure_headroom(self, needed: int) -> bool:
        garbage = []
        try:
            with self._lock:
                need = self._used + needed - self._max_bytes
                ok = needed <= self._max_bytes and self._evict_locked(need, garbage)
                used = self._used
            if not ok:
                return False
            for _ in range(2):
                hu, hl = self._sample(used)
                if hl <= 0 or hu + needed <= int(self._high_wm * hl):
                    return True
                with self._lock:
                    ev = max(0, hu + needed - int(self._low_wm * hl))
                    self._evict_locked(ev, garbage)
                    used = self._used
            return False
        finally:
            [_destroy_mr(r) for r in garbage]

    def evict_to_watermark(self) -> int:
        with self._lock:
            before = self._used
        if before == 0:
            return 0
        self._ensure_headroom(0)
        with self._lock:
            return max(0, before - self._used)

    def clear(self) -> int:
        garbage = []
        with self._lock:
            n = len(self._entries)
            [self._detach_mr_locked(k, garbage) for k in list(self._rdma_mrs)]
            close_fds([e[0] for e in self._entries.values()])
            self._entries.clear()
            self._used = 0
        [_destroy_mr(r) for r in garbage]
        return n

    def close(self) -> None:
        self.clear()
        with self._lock:
            left = list(self._deferred_mrs.values())
            self._deferred_mrs.clear()
            hp, self._hp_ref[0] = self._hp_ref[0], None
        [_destroy_mr(r) for r in left]
        if hp is not None:
            hp.shutdown(wait=True)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            d = {**self._stats, "mem_used_bytes": self._used}
            d["max_cache_bytes"], d["entry_count"] = self._max_bytes, len(self._entries)
            return d


def _tcp_rpc(host, port, req, conn_to, io_to, keep_open=False, token=""):
    if not token:
        raise CkptCacheError("missing auth token for TCP RPC")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(conn_to)
        s.connect((host, port))
        s.settimeout(io_to)
        write_tcp_frame(s, req, token=token)
        if keep_open:
            return (s, *read_tcp_header(s, token=token))
        rep, _ = read_tcp_frame(s, token=token)
        s.close()
        return rep
    except BaseException:
        s.close()
        raise


def _parse_chunk_desc(
    d: Dict[str, Any], fds: Sequence[int], used: Set[int]
) -> ChunkRef:
    idx, ck = int(_opt(d, "index", 0)), str(d["chunk_key"])
    off, ln = int(d["offset"]), int(d["length"])
    if "fd_index" in d:
        fi = int(d["fd_index"])
        if not (0 <= fi < len(fds)) or fi in used:
            raise CkptCacheError(f"invalid fd_index {fi}")
        used.add(fi)
        return ChunkRef(ck, off, ln, fd=fds[fi], index=idx)
    if "host" in d and "port" in d:
        h, pt = str(d["host"]), int(d["port"])
        return ChunkRef(ck, off, ln, host=h, port=pt, index=idx)
    raise CkptCacheError(f"invalid chunk descriptor: {d!r}")


def _close_peer(p: list) -> None:
    _qclose(p[0])
    _destroy_qps([qp for _cp, qp in p[1]])


class CkptCacheClient:
    """Fail-open client over local UDS, optional 1-sided RDMA Read, and TCP fallback."""

    def __init__(
        self,
        socket_name=DEFAULT_SOCKET,
        timeout_s=DEFAULT_RPC_TIMEOUT_S,
        allow_rdma=True,
        rdma_dev="",
        auth_token="",
        unavailable_cooldown_s=UNAVAILABLE_COOLDOWN_S,
    ) -> None:
        self._socket_name = (socket_name or "").strip()
        self._timeout_s = max(0.2, float(timeout_s))
        self._allow_rdma, self._rdma_dev = allow_rdma, rdma_dev
        self._auth_token = auth_token.strip()
        self._unavail_cd = max(0.0, float(unavailable_cooldown_s))
        self._unavail_lock, self._rdma_lock = threading.Lock(), threading.Lock()
        self._unavail_until, self._logged_unavail, self._rdma_init = 0.0, False, False
        self._rdma_ctxs: List[Tuple[int, ckpt_rdma.RdmaInfo]] = []
        self._rdma_peers, self._rdma_disabled = {}, set()
        self._hp_ref: List[Optional[ThreadPoolExecutor]] = [None]

    _hash_pool = property(lambda s: s._hp_ref[0])

    def _rpc(self, host: str, port: int, req: Dict[str, Any], keep: bool = False):
        c_to = min(1.0, self._timeout_s)
        return _tcp_rpc(host, port, req, c_to, self._timeout_s, keep, self._auth_token)

    def _mark_unavail(self, reason: object) -> None:
        with self._unavail_lock:
            self._unavail_until = time.monotonic() + self._unavail_cd
            if not self._logged_unavail:
                self._logged_unavail = True
                msg = "ckpt_cache unavailable on %r (%s); skipping %.0fs"
                logging.warning(msg, self._socket_name, reason, self._unavail_cd)

    def _ensure_rdma(self) -> List[Tuple[int, ckpt_rdma.RdmaInfo]]:
        if not self._allow_rdma:
            return []
        with self._rdma_lock:
            if not self._rdma_init:
                self._rdma_init = True
                self._rdma_ctxs = ckpt_rdma.open_ctxs(self._rdma_dev)
            return list(self._rdma_ctxs)

    rdma_context_ptrs = lambda s: [p for p, _ in s._ensure_rdma()]
    rdma_context_ptr = lambda s: (lambda ps: ps[0] if ps else 0)(s.rdma_context_ptrs())

    def _get_rdma_peer(self, host: str, port: int):
        ctxs, key = self._ensure_rdma(), (host, port)
        if not ctxs or not self._auth_token:
            return None
        with self._rdma_lock:
            if key in self._rdma_disabled:
                return None
            if key in self._rdma_peers:
                return self._rdma_peers[key]
        created = []
        for cp, inf in ctxs:
            cr = ckpt_rdma.qp_create(cp, inf)
            if cr is not None:
                created.append((cp, cr[0], cr[1]))
        if not created:
            return None
        qps, hs = [x[1] for x in created], [x[2] for x in created]
        sock = None
        try:
            req = {"op": "RDMA_CONNECT", **hs[0], "rails": hs}
            sock, rep, _ = self._rpc(host, port, req, True)
            if _opt(rep, "status") != "OK":
                sock.close()
                _destroy_qps(qps)
                if _opt(rep, "status") == "FALLBACK_TCP":
                    with self._rdma_lock:
                        self._rdma_disabled.add(key)
                return None
            rrs = _opt(rep, "rails")
            if type(rrs) is not list or not rrs:
                rrs = [rep]
            k = min(len(qps), len(rrs))
            [ckpt_rdma.qp_connect(qps[i], rrs[i]) for i in range(k)]
            _destroy_qps(qps[k:])
            rails = [(created[i][0], qps[i]) for i in range(k)]
            peer = [sock, rails, threading.Lock(), {}, 0]
            with self._rdma_lock:
                prev = _opt(self._rdma_peers, key)
                if prev is not None:
                    _close_peer(peer)
                    return prev
                self._rdma_peers[key] = peer
                return peer
        except (OSError, CkptCacheError, EOFError, ValueError) as exc:
            logging.warning("RDMA peer connect err %s:%d: %s", host, port, exc)
            _qclose(sock)
            _destroy_qps(qps)
            return None

    def _drop_rdma_peer(self, key, target, permanent: bool = False) -> None:
        with self._rdma_lock:
            if permanent:
                self._rdma_disabled.add(key)
            if target is not None and _opt(self._rdma_peers, key) is target:
                self._rdma_peers.pop(key, None)
            else:
                target = None
        if target is not None:
            _close_peer(target)

    def _uds_call(self, req: Dict[str, Any], timeout_s: Optional[float] = None):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(CONNECT_TIMEOUT_S)
            s.connect(store._address(self._socket_name))
            t = self._timeout_s if timeout_s is None else max(0.2, float(timeout_s))
            dl = time.monotonic() + t
            store.send_message(s, req, deadline=dl)
            return store.recv_message(s, deadline=dl)

    def lookup_shard(self, path: str) -> Optional[ShardPlan]:
        if not self._socket_name:
            return None
        with self._unavail_lock:
            if time.monotonic() < self._unavail_until:
                return None
        ident = stat_file_identity(path)
        if ident is None:
            return None
        real, mtime_ns, size = ident
        fkey = make_file_key(real, mtime_ns, size)
        req = {"op": "LOOKUP_SHARD", "protocol": PROTOCOL_VERSION, "path": real}
        req.update({"file_key": fkey, "mtime_ns": mtime_ns, "size_bytes": size})
        try:
            rep, fds = self._uds_call(req)
        except TimeoutError as exc:
            logging.warning("ckpt_cache LOOKUP_SHARD timeout %s: %s", real, exc)
            return None
        except (OSError, store.StoreError, EOFError) as exc:
            self._mark_unavail(exc)
            return None
        if _opt(rep, "protocol") != PROTOCOL_VERSION:
            close_fds(fds)
            got = _opt(rep, "protocol")
            self._mark_unavail(f"protocol mismatch got={got} exp={PROTOCOL_VERSION}")
            return None
        with self._unavail_lock:
            self._unavail_until, self._logged_unavail = 0.0, False
        if _opt(rep, "status") != "OK":
            close_fds(fds)
            return None
        tok = _opt(rep, "auth_token", "")
        if tok and not self._auth_token:
            self._auth_token = str(tok)
        used: Set[int] = set()
        try:
            chunks = [_parse_chunk_desc(d, fds, used) for d in _opt(rep, "chunks", [])]
        except BaseException:
            close_fds(fds)
            return None
        close_fds([fd for i, fd in enumerate(fds) if i not in used])
        return ShardPlan(fkey, real, mtime_ns, size, chunks)

    def _emit_verified_blocks(
        self, rel, ln, a0, a1, blk, digs, fk, rd_fn, acq, cb
    ) -> bool:
        pos, req_end, bi0 = a0, rel + ln, a0 // blk
        while pos < a1:
            end, mv, direct = rd_fn(pos, a1)
            rn, b0, b1 = end - pos, (pos // blk) - bi0, ((end + blk - 1) // blk) - bi0
            hp = None
            if rn >= blk * 4:
                hp = _lazy_pool(self._unavail_lock, self._hp_ref, 8, "ckpt_cli_hash")
            sub = digs[b0 * 16 : b1 * 16]
            if rn <= 0 or not _verify_blocks(mv[:rn], rn, blk, sub, fk, hp):
                return False
            c0, c1 = max(rel, pos) - pos, min(req_end, end) - pos
            dst_off = (pos + c0) - rel
            if direct:
                cb(c0, dst_off, c1 - c0)
            else:
                sp = c0
                while sp < c1:
                    cmv = acq()
                    tk = min(len(cmv), c1 - sp)
                    cmv[:tk] = mv[sp : sp + tk]
                    cb(0, dst_off + (sp - c0), tk)
                    sp += tk
            pos = end
        return True

    def read_remote_range_rdma(self, ref, plan, rel, ln, acq_mr, on_chunk) -> bool:
        if ln == 0:
            return True
        if ref.is_local or ln < 0 or rel < 0 or not self._auth_token:
            return False
        peer = self._get_rdma_peer(ref.host, ref.port)
        if peer is None:
            return False
        tmo_ms, key = int(self._timeout_s * 1000), (ref.host, ref.port)
        sock, rails, plock, leases, _ = peer
        try:
            with plock:
                lease = _opt(leases, ref.chunk_key)
                if lease is None:
                    req = {"op": "RDMA_LEASE", "path": plan.path}
                    req["file_key"], req["chunk_index"] = plan.file_key, ref.index
                    write_tcp_frame(sock, req, token=self._auth_token)
                    rep, _ = read_tcp_frame(sock, token=self._auth_token)
                    if _opt(rep, "status") != "OK":
                        if _opt(rep, "status") == "FALLBACK_TCP":
                            self._drop_rdma_peer(key, peer, permanent=True)
                        return False
                    r_raw = _opt(rep, "rkeys")
                    ok_l = type(r_raw) is list and r_raw
                    rks = [int(x) for x in r_raw] if ok_l else [int(rep["rkey"])]
                    ra, rln = int(rep["raddr"]), int(rep["length"])
                    blk = int(rep["digest_block_bytes"])
                    digs = base64.b64decode(str(rep["block_digests"]))
                    lease = (ra, rks, rln, blk, digs)
                    leases[ref.chunk_key] = lease
                raddr, rkeys, rlen, blk, digs = lease
                al = _align_blocks(rel, ln, rlen, blk, digs)
                if al is None:
                    self._drop_rdma_peer(key, peer)
                    return False

                def rd_one(pos, a1):
                    laddr, lks, mv = acq_mr()
                    cap = len(mv)
                    if cap < min(blk, a1 - pos):
                        raise CkptCacheError("RDMA bounce buffer smaller than block")
                    mcap = max(1, cap // blk) * blk
                    end = a1 if (a1 - pos <= cap) else min(a1, pos + mcap)
                    tot, nb = end - pos, (end - pos + blk - 1) // blk
                    if type(lks) is int:
                        act = (
                            [(rails[0][0], rails[0][1], lks, rkeys[0])] if rails else []
                        )
                    else:
                        act = []
                        for i, (cp, qp) in enumerate(rails[: len(rkeys)]):
                            if cp in lks:
                                act.append((cp, qp, lks[cp], rkeys[i]))
                    if not act:
                        raise CkptCacheError("no matching RDMA rail key")
                    if len(act) == 1 or nb < 2:
                        ri = peer[4] % len(act)
                        peer[4] = (ri + 1) % len(act)
                        _cp, qp, lk, rk = act[ri]
                        ckpt_rdma.qp_read(qp, laddr, lk, raddr + pos, rk, tot, tmo_ms)
                    else:
                        k, s = min(len(act), nb), peer[4] % len(act)
                        peer[4] = (s + 1) % len(act)
                        q, r = divmod(nb, k)
                        ops, bcur, bo = [], pos, 0
                        for j in range(k):
                            seg = min((q + (1 if j < r else 0)) * blk, end - bcur)
                            _cp, qp, lk, rk = act[(s + j) % len(act)]
                            ops.append((qp, laddr + bo, lk, raddr + bcur, rk, seg))
                            bcur, bo = bcur + seg, bo + seg
                        ckpt_rdma.qp_read_multi(ops, tmo_ms)
                    return end, mv, True

                a0, a1 = al
                sd = digs[(a0 // blk) * 16 : ((a1 + blk - 1) // blk) * 16]
                emit = self._emit_verified_blocks
                ok = emit(
                    rel,
                    ln,
                    a0,
                    a1,
                    blk,
                    sd,
                    plan.file_key,
                    rd_one,
                    lambda: b"",
                    on_chunk,
                )
                if not ok:
                    self._drop_rdma_peer(key, peer)
                return ok
        except (OSError, CkptCacheError, EOFError, KeyError, ValueError) as exc:
            logging.warning(
                "RDMA read err %s:%d %s: %s", ref.host, ref.port, ref.chunk_key, exc
            )
            self._drop_rdma_peer(key, peer)
            return False

    def release_shard_leases(self, plan: ShardPlan) -> None:
        if not self._auth_token:
            return
        for c in plan.chunks:
            if c.is_local:
                continue
            key = (c.host, c.port)
            with self._rdma_lock:
                peer = _opt(self._rdma_peers, key)
            if peer is None:
                continue
            try:
                with peer[2]:
                    if c.chunk_key in peer[3]:
                        peer[3].pop(c.chunk_key, None)
                        req = {"op": "RDMA_RELEASE", "chunk_key": c.chunk_key}
                        write_tcp_frame(peer[0], req, token=self._auth_token)
                        read_tcp_frame(peer[0], token=self._auth_token)
            except (OSError, CkptCacheError, EOFError):
                self._drop_rdma_peer(key, peer)

    def stream_remote_range(self, ref, plan, rel, ln, acquire_buf, on_chunk) -> bool:
        if ln == 0:
            return True
        if (
            ref.is_local
            or ln < 0
            or rel < 0
            or rel + ln > ref.length
            or not self._auth_token
        ):
            return False
        req = {"op": "GET_RANGE", "path": plan.path, "file_key": plan.file_key}
        req.update({"chunk_index": ref.index, "rel_offset": rel, "length": ln})
        try:
            s, rep, plen = self._rpc(ref.host, ref.port, req, True)
            with s:
                if _opt(rep, "status") != "OK":
                    return False
                a0, blk = int(rep["aligned_start"]), int(rep["digest_block_bytes"])
                digs = base64.b64decode(str(rep["block_digests"]))
                a1 = a0 + plen
                nb = (plen + blk - 1) // blk if plen > 0 and blk > 0 else 0
                if blk <= 0 or a0 > rel or a1 < rel + ln or len(digs) != nb * 16:
                    return False

                def rx_one(pos, end_lim):
                    blen, mv = min(blk, end_lim - pos), acquire_buf()
                    direct = len(mv) >= blen
                    bmv = mv[:blen] if direct else memoryview(bytearray(blen))
                    recv_into_exact(s, bmv)
                    return pos + blen, bmv, direct

                emit = self._emit_verified_blocks
                return emit(
                    rel,
                    ln,
                    a0,
                    a1,
                    blk,
                    digs,
                    plan.file_key,
                    rx_one,
                    acquire_buf,
                    on_chunk,
                )
        except (OSError, CkptCacheError, EOFError, KeyError, ValueError) as exc:
            logging.warning(
                "TCP GET_RANGE fail %s:%d %s: %s",
                ref.host,
                ref.port,
                ref.chunk_key,
                exc,
            )
            return False

    def close(self) -> None:
        with self._rdma_lock:
            peers, ctxs = list(self._rdma_peers.values()), list(self._rdma_ctxs)
            self._rdma_ctxs, self._rdma_init = [], False
            self._rdma_peers.clear()
        with self._unavail_lock:
            hp, self._hp_ref[0] = self._hp_ref[0], None
        [_close_peer(p) for p in peers]
        [ckpt_rdma.close_ctx(cp) for cp, _ in ctxs]
        if hp is not None:
            hp.shutdown(wait=True)


def _hosts_match(conn_ip: str, peer_host: str) -> bool:
    cip, h = _norm_ip(conn_ip), _norm_ip(peer_host)
    if h in ("localhost", "127.0.0.1", "::1"):
        pips = {"127.0.0.1", "::1"}
    else:
        try:
            infos = socket.getaddrinfo(h, None, proto=socket.IPPROTO_TCP)
            pips = {_norm_ip(i[4][0]) for i in infos}
        except OSError:
            pips = {h}
    loop = {"127.0.0.1", "::1"}
    return True if (cip in loop and (pips & loop)) else cip in pips


def _detect_host(peers: Sequence[Tuple[str, int]]) -> str:
    for host, port in list(peers) + [("10.0.0.1", 80)]:
        if host in ("127.0.0.1", "localhost", "::1"):
            return "127.0.0.1"
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((host, port or 80))
                ip = s.getsockname()[0]
                if ip and not ip.startswith(("0.", "::")):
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


def _redis_op(uri: str, fn):
    try:
        import redis
    except ImportError:
        return None
    r = None
    try:
        r = redis.Redis.from_url(
            uri, socket_connect_timeout=2.0, socket_timeout=2.0, decode_responses=True
        )
        return fn(r)
    except Exception:
        return None
    finally:
        _qclose(r)


def _redis_sync(uri: str, key: str, member: str, ttl_s: float):
    now = time.time()
    cut, exp = now - max(1.0, float(ttl_s)), int(max(60.0, float(ttl_s) * 4.0))

    def _run(r):
        p = r.pipeline()
        p.zadd(key, {member: now})
        p.zremrangebyscore(key, "-inf", f"({cut:.3f}")
        p.expire(key, exp)
        p.zrangebyscore(key, f"{cut:.3f}", "+inf")
        return p.execute()

    res = _redis_op(uri, _run)
    return _parse_peers(res[-1]) if res is not None else None


_OPT_SPECS: Tuple[Tuple[Optional[str], str, Any, Any, int], ...] = (
    ("--socket", "socket_name", str, DEFAULT_SOCKET, 1),
    ("--listen-host", "listen_host", str, "127.0.0.1", 1),
    ("--listen-port", "listen_port", int, DEFAULT_PORT, 1),
    ("--advertise-host", "advertise_host", str, "", 1),
    ("--redis-uri", "redis_uri", str, "", 1),
    ("--redis-uri-env", "redis_uri_env", str, "", 1),
    ("--redis-pool", "redis_pool", str, "", 1),
    ("--redis-pool-env", "redis_pool_env", str, "", 1),
    ("--auth-token", "auth_token", str, "", 1),
    ("--auth-token-file", "auth_token_file", str, "", 1),
    ("--auth-token-env", "auth_token_env", str, "", 1),
    ("--allowed-roots", "allowed_roots", str, "", 1),
    ("--transport", "transport", str, "auto", 1),
    ("--rdma-dev", "rdma_dev", str, "", 1),
    ("--max-cache-gb", "max_cache_bytes", float, 64.0, 1 << 30),
    ("--pod-memory-limit-gb", "pod_memory_limit_bytes", float, 0.0, 1 << 30),
    ("--high-watermark", "high_watermark", float, 0.80, 1),
    ("--low-watermark", "low_watermark", float, 0.68, 1),
    ("--heartbeat-interval-s", "heartbeat_interval_s", float, HEARTBEAT_INTERVAL_S, 1),
    ("--peer-dead-timeout-s", "peer_dead_timeout_s", float, PEER_DEAD_TIMEOUT_S, 1),
    (None, "peers", None, (), 1),
    (None, "max_workers", None, 128, 1),
    (None, "sample_memory_fn", None, None, 1),
)
_DEFAULTS = {
    k: (int(v * s) if s > 1 and v is not None else v) for _, k, _, v, s in _OPT_SPECS
}


def _cfg_str(c: Dict[str, Any], k: str, env_k: str = "") -> str:
    v = str(c[k] or "").strip()
    if v or not env_k:
        return v
    ek = str(c[env_k] or "").strip()
    return str(_opt(os.environ, ek, "")).strip() if ek else ""


class CkptCacheDaemon:
    """Native Host-RAM checkpoint shard cache daemon (stdlib + optional RDMA, zero VRAM)."""

    _rdma_ctx_ptr = property(lambda s: s._rdma_ctxs[0][0] if s._rdma_ctxs else 0)
    _rdma_info = property(lambda s: s._rdma_ctxs[0][1] if s._rdma_ctxs else None)

    def __init__(
        self,
        socket_name=DEFAULT_SOCKET,
        listen_host="127.0.0.1",
        listen_port=DEFAULT_PORT,
        **opts,
    ):
        unknown = set(opts) - _DEFAULTS.keys()
        if unknown:
            raise TypeError(f"unexpected option(s): {sorted(unknown)}")
        c = {**_DEFAULTS, **opts}
        c["socket_name"], c["listen_host"], c["listen_port"] = (
            socket_name,
            listen_host,
            listen_port,
        )
        self._c, self._socket_name, self._advertise_host = (
            c,
            c["socket_name"],
            c["advertise_host"],
        )
        self._listen_host = (
            str(c["listen_host"]).strip() if c["listen_host"] else "auto"
        )
        tok = _cfg_str(c, "auth_token")
        tf = str(c["auth_token_file"] or "").strip()
        if not tok and tf:
            with open(tf, encoding="utf-8") as f:
                tok = f.read().strip()
        self._auth_token = tok or _cfg_str(c, "auth_token", "auth_token_env")
        self._allowed_roots = _normalize_roots(c["allowed_roots"])
        self._static_peers = _parse_peers(c["peers"])
        uri = _cfg_str(c, "redis_uri", "redis_uri_env")
        rpool = _cfg_str(c, "redis_pool", "redis_pool_env")
        has_r = bool(self._auth_token and uri and rpool and urlsplit(uri).hostname)
        self._redis_uri = uri if has_r else ""
        self._redis_key = f"{_REDIS_PREFIX}{rpool}" if has_r else ""
        self._redis_peers: List[Tuple[str, int]] = []
        tr = str(c["transport"] or "auto").strip().lower()
        if tr not in ("auto", "rdma", "tcp"):
            raise ValueError(f"invalid transport {tr!r}")
        self._transport = tr
        self._rdma_ctxs: List[Tuple[int, ckpt_rdma.RdmaInfo]] = []
        self._hb_interval = max(0.05, float(c["heartbeat_interval_s"]))
        self._dead_timeout = max(0.2, float(c["peer_dead_timeout_s"]))
        self._epoch = int(time.time() * 1000)
        mb, hi, lo = c["max_cache_bytes"], c["high_watermark"], c["low_watermark"]
        plim, sfn = c["pod_memory_limit_bytes"], c["sample_memory_fn"]
        self.pool = MemfdPool(mb, hi, lo, plim, sfn)
        self._peers_lock, self._conns_lock = threading.Lock(), threading.Lock()
        self._live_peers, self._conns = {}, set()
        self._stop_ev, self._uds_sock, self._tcp_sock = threading.Event(), None, None
        self._executor = ThreadPoolExecutor(
            c["max_workers"], thread_name_prefix="ckpt_cache"
        )
        self._threads, self.bound_port, self.peer_id = [], 0, ""

    def _reply_tcp(self, conn, status: str, sign: bool = True, **extra) -> None:
        tok = self._auth_token if sign else ""
        write_tcp_frame(conn, {"status": status, **extra}, token=tok)

    def _configured_peers(self) -> List[Tuple[str, int]]:
        return list(dict.fromkeys(self._static_peers + self._redis_peers))

    def _sync_redis_once(self) -> None:
        if self._redis_uri and self.bound_port and self._advertise_host:
            m, ttl = f"{self._advertise_host}:{self.bound_port}", max(
                self._dead_timeout, 5.0
            )
            peers = _redis_sync(self._redis_uri, self._redis_key, m, ttl)
            if peers is not None:
                self._redis_peers = peers

    def _self_peer(self) -> Dict[str, Any]:
        cap, used, free = self.pool.budget_snapshot()
        h, pt = self._advertise_host, self.bound_port
        return make_peer(self.peer_id, h, pt, cap, used, free, self._epoch)

    def _active_ring(self, distributed: bool) -> List[Dict[str, Any]]:
        me = self._self_peer()
        if not distributed:
            return [me]
        now, dl = time.monotonic(), self._dead_timeout
        with self._peers_lock:
            ps = [
                p
                for pid, p in self._live_peers.items()
                if pid != self.peer_id and now - p["last_seen"] <= dl
            ]
            return [me] + ps

    def start(self) -> None:
        if self._auth_token and self._transport != "tcp":
            self._rdma_ctxs = ckpt_rdma.open_ctxs(str(self._c["rdma_dev"] or ""))
            if not self._rdma_ctxs and self._transport == "rdma":
                logging.warning("RDMA requested but unavailable; falling back to TCP")
        uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        uds.bind(store._address(self._socket_name))
        uds.listen(128)
        uds.settimeout(0.5)
        self._uds_sock = uds
        threads: List[Tuple[str, Any]] = [
            ("ckpt_uds", lambda: self._accept_loop(uds, self._handle_uds)),
            ("ckpt_bg", self._background_loop),
        ]
        if self._auth_token:
            sp = urlsplit(self._redis_uri) if self._redis_uri else None
            hint = [(sp.hostname, int(sp.port or 6379))] if sp and sp.hostname else []
            auto_ip = _detect_host(hint + self._configured_peers())
            bh = self._listen_host
            if not bh or bh == "auto" or bh.startswith(("0.", "::")):
                bh = auto_ip or "127.0.0.1"
            if not bh or bh.startswith("0."):
                bh = "127.0.0.1"
            tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            tcp.bind((bh, self._c["listen_port"]))
            tcp.listen(128)
            tcp.settimeout(0.5)
            self._tcp_sock, self.bound_port = tcp, tcp.getsockname()[1]
            self._advertise_host = self._advertise_host or bh
            self.peer_id = f"{self._advertise_host}:{self.bound_port}"
            threads.append(
                ("ckpt_tcp", lambda: self._accept_loop(tcp, self._handle_tcp))
            )
        else:
            self._tcp_sock, self.bound_port = None, 0
            self._advertise_host = self._advertise_host or "127.0.0.1"
            self.peer_id = f"local:{self._socket_name}"
        for name, fn in threads:
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        if self._auth_token:
            self._sync_redis_once()
            self._probe_peers_once()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._redis_uri and self.bound_port and self._advertise_host:
            m = f"{self._advertise_host}:{self.bound_port}"
            _redis_op(self._redis_uri, lambda r: r.zrem(self._redis_key, m))
        [_qclose(s) for s in (self._uds_sock, self._tcp_sock)]
        with self._conns_lock:
            active = list(self._conns)
        for c in active:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        [t.join(timeout=2.0) for t in self._threads]
        self._executor.shutdown(wait=True)
        self.pool.close()
        [ckpt_rdma.close_ctx(cp) for cp, _ in self._rdma_ctxs]
        self._rdma_ctxs = []

    def wait_forever(self) -> None:
        while not self._stop_ev.is_set():
            self._stop_ev.wait(1.0)

    def _accept_loop(self, sock: socket.socket, handler) -> None:
        while not self._stop_ev.is_set():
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
            dl = time.monotonic() + DEFAULT_RPC_TIMEOUT_S
            req, fds = store.recv_message(conn, deadline=dl)
            close_fds(fds)
            op = _opt(req, "op")
            if op == "LOOKUP_SHARD":
                self._lookup_shard(conn, req)
                return
            if op == "STATUS":
                rep = self._status_payload()
            elif op == "CLEAR":
                rep = {"status": "OK", "cleared": self.pool.clear()}
            elif op == "STOP":
                rep = {"status": "OK"}
                threading.Thread(target=self.stop, daemon=True).start()
            else:
                rep = {"status": "ERR", "error": f"unknown op: {op}"}
            store.send_message(conn, rep)
        except Exception as exc:
            logging.debug("UDS error: %s", exc)
        finally:
            conn.close()

    def _status_payload(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._peers_lock:
            self._prune_peers_locked(now)
            vs = [p for p in self._live_peers.values() if p["peer_id"] != self.peer_id]
            peers = [{**p, "age_s": round(now - p["last_seen"], 2)} for p in vs]
        st = self.pool.stats()
        hu, hl = self.pool._sample(st["mem_used_bytes"])
        devs = ",".join(i.device_name for _, i in self._rdma_ctxs)
        alive = [p for p in peers if p["age_s"] <= self._dead_timeout]
        d: Dict[str, Any] = {"status": "OK", "protocol": PROTOCOL_VERSION}
        d["peer_id"], d["host"] = self.peer_id, self._advertise_host
        d["port"], d["redis_pool"] = self.bound_port, self._redis_key
        d["transport"], d["rdma_dev"] = ("rdma" if self._rdma_ctxs else "tcp"), devs
        d["stats"], d["peers"] = st, peers
        d["host_mem_used"], d["host_mem_limit"], d["alive_peers"] = hu, hl, alive
        return d

    def _resolve_file(
        self, raw_path: str, expected_fkey: str = "", require_roots: bool = False
    ):
        if not raw_path:
            return None
        if require_roots or self._allowed_roots:
            real = _validate_path_in_roots(raw_path, self._allowed_roots)
        else:
            real = os.path.realpath(raw_path) if not self._auth_token else None
        ident = stat_file_identity(real) if real else None
        if ident is None:
            return None
        real, mt, sz = ident
        fkey = make_file_key(real, mt, sz)
        if sz <= 0 or (expected_fkey and expected_fkey != fkey):
            return None
        return real, mt, sz, fkey, f"{fkey}:0"

    def _get_or_fill_fd(self, ckey, real, mt, sz, fkey, is_remote: bool):
        got = self.pool.dup_for_read(ckey, is_remote, True)
        if got is None and self.pool.fill_from_file(
            ckey, real, mt, sz, 0, sz, file_key=fkey
        ):
            got = self.pool.dup_for_read(ckey, is_remote, count_hit=False)
        return got

    def _lookup_shard(self, conn: socket.socket, req: Dict[str, Any]) -> None:
        P = PROTOCOL_VERSION
        if "protocol" in req and int(req["protocol"]) != P:
            store.send_message(
                conn, {"status": "ERR", "error": "protocol_mismatch", "protocol": P}
            )
            return
        res = self._resolve_file(str(req["path"]), str(_opt(req, "file_key", "")))
        if res is None:
            store.send_message(conn, {"status": "BYPASS", "protocol": P})
            return
        real, mt, sz, fkey, ckey = res
        ring = self._active_ring(bool(self._auth_token))
        owner = select_owner(ckey, ring, max(1, self.pool.max_cache_bytes // 4))
        desc = {"chunk_key": ckey, "index": 0, "offset": 0, "length": sz}
        fds: List[int] = []
        try:
            if owner is None or owner["peer_id"] == self.peer_id:
                got = self._get_or_fill_fd(ckey, real, mt, sz, fkey, False)
                if got is None:
                    store.send_message(conn, {"status": "BYPASS", "protocol": P})
                    return
                desc["fd_index"] = 0
                fds.append(got[0])
            else:
                desc["host"], desc["port"] = owner["host"], owner["port"]
            rep: Dict[str, Any] = {"status": "OK", "protocol": P, "chunks": [desc]}
            if self._auth_token:
                rep["auth_token"] = self._auth_token
            store.send_message(conn, rep, fds=fds)
        finally:
            close_fds(fds)

    def _prune_peers_locked(self, now: float, cap: int = _MAX_LIVE_PEERS) -> None:
        dl = self._dead_timeout
        dead = [k for k, p in self._live_peers.items() if now - p["last_seen"] > dl]
        [self._live_peers.pop(pid, None) for pid in dead]
        while len(self._live_peers) > cap:
            oldest = min(
                self._live_peers, key=lambda pid: self._live_peers[pid]["last_seen"]
            )
            self._live_peers.pop(oldest, None)

    def _is_allowed_peer(self, conn_ip: str, peer_host: str, peer_port: int) -> bool:
        if not peer_host or peer_port <= 0 or not _hosts_match(conn_ip, peer_host):
            return False
        for pass_idx in range(2):
            for h, p in self._configured_peers():
                if p == peer_port and (_hosts_match(conn_ip, h) or h == peer_host):
                    return True
            if pass_idx == 0 and self._redis_uri:
                self._sync_redis_once()
            else:
                break
        return False

    def _record_peer(self, raw_peer: Any) -> None:
        if type(raw_peer) is not dict or not _opt(raw_peer, "peer_id"):
            return
        rp = raw_peer
        ks = ("peer_id", "host", "port", "max_bytes", "used_bytes", "free_bytes")
        p = make_peer(*[rp[k] for k in ks], _opt(rp, "epoch", 0))
        p["last_seen"] = time.monotonic()
        if p["peer_id"] == self.peer_id:
            return
        with self._peers_lock:
            cap = (
                _MAX_LIVE_PEERS
                if p["peer_id"] in self._live_peers
                else _MAX_LIVE_PEERS - 1
            )
            self._prune_peers_locked(p["last_seen"], cap)
            self._live_peers[p["peer_id"]] = p

    def _resolve_remote_chunk(self, req: Dict[str, Any]):
        try:
            cidx = int(req["chunk_index"]) if "chunk_index" in req else -1
        except (TypeError, ValueError):
            return None
        if cidx != 0:
            return None
        p, fk = str(_opt(req, "path", "")), str(_opt(req, "file_key", ""))
        return self._resolve_file(p, fk, True)

    def _handle_tcp(self, conn: socket.socket) -> None:
        with self._conns_lock:
            self._conns.add(conn)
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(DEFAULT_RPC_TIMEOUT_S)
            req, _ = read_tcp_header(conn)
            if not _verify_frame(req, self._auth_token):
                self._reply_tcp(conn, "ERR", sign=False, error="unauthorized")
                return
            op = _opt(req, "op")
            if op == "HEARTBEAT":
                rp = _opt(req, "peer")
                if type(rp) is not dict or not _opt(rp, "peer_id"):
                    self._reply_tcp(conn, "ERR", error="invalid_peer")
                    return
                try:
                    cip = conn.getpeername()[0]
                except OSError:
                    cip = ""
                pid, h, port = str(rp["peer_id"]), str(rp["host"]), int(rp["port"])
                if pid != f"{h}:{port}" or not self._is_allowed_peer(cip, h, port):
                    self._reply_tcp(conn, "ERR", error="peer_not_allowed")
                    return
                self._record_peer(rp)
                self._reply_tcp(conn, "OK", peer=self._self_peer())
            elif op == "GET_RANGE":
                self._send_range(conn, req)
            elif op == "RDMA_CONNECT":
                self._handle_rdma_session(conn, req)
            else:
                self._reply_tcp(conn, "ERR", error=f"unknown op: {op}")
        except Exception as exc:
            logging.debug("TCP error: %s", exc)
        finally:
            with self._conns_lock:
                self._conns.discard(conn)
            conn.close()

    def _match_rails(self, init_req: Dict[str, Any]):
        raw = _opt(init_req, "rails")
        if type(raw) is not list or not raw:
            return [(self._rdma_ctxs[0], init_req)]
        c_rails = raw[: len(self._rdma_ctxs)]
        pairs: List[Optional[Tuple[int, ckpt_rdma.RdmaInfo]]] = [None] * len(c_rails)
        used: Set[int] = set()
        for i, rr in enumerate(c_rails):
            d = str(_opt(rr, "dev", "")) if type(rr) is dict else ""
            if d:
                for si, sc in enumerate(self._rdma_ctxs):
                    if si not in used and sc[1].device_name == d:
                        pairs[i] = sc
                        used.add(si)
                        break
        rem = [sc for si, sc in enumerate(self._rdma_ctxs) if si not in used]
        ri = 0
        for i in range(len(c_rails)):
            if pairs[i] is None:
                pairs[i], ri = rem[ri], ri + 1
        return [(pairs[i], c_rails[i]) for i in range(len(c_rails))]

    def _handle_rdma_session(
        self, conn: socket.socket, init_req: Dict[str, Any]
    ) -> None:
        if not self._rdma_ctxs:
            self._reply_tcp(conn, "FALLBACK_TCP")
            return
        qps, srv_hs, sess_ctxs, held = [], [], [], {}
        try:
            for (s_ptr, s_info), rr in self._match_rails(init_req):
                cr = ckpt_rdma.qp_create(s_ptr, s_info)
                if cr is None:
                    raise OSError("qp_create failed")
                qps.append(cr[0])
                ckpt_rdma.qp_connect(cr[0], rr)
                srv_hs.append(cr[1])
                sess_ctxs.append(s_ptr)
        except Exception:
            _destroy_qps(qps)
            self._reply_tcp(conn, "FALLBACK_TCP")
            return
        try:
            self._reply_tcp(conn, "OK", **srv_hs[0], rails=srv_hs)
            conn.settimeout(max(300.0, DEFAULT_RPC_TIMEOUT_S * 20))
            while not self._stop_ev.is_set():
                try:
                    req, _ = read_tcp_header(conn)
                except (EOFError, OSError, CkptCacheError):
                    break
                if not _verify_frame(req, self._auth_token):
                    self._reply_tcp(conn, "ERR", sign=False, error="unauthorized")
                    break
                op = _opt(req, "op")
                if op == "RDMA_LEASE":
                    res = self._resolve_remote_chunk(req)
                    if res is None:
                        self._reply_tcp(conn, "BYPASS")
                        continue
                    real, mt, sz, fkey, ckey = res
                    info = self.pool.acquire_rdma_lease(ckey, sess_ctxs)
                    if info is None:
                        if not self.pool.fill_from_file(
                            ckey, real, mt, sz, 0, sz, file_key=fkey
                        ):
                            self._reply_tcp(conn, "BYPASS")
                            continue
                        info = self.pool.acquire_rdma_lease(ckey, sess_ctxs)
                        if info is None:
                            self._reply_tcp(conn, "FALLBACK_TCP")
                            continue
                    bi = self.pool.get_block_digests(ckey)
                    if bi is None:
                        self.pool.release_rdma_lease(ckey)
                        self._reply_tcp(conn, "BYPASS")
                        continue
                    held[ckey] = _opt(held, ckey, 0) + 1
                    b64 = base64.b64encode(bi[1]).decode("ascii")
                    kw: Dict[str, Any] = {
                        "chunk_key": ckey,
                        "raddr": info[0],
                        "rkey": info[1][0],
                    }
                    kw["rkeys"], kw["length"] = info[1], info[2]
                    kw["digest_block_bytes"], kw["block_digests"] = bi[0], b64
                    self._reply_tcp(conn, "OK", **kw)
                elif op == "RDMA_RELEASE":
                    ckey = str(req["chunk_key"])
                    if _opt(held, ckey, 0) > 0:
                        held[ckey] -= 1
                        self.pool.release_rdma_lease(ckey)
                    self._reply_tcp(conn, "OK")
                else:
                    self._reply_tcp(conn, "ERR", error=f"unknown op: {op}")
        except Exception as exc:
            logging.warning("RDMA session error: %s", exc)
        finally:
            [
                self.pool.release_rdma_lease(ck)
                for ck, cnt in held.items()
                for _ in range(cnt)
            ]
            _destroy_qps(qps)

    def _send_range(self, conn: socket.socket, req: Dict[str, Any]) -> None:
        res = self._resolve_remote_chunk(req)
        if res is None:
            self._reply_tcp(conn, "BYPASS", payload_len=0)
            return
        real, mt, sz, fkey, ckey = res
        got = self._get_or_fill_fd(ckey, real, mt, sz, fkey, True)
        if got is None:
            self._reply_tcp(conn, "BYPASS", payload_len=0)
            return
        dup_fd, size_b = got
        bi = self.pool.get_block_digests(ckey)
        rel, length = int(_opt(req, "rel_offset", 0)), int(_opt(req, "length", 0))
        try:
            blk, digs = (bi[0], bi[1]) if bi is not None else (0, b"")
            aligned = _align_blocks(rel, length, size_b, blk, digs) if bi else None
            if aligned is None:
                self._reply_tcp(conn, "ERR", error="range_out_of_bounds")
                return
            a0, a1 = aligned
            dslice = digs[(a0 // blk) * 16 : ((a1 + blk - 1) // blk) * 16]
            rem = a1 - a0
            b64 = base64.b64encode(dslice if length > 0 else b"").decode("ascii")
            kw = {"payload_len": rem, "aligned_start": a0}
            kw["digest_block_bytes"], kw["block_digests"] = blk, b64
            self._reply_tcp(conn, "OK", **kw)
            sfd, cur, dl = conn.fileno(), a0, time.monotonic() + DEFAULT_RPC_TIMEOUT_S
            while rem > 0:
                try:
                    sent = os.sendfile(sfd, dup_fd, cur, rem)
                except BlockingIOError:
                    wait = dl - time.monotonic()
                    if wait <= 0:
                        raise TimeoutError("os.sendfile timed out")
                    select.select([], [sfd], [], min(1.0, wait))
                    continue
                if sent <= 0:
                    raise EOFError("os.sendfile returned 0")
                cur, rem = cur + sent, rem - sent
        finally:
            close_fds((dup_fd,))

    def _probe_peers_once(self) -> None:
        peers = self._configured_peers() if self._auth_token else []
        if not peers:
            return
        sd, local = self._self_peer(), {"127.0.0.1", "localhost"}
        tmo = min(0.5, max(CONNECT_TIMEOUT_S, self._hb_interval / 2.0))
        for h, p in peers:
            if p == self.bound_port and (
                h == self._advertise_host
                or (h in local and self._advertise_host in local)
            ):
                continue
            try:
                req = {"op": "HEARTBEAT", "peer": sd}
                resp = _tcp_rpc(h, p, req, tmo, tmo, token=self._auth_token)
                rp = _opt(resp, "peer")
                if _opt(resp, "status") == "OK" and type(rp) is dict:
                    if (
                        _hosts_match(h, str(_opt(rp, "host", "")))
                        and int(_opt(rp, "port", 0)) == p
                    ):
                        self._record_peer(rp)
            except (OSError, CkptCacheError, EOFError, ValueError):
                pass

    def _background_loop(self) -> None:
        last_hb = last_wm = 0.0
        last_st = time.monotonic()
        while not self._stop_ev.is_set():
            now = time.monotonic()
            if self._auth_token and now - last_hb >= self._hb_interval:
                with self._peers_lock:
                    self._prune_peers_locked(now)
                self._sync_redis_once()
                self._probe_peers_once()
                last_hb = time.monotonic()
            if now - last_wm >= 2.0:
                self.pool.evict_to_watermark()
                last_wm = time.monotonic()
            if now - last_st >= _STATS_INTERVAL_S:
                st = self.pool.stats()
                gb = st["mem_used_bytes"] / (1 << 30)
                logging.info(
                    "ckpt_cache stats: %s gb=%.2f peers=%d",
                    st,
                    gb,
                    len(self._active_ring(True)),
                )
                last_st = time.monotonic()
            self._stop_ev.wait(0.2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    p = argparse.ArgumentParser(description="RTP-LLM Host-RAM ckpt_store daemon")
    sub = p.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve")
    for flag, dest, typ, dflt, _ in _OPT_SPECS:
        if flag is not None:
            serve.add_argument(flag, dest=dest, type=typ, default=dflt)
    serve.add_argument("--peers", action="append", default=[])
    [
        sub.add_parser(n).add_argument("--socket", default=DEFAULT_SOCKET)
        for n in ("status", "clear", "stop")
    ]
    args = p.parse_args(argv)
    if args.cmd != "serve":
        cli = CkptCacheClient(args.socket, timeout_s=5.0, allow_rdma=False)
        rep = cli._uds_call({"op": args.cmd.upper()})[0]
        print(rep)
        return 0 if _opt(rep, "status") == "OK" else 1
    am, kw = vars(args), {"peers": args.peers}
    for flag, dest, _, _, sc in _OPT_SPECS:
        if flag is not None:
            v = am[dest]
            kw[dest] = int(max(0.0, v) * sc) if (sc > 1 and v is not None) else v
    daemon = CkptCacheDaemon(**kw)
    signal.signal(signal.SIGTERM, lambda *_: daemon.stop())
    signal.signal(signal.SIGINT, lambda *_: daemon.stop())
    daemon.start()
    try:
        daemon.wait_forever()
    finally:
        daemon.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
