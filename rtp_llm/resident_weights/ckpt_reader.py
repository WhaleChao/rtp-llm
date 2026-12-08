"""ShardReader abstraction, LocalFileSource, and CachedShardSource (Host-RAM cache)."""

import collections
import ctypes
import errno
import json
import logging
import mmap
import os
import struct
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import torch
from rtp_llm.resident_weights import ckpt_rdma
from rtp_llm.resident_weights.ckpt_store import (
    DEFAULT_RPC_TIMEOUT_S,
    DEFAULT_SOCKET,
    DIGEST_BLOCK_BYTES,
    UNAVAILABLE_COOLDOWN_S,
    CkptCacheClient,
    stat_file_identity,
)
from safetensors import safe_open

_BOUNCE_COUNT = 4
_WIN_BYTES = 32 << 20
_MAX_WIN_CACHE = 64
_FB_PREAD_THRESHOLD = 4 << 20
_FB_SPAN_BYTES = 64 << 20
_FB_GAP_BYTES = 4 << 20
_FB_WORKERS = 8
_DIRECT_ALIGN = 4096
_O_DIRECT = os.O_DIRECT if "O_DIRECT" in os.__dict__ else 0o40000
_DIRECT_FALLBACK_ERRNOS = frozenset(
    {
        errno.EINVAL,
        errno.EOPNOTSUPP,
        errno.EPERM,
        errno.ENOTSUP,
        errno.ENOSYS,
        errno.ENXIO,
        errno.EFAULT,
    }
)
_FADVISE_OK = (
    "posix_fadvise" in os.__dict__ and "POSIX_FADV_DONTNEED" in os.__dict__
)
_LIBC_PREAD = None
_PAIR = (
    "F64:float64 F32:float32 F16:float16 BF16:bfloat16 I64:int64 I32:int32"
    " I16:int16 I8:int8 U64:uint64 U32:uint32 U16:uint16 U8:uint8 BOOL:bool"
    " F8_E4M3:float8_e4m3fn F8_E5M2:float8_e5m2 F8_E8M0:float8_e8m0fnu"
)
_DT = {
    k: vars(torch)[v]
    for kv in _PAIR.split()
    for k, v in [kv.split(":")]
    if v in vars(torch)
}
_u8 = lambda t: (t.reshape(1) if t.dim() == 0 else t).view(torch.uint8).reshape(-1)
_noop = lambda *_a, **_kw: None


def create_shard_reader(
    ckpt_cache_config=None,
    *,
    socket_name=None,
    timeout_s=DEFAULT_RPC_TIMEOUT_S,
    unavailable_cooldown_s=UNAVAILABLE_COOLDOWN_S,
):
    """Create a ShardReader from explicit config or CKPT_CACHE_SOCKET default."""
    if socket_name is not None:
        sock = socket_name.strip()
    elif ckpt_cache_config is not None:
        sock = (ckpt_cache_config.socket or "").strip()
    elif "CKPT_CACHE_SOCKET" in os.environ:
        sock = os.environ["CKPT_CACHE_SOCKET"].strip()
    else:
        sock = DEFAULT_SOCKET
    if not sock:
        return LocalFileSource()
    tmo, cd = max(0.2, float(timeout_s)), max(0.0, float(unavailable_cooldown_s))
    return CachedShardSource(CkptCacheClient(sock, tmo, unavailable_cooldown_s=cd))


def _resolve_st_dtype(name):
    if name not in _DT:
        raise ValueError(f"unsupported safetensors dtype: {name!r}")
    return _DT[name]


def _contiguous_dim0_slice(shape, dt, tensor_slice):
    """Return ``(byte_off_delta, sub_nbytes, sub_shape)`` for contiguous dim0 slices, else ``None``."""
    if not shape:
        return None
    if type(tensor_slice) is slice:
        s0 = tensor_slice
    elif type(tensor_slice) is tuple and 1 <= len(tensor_slice) <= len(shape):
        s0 = tensor_slice[0]
        if type(s0) is not slice:
            return None
        for rest in tensor_slice[1:]:
            if not (
                type(rest) is slice
                and rest.start is None
                and rest.stop is None
                and rest.step is None
            ):
                return None
    else:
        return None
    if s0.step not in (None, 1):
        return None
    dim0 = int(shape[0])
    start, stop, _ = s0.indices(dim0)
    sub_dim0 = max(0, stop - start)
    sub_shape = [sub_dim0] + [int(d) for d in shape[1:]]
    row_elems = 1
    for d in shape[1:]:
        row_elems *= int(d)
    row_bytes = row_elems * dt.itemsize
    return start * row_bytes, sub_dim0 * row_bytes, sub_shape


def parse_safetensors_header(raw):
    hlen = struct.unpack("<Q", raw[:8])[0] if len(raw) >= 8 else 0
    if not hlen or len(raw) < 8 + hlen:
        raise ValueError("invalid safetensors header")
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    if type(hdr) is not dict:
        raise ValueError("safetensors header must be a JSON object")
    return 8 + hlen, hdr


def _get_libc_pread():
    global _LIBC_PREAD
    if _LIBC_PREAD is None:
        lib = ctypes.CDLL("libc.so.6", use_errno=True)
        lib.pread.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_longlong,
        ]
        lib.pread.restype = ctypes.c_ssize_t
        _LIBC_PREAD = lib.pread
    return _LIBC_PREAD


def _drop_range_cache(fd, off, length):
    if not _FADVISE_OK or length <= 0:
        return
    try:
        os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def _aligned_span(off, length, align=_DIRECT_ALIGN):
    start = off & ~(align - 1)
    lead = off - start
    return start, lead, ((lead + length + align - 1) // align) * align


def _pread_exact(fd, ptr, length, offset):
    pread = _get_libc_pread()
    got = 0
    while got < length:
        n = pread(fd, ptr + got, length - got, offset + got)
        if n == 0:
            break
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        got += int(n)
    return got


def _open_direct_or_buffered(path):
    try:
        return os.open(path, os.O_RDONLY | _O_DIRECT), True
    except OSError as exc:
        if exc.errno not in _DIRECT_FALLBACK_ERRNOS:
            raise
        return os.open(path, os.O_RDONLY), False


def _pread_subspan_buffered(
    fd, path, dst_ptr, aligned_start, sub_off, req_start, req_end, span_end
):
    req_len = req_end - req_start
    got = _pread_exact(fd, dst_ptr + req_start, req_len, aligned_start + req_start)
    if got < req_len:
        raise EOFError(
            f"unexpected EOF in {path} at offset {aligned_start + req_start + got}"
        )
    _drop_range_cache(fd, aligned_start + sub_off, span_end - sub_off)


def _pread_span_parallel(
    pool, fd, direct, path, dst_ptr, file_off, length, workers=_FB_WORKERS
):
    """Read ``length`` bytes from ``file_off`` into aligned ``dst_ptr + lead``."""
    if length <= 0:
        return 0, direct
    aligned_start, lead, total_aligned = _aligned_span(file_off, length, _DIRECT_ALIGN)
    w = max(1, min(workers, total_aligned // (4 << 20) or 1))
    per = ((-(-total_aligned // w) + _DIRECT_ALIGN - 1) // _DIRECT_ALIGN) * _DIRECT_ALIGN
    spans = []
    cur = 0
    while cur < total_aligned:
        span_end = min(cur + per, total_aligned)
        req_start = max(lead, cur)
        req_end = min(lead + length, span_end)
        if req_end > req_start:
            spans.append((cur, req_start, req_end, span_end))
        cur = span_end

    def _run_sub(sub_off, req_start, req_end, span_end):
        if direct:
            sub_len = span_end - sub_off
            try:
                got = _pread_exact(
                    fd, dst_ptr + sub_off, sub_len, aligned_start + sub_off
                )
                if got < req_end - sub_off:
                    raise EOFError(
                        f"unexpected EOF in {path} at offset {aligned_start + sub_off + got}"
                    )
                return True
            except OSError as exc:
                if exc.errno not in _DIRECT_FALLBACK_ERRNOS:
                    raise
            fb_fd = os.open(path, os.O_RDONLY)
            try:
                _pread_subspan_buffered(
                    fb_fd, path, dst_ptr, aligned_start, sub_off, req_start, req_end, span_end
                )
            finally:
                os.close(fb_fd)
            return False
        _pread_subspan_buffered(
            fd, path, dst_ptr, aligned_start, sub_off, req_start, req_end, span_end
        )
        return False

    if len(spans) == 1 or pool is None:
        return lead, all(_run_sub(*sp) for sp in spans)
    return lead, all(pool.map(lambda sp: _run_sub(*sp), spans))


def _read_local_header(path):
    with open(path, "rb") as raw_f:
        pfx = raw_f.read(8)
        hlen = struct.unpack("<Q", pfx)[0] if len(pfx) == 8 else 0
        if not hlen or hlen > (64 << 20):
            raise ValueError("invalid safetensors header size")
        raw = pfx + raw_f.read(hlen)
    return parse_safetensors_header(raw)


def _plan_shard_targets(hdr, base_off, filt, stacked, skip=None):
    its = ((k, v) for k, v in hdr.items() if k != "__metadata__")
    tgs = []
    for k, m in sorted(its, key=lambda kv: int(kv[1]["data_offsets"][0])):
        dt, shp = _resolve_st_dtype(m["dtype"]), [int(d) for d in m["shape"]]
        b, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
        if k in stacked and shp and shp[0] > 0:
            eb = (e - b) // shp[0]
            raw = (
                (stacked[k].format(expert_id=i), base_off + b + i * eb, eb, shp[1:])
                for i in range(shp[0])
            )
        else:
            raw = () if k in stacked else ((k, base_off + b, e - b, shp),)
        [
            tgs.append((nm, off, sz, dt, oshp))
            for nm, off, sz, oshp in raw
            if (skip is None or nm not in skip) and (filt is None or filt(nm))
        ]
    return tgs


class LocalFileSource:
    """Default no-op ShardReader; empty socket disables cache lookup."""

    is_cache_backed = staticmethod(lambda: False)
    get_header = load_tensor = load_file_tensors = iter_safetensors = _noop
    close_file = close_all = _noop


class _StreamPool:
    """Reusable pinned bounce buffers (with optional multi-NIC RDMA MRs) + CUDA events."""

    def __init__(self, device, ctx_ptrs=()):
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        ptrs = (
            [ctx_ptrs]
            if (type(ctx_ptrs) is int and ctx_ptrs)
            else [int(p) for p in (ctx_ptrs or ()) if p]
        )
        b_bytes = (64 << 20) if self.is_cuda else (32 << 20)
        cnt = _BOUNCE_COUNT if self.is_cuda else 1
        self.bufs = [
            torch.empty(b_bytes, dtype=torch.uint8, pin_memory=self.is_cuda)
            for _ in range(cnt)
        ]
        self.mvs = [memoryview(b.numpy()) for b in self.bufs]
        self.evs = [torch.cuda.Event() if self.is_cuda else None for _ in range(cnt)]
        self._mr_ptrs, self._lkey_maps = [], [{} for _ in range(cnt)]
        for cp in ptrs:
            tmp = []
            for b in self.bufs:
                mp, lk, _rk, _e = ckpt_rdma.reg_mr(cp, b.data_ptr(), b_bytes, lw=True)
                if not mp:
                    [ckpt_rdma.dereg_mr(m) for m, _ in tmp]
                    tmp = []
                    break
                tmp.append((mp, lk))
            for bi, (mp, lk) in enumerate(tmp):
                self._mr_ptrs.append(mp)
                self._lkey_maps[bi][cp] = lk
        self._idx, self._dirty = -1, False

    has_rdma = property(lambda s: bool(s._lkey_maps) and bool(s._lkey_maps[0]))
    acquire = lambda s: s.mvs[s._next()]
    slot_mv = lambda s, i: s.mvs[i]
    slot_mr = lambda s, i: (s.bufs[i].data_ptr(), s._lkey_maps[i], s.mvs[i])
    acquire_mr = lambda s: s.slot_mr(s._next())

    def _next(self):
        self._idx = (self._idx + 1) % len(self.bufs)
        if self.evs[self._idx] is not None:
            self.evs[self._idx].synchronize()
        return self._idx

    def mark_slot(self, slot):
        if self.is_cuda:
            self._dirty = True
            self.evs[slot].record()

    def copy_from_slot(self, slot, dst, bo, n):
        dst.copy_(self.bufs[slot][bo : bo + n], non_blocking=self.is_cuda)

    def sync_all(self):
        if self.is_cuda and self._dirty:
            torch.cuda.current_stream(self.device).synchronize()
            self._dirty = False

    def close(self):
        [ckpt_rdma.dereg_mr(mp) for mp in self._mr_ptrs]
        self._mr_ptrs.clear()
        [m.clear() for m in self._lkey_maps]


def _close_shard(entry, client=None):
    if client is not None:
        client.release_shard_leases(entry[0])
    for mm in entry[3].values():
        try:
            mm.close()
        except (OSError, BufferError):
            pass
    entry[3].clear()
    entry[0].close()


class CachedShardSource(LocalFileSource):
    """Fail-open ShardReader backed by memfds, 1-sided RDMA Read, and TCP fallback."""

    def __init__(self, client):
        self._client, self._lock, self._open = client, threading.Lock(), {}
        self._win_cache, self._win_inflight = collections.OrderedDict(), {}
        self._rdma_sp_lock, self._cpu_sp = threading.Lock(), None
        self._tls = threading.local()
        self._direct_lock = threading.Lock()
        self._direct_stats = self._empty_direct_stats()

    is_cache_backed = staticmethod(lambda: True)

    @staticmethod
    def _empty_direct_stats():
        return {
            "calls": 0,
            "local": 0,
            "rdma": 0,
            "tcp": 0,
            "tmo": 0,
            "bypass": 0,
            "unavail": 0,
            "bytes": 0,
            "elapsed_s": 0.0,
        }

    def _record_direct(self, kind, nbytes=0, elapsed=0.0):
        with self._direct_lock:
            st = self._direct_stats
            st["calls"] += 1
            if kind in st:
                st[kind] += 1
            st["bytes"] += nbytes
            st["elapsed_s"] += elapsed

    def _rdma_skip_tcp(self):
        try:
            return self._client.last_rdma_status() in ("timeout", "bypass", "cooldown")
        except AttributeError:
            return False

    def _lookup_miss_bucket(self):
        try:
            st = self._client.last_lookup_status()
        except AttributeError:
            return "bypass"
        if st == "timeout":
            return "tmo"
        if st == "unavail":
            return "unavail"
        return "bypass"

    def _evict_chunk_windows_locked(self, entry):
        cks = {ch.chunk_key for ch in entry[0].chunks}
        for wk in [k for k in self._win_cache if k[0] in cks]:
            self._win_cache.pop(wk, None)

    def _open_shard(self, path):
        key, ident = os.path.abspath(path), stat_file_identity(path)
        if ident is None:
            return None
        _r, mt, sz = ident
        with self._lock:
            cur = self._open[key] if key in self._open else None
            if cur is not None and (cur[0].mtime_ns, cur[0].size_bytes) == (mt, sz):
                return cur
            if cur is not None:
                old = self._open.pop(key)
                self._evict_chunk_windows_locked(old)
                _close_shard(old)
            tl0 = time.monotonic()
            plan = self._client.lookup_shard(path)
            lookup_s = time.monotonic() - tl0
            if plan is None:
                self._tls.lookup_s = lookup_s
                self._tls.hdr_s = 0.0
                return None
            th0 = time.monotonic()
            try:
                db, hdr = self._load_header(plan)
            except Exception:
                self._tls.lookup_s = lookup_s
                self._tls.hdr_s = time.monotonic() - th0
                plan.close()
                return None
            self._tls.lookup_s = lookup_s
            self._tls.hdr_s = time.monotonic() - th0
            self._open[key] = [plan, db, hdr, {}]
            return self._open[key]

    @staticmethod
    def _load_header(plan):
        c0, raw = plan.chunks[0] if plan.chunks else None, None
        if c0 is not None and c0.is_local and c0.length >= 8:
            with mmap.mmap(c0.fd, c0.length, mmap.MAP_SHARED, mmap.PROT_READ) as mm:
                hlen = struct.unpack("<Q", mm[:8])[0]
                raw = bytes(mm[: 8 + hlen]) if 8 + hlen <= c0.length else None
        if raw is None:
            with open(plan.path, "rb") as f:
                pfx = f.read(8)
                hlen = struct.unpack("<Q", pfx)[0] if len(pfx) == 8 else 0
                raw = (pfx + f.read(hlen)) if hlen else b""
        return parse_safetensors_header(raw)

    def close_file(self, file_path):
        with self._lock:
            entry = self._open.pop(os.path.abspath(file_path), None)
            if entry is not None:
                self._evict_chunk_windows_locked(entry)
        if entry is not None:
            _close_shard(entry, self._client)

    def close_all(self):
        with self._direct_lock:
            ds = dict(self._direct_stats)
            self._direct_stats = self._empty_direct_stats()
        if ds["calls"] > 0:
            hits = ds["local"] + ds["rdma"] + ds["tcp"]
            misses = ds["tmo"] + ds["bypass"] + ds["unavail"]
            logging.info(
                "ckpt_cache direct summary: calls=%d hits=%d (local=%d rdma=%d tcp=%d) misses=%d[tmo=%d,bypass=%d,unavail=%d] bytes=%.2fGiB elapsed=%.2fs",
                ds["calls"],
                hits,
                ds["local"],
                ds["rdma"],
                ds["tcp"],
                misses,
                ds["tmo"],
                ds["bypass"],
                ds["unavail"],
                ds["bytes"] / (1 << 30),
                ds["elapsed_s"],
            )
        with self._lock:
            entries = list(self._open.values())
            self._open.clear()
            self._win_cache.clear()
        [_close_shard(e, self._client) for e in entries]
        with self._rdma_sp_lock:
            sp, self._cpu_sp = self._cpu_sp, None
        if sp is not None:
            sp.close()
        self._client.close()

    def _fetch_remote_window(self, o, c, wi):
        wk = (c.chunk_key, wi)
        with self._lock:
            hit = self._win_cache[wk] if wk in self._win_cache else None
            if hit is not None:
                self._win_cache.move_to_end(wk)
                return hit
            st = self._win_inflight[wk] if wk in self._win_inflight else None
            if st is None:
                st = [threading.Event(), None]
                self._win_inflight[wk] = st
                leader = True
            else:
                leader = False
        if not leader:
            st[0].wait()
            return st[1]
        ok, buf, src = False, None, "tcp"
        try:
            w0 = wi * _WIN_BYTES
            wlen = min(_WIN_BYTES, c.length - w0)
            if wlen > 0:
                buf = torch.empty(wlen, dtype=torch.uint8)
                if self._client.rdma_context_ptrs():
                    with self._rdma_sp_lock:
                        if self._cpu_sp is None:
                            self._cpu_sp = _StreamPool(
                                "cpu", self._client.rdma_context_ptrs()
                            )
                        if self._cpu_sp.has_rdma:
                            ok = self._client.read_remote_range_rdma(
                                c,
                                o[0],
                                w0,
                                wlen,
                                lambda: self._cpu_sp.slot_mr(0),
                                _noop,
                            )
                            if ok:
                                src = "rdma"
                                buf.copy_(self._cpu_sp.bufs[0][:wlen])
                if not ok and not self._rdma_skip_tcp():
                    mv = memoryview(buf.numpy())
                    try:
                        ok = self._client.stream_remote_range(
                            c, o[0], w0, wlen, lambda: mv, _noop
                        )
                    finally:
                        mv.release()
                    if ok:
                        src = "tcp"
            self._tls.win_src = src
        finally:
            with self._lock:
                if ok and buf is not None:
                    self._win_cache[wk] = buf
                    self._win_cache.move_to_end(wk)
                    while len(self._win_cache) > _MAX_WIN_CACHE:
                        self._win_cache.popitem(last=False)
                self._win_inflight.pop(wk, None)
                st[1] = buf if ok else None
                st[0].set()
        return buf if ok else None

    def get_header(self, path):
        try:
            o = self._open_shard(path)
            return o[2] if o is not None else None
        except Exception:
            return None

    def _read_tensor(self, o, off, nbytes, shape, dt, dev, sp=None, metrics=None):
        rt0 = time.monotonic()
        out = torch.empty(shape, dtype=dt, device=dev)
        if nbytes == 0:
            if metrics is not None:
                src = "local" if (o[0].chunks and o[0].chunks[0].is_local) else "rdma"
                metrics["src"] = src
                metrics["elapsed"] = time.monotonic() - rt0
            return out
        chunks = o[0].chunks
        if len(chunks) != 1:
            return None
        c = chunks[0]
        rel = off - c.offset
        if rel < 0 or rel + nbytes > c.length:
            return None
        dst = _u8(out)
        if c.is_local:
            if c.fd not in o[3]:
                o[3][c.fd] = mmap.mmap(c.fd, c.length, mmap.MAP_SHARED, mmap.PROT_READ)
            mv = memoryview(o[3][c.fd])
            sub, src = mv[rel : rel + nbytes], None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    src = torch.frombuffer(sub, dtype=torch.uint8, count=nbytes)
                dst.copy_(src)
            finally:
                del src
                sub.release()
                mv.release()
            if metrics is not None:
                metrics["src"] = "local"
                metrics["elapsed"] = time.monotonic() - rt0
            return out
        if sp is None and torch.device(dev).type == "cpu" and nbytes <= _WIN_BYTES * 2:
            pos, end, wr = rel, rel + nbytes, 0
            while pos < end:
                wi = pos // _WIN_BYTES
                win = self._fetch_remote_window(o, c, wi)
                if win is None:
                    return None
                woff = pos - wi * _WIN_BYTES
                take = min(len(win) - woff, end - pos)
                dst[wr : wr + take].copy_(win[woff : woff + take])
                pos, wr = pos + take, wr + take
            if metrics is not None:
                try:
                    win_src = str(self._tls.win_src)
                except AttributeError:
                    win_src = "rdma" if self._client.rdma_context_ptrs() else "tcp"
                metrics["src"] = win_src
                metrics["elapsed"] = time.monotonic() - rt0
            return out
        pool = sp or _StreamPool(dev, self._client.rdma_context_ptrs())

        def cb(bo, wr, n):
            pool.copy_from_slot(pool._idx, dst[wr : wr + n], bo, n)
            pool.mark_slot(pool._idx)

        try:
            rd_rdma = self._client.read_remote_range_rdma
            ok = pool.has_rdma and rd_rdma(c, o[0], rel, nbytes, pool.acquire_mr, cb)
            src_used = "rdma"
            if not ok and not self._rdma_skip_tcp():
                src_used = "tcp"
                ok = self._client.stream_remote_range(
                    c, o[0], rel, nbytes, pool.acquire, cb
                )
            if ok and sp is None:
                pool.sync_all()
            if ok and metrics is not None:
                metrics["src"] = src_used
                metrics["elapsed"] = time.monotonic() - rt0
            return out if ok else None
        finally:
            if sp is None:
                pool.close()

    def load_tensor(self, path, name, dt_out, copy_out=False, tensor_slice=None):
        dt0 = time.monotonic()
        try:
            o = self._open_shard(path)
            if o is None or name not in o[2]:
                if o is None:
                    self._record_direct(
                        self._lookup_miss_bucket(), 0, time.monotonic() - dt0
                    )
                return None
            m = o[2][name]
            dt, shape = _resolve_st_dtype(m["dtype"]), [int(d) for d in m["shape"]]
            b, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
            contig = (
                _contiguous_dim0_slice(shape, dt, tensor_slice)
                if tensor_slice is not None
                else None
            )
            rm = {}
            if contig is not None:
                delta_b, sub_nbytes, sub_shape = contig
                if sub_nbytes == 0:
                    out = torch.empty(sub_shape, dtype=dt)
                    src_used = (
                        "local" if (o[0].chunks and o[0].chunks[0].is_local) else "rdma"
                    )
                    self._record_direct(src_used, 0, time.monotonic() - dt0)
                else:
                    out = self._read_tensor(
                        o, o[1] + b + delta_b, sub_nbytes, sub_shape, dt, "cpu", metrics=rm
                    )
                    if out is None:
                        self._record_direct("bypass", 0, time.monotonic() - dt0)
                        return None
                    self._record_direct(
                        rm["src"] if "src" in rm else "tcp",
                        sub_nbytes,
                        time.monotonic() - dt0,
                    )
            else:
                out = self._read_tensor(o, o[1] + b, e - b, shape, dt, "cpu", metrics=rm)
                if out is None:
                    self._record_direct("bypass", 0, time.monotonic() - dt0)
                    return None
                self._record_direct(
                    rm["src"] if "src" in rm else "tcp", e - b, time.monotonic() - dt0
                )
                if tensor_slice is not None:
                    out = out[tensor_slice].clone()
            if dt_out is not None and dt_out != dt:
                return out.to(dt_out)
            return out.clone() if copy_out else out
        except Exception as exc:
            self._record_direct("bypass", 0, time.monotonic() - dt0)
            logging.warning("ckpt_cache load fallback (%s:%s): %s", path, name, exc)
            return None

    def _iter_shard(self, o, dev, sp, filt, stacked, metrics=None):
        tgs = _plan_shard_targets(o[2], o[1], filt, stacked)
        c = o[0].chunks[0] if len(o[0].chunks) == 1 else None
        wcap, blk, idx = len(sp.bufs[0]), DIGEST_BLOCK_BYTES, 0
        srcs, shard_bytes, shard_tens, local_s, rdma_s, tcp_s = (
            set(),
            0,
            0,
            0.0,
            0.0,
            0.0,
        )
        try:
            while idx < len(tgs):
                off0, sz0 = tgs[idx][1], tgs[idx][2]
                if c is not None and not c.is_local and sz0 > 0:
                    r0 = off0 - c.offset
                    a0, a1 = (r0 // blk) * blk, min(
                        c.length, ((r0 + sz0 + blk - 1) // blk) * blk
                    )
                    if 0 <= r0 and a1 - a0 <= wcap:
                        ce, ei = r0 + sz0, idx + 1
                        while ei < len(tgs):
                            no, ns = tgs[ei][1], tgs[ei][2]
                            nr = no - c.offset
                            na1 = min(c.length, ((nr + ns + blk - 1) // blk) * blk)
                            if ns > 0 and (
                                nr < a0 or nr - ce > (4 << 20) or na1 - a0 > wcap
                            ):
                                break
                            if ns > 0:
                                a1, ce = max(a1, na1), max(ce, nr + ns)
                            ei += 1
                        slot = sp._next()
                        tr0 = time.monotonic()
                        ok = sp.has_rdma and self._client.read_remote_range_rdma(
                            c, o[0], a0, a1 - a0, lambda: sp.slot_mr(slot), _noop
                        )
                        if ok:
                            rdma_s += time.monotonic() - tr0
                            srcs.add("rdma")
                        elif not self._rdma_skip_tcp():
                            if sp.has_rdma:
                                rdma_s += time.monotonic() - tr0
                            tt0 = time.monotonic()
                            ok = self._client.stream_remote_range(
                                c, o[0], a0, a1 - a0, lambda: sp.slot_mv(slot), _noop
                            )
                            tcp_s += time.monotonic() - tt0
                            if ok:
                                srcs.add("tcp")
                        else:
                            rdma_s += time.monotonic() - tr0
                        if ok:
                            try:
                                for nm, off, sz, dt, oshp in tgs[idx:ei]:
                                    out = torch.empty(oshp, dtype=dt, device=dev)
                                    if sz > 0:
                                        sp.copy_from_slot(
                                            slot, _u8(out), (off - c.offset) - a0, sz
                                        )
                                    shard_bytes += sz
                                    shard_tens += 1
                                    yield nm, out
                            finally:
                                sp.mark_slot(slot)
                            idx = ei
                            continue
                        try:
                            status = self._client.last_rdma_status()
                        except AttributeError:
                            status = ""
                        raise RuntimeError(
                            f"remote coalesced read failed ({status or 'tcp_fail'}) for {tgs[idx][0]}"
                        )
                nm, off, sz, dt, oshp = tgs[idx]
                rm = {}
                out = self._read_tensor(o, off, sz, oshp, dt, dev, sp, metrics=rm)
                if out is None:
                    raise RuntimeError(f"range read failed for {nm}")
                src_used = rm["src"] if "src" in rm else "local"
                el = rm["elapsed"] if "elapsed" in rm else 0.0
                srcs.add(src_used)
                if src_used == "local":
                    local_s += el
                elif src_used == "rdma":
                    rdma_s += el
                else:
                    tcp_s += el
                shard_bytes += sz
                shard_tens += 1
                yield nm, out
                idx += 1
        finally:
            if metrics is not None:
                metrics["srcs"] = srcs
                metrics["bytes"] = shard_bytes
                metrics["tensors"] = shard_tens
                metrics["local_s"] = local_s
                metrics["rdma_s"] = rdma_s
                metrics["tcp_s"] = tcp_s
                metrics["empty"] = len(tgs) == 0

    def load_file_tensors(self, path, device):
        dt0 = time.monotonic()
        try:
            o = self._open_shard(path)
            if o is None:
                self._record_direct(
                    self._lookup_miss_bucket(), 0, time.monotonic() - dt0
                )
                return None
            sp = _StreamPool(device, self._client.rdma_context_ptrs())
            sm = {}
            try:
                res = dict(self._iter_shard(o, device, sp, None, {}, metrics=sm))
                srcs = sm["srcs"] if "srcs" in sm else set()
                kind = (
                    "rdma"
                    if "rdma" in srcs
                    else ("tcp" if "tcp" in srcs else "local")
                )
                self._record_direct(
                    kind,
                    sm["bytes"] if "bytes" in sm else 0,
                    time.monotonic() - dt0,
                )
                return res
            finally:
                sp.sync_all()
                sp.close()
        except Exception as exc:
            self._record_direct("bypass", 0, time.monotonic() - dt0)
            logging.warning("ckpt_cache load_file_tensors fail (%s): %s", path, exc)
            return None

    def iter_safetensors(
        self, files, device, local_copyout_filter=None, stacked_key_config=None
    ):
        dev, stacked, filt, file_list = (
            torch.device(device),
            stacked_key_config or {},
            local_copyout_filter,
            list(files),
        )
        stats = {
            "files_total": len(file_list),
            "local": 0,
            "rdma": 0,
            "tcp": 0,
            "fallback": 0,
            "fb_cd": 0,
            "miss_tmo": 0,
            "miss_bypass": 0,
            "miss_unavail": 0,
            "empty": 0,
            "tensors": 0,
            "b_local": 0,
            "b_rdma": 0,
            "b_tcp": 0,
            "b_fb": 0,
            "lookup_s": 0.0,
            "hdr_s": 0.0,
            "local_s": 0.0,
            "rdma_s": 0.0,
            "tcp_s": 0.0,
            "fb_s": 0.0,
            "slowest": [],
        }
        fb_state = [None, None, None]

        def _fb_io():
            if fb_state[0] is None:
                fb_state[0] = ThreadPoolExecutor(_FB_WORKERS, thread_name_prefix="ckpt_fb_io")
                mm = mmap.mmap(-1, _FB_SPAN_BYTES + 2 * _DIRECT_ALIGN)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    buf = torch.frombuffer(mm, dtype=torch.uint8)
                assert buf.data_ptr() % _DIRECT_ALIGN == 0
                fb_state[1], fb_state[2] = mm, buf
            return fb_state[0], fb_state[2]

        def _record_slow(path, source, elapsed_s, nbytes, ntensors):
            bn = os.path.basename(path)
            if elapsed_s > 30.0:
                logging.warning(
                    "ckpt_cache slow shard=%s source=%s elapsed=%.1fs size=%.1fMiB tensors=%d",
                    bn,
                    source,
                    elapsed_s,
                    nbytes / (1 << 20),
                    ntensors,
                )
            stats["slowest"].append((elapsed_s, bn, source, nbytes / (1 << 20)))
            stats["slowest"].sort(key=lambda x: x[0], reverse=True)
            if len(stats["slowest"]) > 3:
                del stats["slowest"][3:]

        def _fallback_pread(path, tgs, yielded, fb_tot):
            pool, fb_buf = _fb_io()
            fb_ptr, fd, direct = fb_buf.data_ptr(), -1, False
            all_direct, idx = True, 0
            fd, direct = _open_direct_or_buffered(path)
            all_direct = direct
            try:
                while idx < len(tgs):
                    nm0, off0, sz0, dt0, oshp0 = tgs[idx]
                    if nm0 in yielded:
                        idx += 1
                        continue
                    if sz0 == 0:
                        fb_tot[1] += 1
                        yielded.add(nm0)
                        yield nm0, torch.empty(oshp0, dtype=dt0, device=dev)
                        idx += 1
                        continue
                    if sz0 > _FB_SPAN_BYTES:
                        out = torch.empty(oshp0, dtype=dt0, device=dev)
                        dst, pos = _u8(out), 0
                        while pos < sz0:
                            take = min(_FB_SPAN_BYTES, sz0 - pos)
                            lead, used_d = _pread_span_parallel(
                                pool, fd, direct, path, fb_ptr, off0 + pos, take
                            )
                            all_direct = all_direct and used_d
                            dst[pos : pos + take].copy_(fb_buf[lead : lead + take])
                            pos += take
                        fb_tot[0] += sz0
                        fb_tot[1] += 1
                        yielded.add(nm0)
                        yield nm0, out
                        idx += 1
                        continue
                    span_end, ei = off0 + sz0, idx + 1
                    while ei < len(tgs):
                        _nm, no, ns, _dt, _shp = tgs[ei]
                        if ns == 0:
                            ei += 1
                            continue
                        if no < off0 or no - span_end > _FB_GAP_BYTES or (no + ns) - off0 > _FB_SPAN_BYTES:
                            break
                        span_end = max(span_end, no + ns)
                        ei += 1
                    lead, used_d = _pread_span_parallel(
                        pool, fd, direct, path, fb_ptr, off0, span_end - off0
                    )
                    all_direct = all_direct and used_d
                    for nm, off, sz, dt, oshp in tgs[idx:ei]:
                        if nm in yielded:
                            continue
                        out = torch.empty(oshp, dtype=dt, device=dev)
                        if sz > 0:
                            rel_off = lead + (off - off0)
                            _u8(out).copy_(fb_buf[rel_off : rel_off + sz])
                        fb_tot[0] += sz
                        fb_tot[1] += 1
                        yielded.add(nm)
                        yield nm, out
                    idx = ei
            finally:
                if fd >= 0:
                    os.close(fd)
            return "fallback_pread(direct)" if all_direct else "fallback_pread(buf)"

        def _fallback(path, yielded, hdr_info=None):
            fb0, fb_tot, fb_src = time.monotonic(), [0, 0], "fallback"
            tgs, keys = None, None
            if hdr_info is None:
                try:
                    hdr_info = _read_local_header(path)
                except Exception:
                    hdr_info = None
            if hdr_info is not None:
                data_base, hdr = hdr_info
                tgs = _plan_shard_targets(hdr, data_base, filt, stacked, skip=yielded)
                if not tgs:
                    return
                total_sz = sum(t[2] for t in tgs)
                if total_sz >= _FB_PREAD_THRESHOLD:
                    try:
                        fb_src = yield from _fallback_pread(path, tgs, yielded, fb_tot)
                        el = time.monotonic() - fb0
                        stats["fallback"] += 1
                        stats["b_fb"] += fb_tot[0]
                        stats["fb_s"] += el
                        stats["tensors"] += fb_tot[1]
                        _record_slow(path, fb_src, el, fb_tot[0], fb_tot[1])
                        return
                    except (OSError, EOFError, ValueError) as exc:
                        logging.warning(
                            "ckpt_cache fallback_pread err (%s), falling back to safe_open: %s",
                            os.path.basename(path),
                            exc,
                        )
                keys = [
                    k
                    for k, _ in sorted(
                        ((k, v) for k, v in hdr.items() if k != "__metadata__"),
                        key=lambda kv: int(kv[1]["data_offsets"][0]),
                    )
                ]
            with safe_open(path, framework="pt", device="cpu") as f:
                if keys is None:
                    keys = list(f.keys())
                for k in keys:
                    if k in stacked:
                        sl = f.get_slice(k)
                        for i in range(sl.get_shape()[0]):
                            nm = stacked[k].format(expert_id=i)
                            if nm not in yielded and (filt is None or filt(nm)):
                                t = sl[i].to(dev)
                                fb_tot[0] += t.numel() * t.element_size()
                                fb_tot[1] += 1
                                yielded.add(nm)
                                yield nm, t
                    elif k not in yielded and (filt is None or filt(k)):
                        t = f.get_tensor(k).to(dev)
                        fb_tot[0] += t.numel() * t.element_size()
                        fb_tot[1] += 1
                        yielded.add(k)
                        yield k, t
            el = time.monotonic() - fb0
            stats["fallback"] += 1
            stats["b_fb"] += fb_tot[0]
            stats["fb_s"] += el
            stats["tensors"] += fb_tot[1]
            _record_slow(path, fb_src, el, fb_tot[0], fb_tot[1])

        def _it():
            sp = None
            it0 = time.monotonic()
            try:
                for path in file_list:
                    yielded = set()
                    t_open = time.monotonic()
                    o = self._open_shard(path)
                    try:
                        l_s = float(self._tls.lookup_s)
                        h_s = float(self._tls.hdr_s)
                    except AttributeError:
                        l_s, h_s = time.monotonic() - t_open, 0.0
                    stats["lookup_s"] += l_s
                    stats["hdr_s"] += h_s
                    if o is None:
                        mb = self._lookup_miss_bucket()
                        stats[f"miss_{mb}"] += 1
                        yield from _fallback(path, yielded)
                        continue
                    sp, failed, hdr_info = (
                        sp or _StreamPool(dev, self._client.rdma_context_ptrs()),
                        False,
                        (o[1], o[2]),
                    )
                    sm = {}
                    sh0 = time.monotonic()
                    try:
                        for nm, t in self._iter_shard(
                            o, dev, sp, filt, stacked, metrics=sm
                        ):
                            yielded.add(nm)
                            yield nm, t
                    except Exception as exc:
                        logging.warning(
                            "ckpt_cache iter fallback on %s (elapsed=%.2fs): %s",
                            path,
                            time.monotonic() - sh0,
                            exc,
                        )
                        failed = True
                    finally:
                        sp.sync_all()
                        self.close_file(path)
                    sh_el = time.monotonic() - sh0
                    sh_b = sm["bytes"] if "bytes" in sm else 0
                    sh_t = sm["tensors"] if "tensors" in sm else 0
                    srcs = sm["srcs"] if "srcs" in sm else set()
                    stats["local_s"] += sm["local_s"] if "local_s" in sm else 0.0
                    stats["rdma_s"] += sm["rdma_s"] if "rdma_s" in sm else 0.0
                    stats["tcp_s"] += sm["tcp_s"] if "tcp_s" in sm else 0.0
                    if not failed:
                        stats["tensors"] += sh_t
                        if sm["empty"] if "empty" in sm else False:
                            stats["empty"] += 1
                            src_lbl = "empty"
                        elif "rdma" in srcs:
                            stats["rdma"] += 1
                            stats["b_rdma"] += sh_b
                            src_lbl = "rdma"
                        elif "tcp" in srcs:
                            stats["tcp"] += 1
                            stats["b_tcp"] += sh_b
                            src_lbl = "tcp"
                        else:
                            stats["local"] += 1
                            stats["b_local"] += sh_b
                            src_lbl = "local"
                        _record_slow(path, src_lbl, sh_el, sh_b, sh_t)
                    if failed:
                        try:
                            if self._client.last_rdma_status() == "cooldown":
                                stats["fb_cd"] += 1
                        except AttributeError:
                            pass
                        yield from _fallback(path, yielded, hdr_info=hdr_info)
            finally:
                if sp is not None:
                    sp.close()
                if fb_state[2] is not None:
                    buf = fb_state[2]
                    fb_state[2] = None
                    del buf
                if fb_state[1] is not None:
                    fb_state[1].close()
                    fb_state[1] = None
                if fb_state[0] is not None:
                    fb_state[0].shutdown(wait=True)
                    fb_state[0] = None
                total_el = time.monotonic() - it0
                total_b = (
                    stats["b_local"]
                    + stats["b_rdma"]
                    + stats["b_tcp"]
                    + stats["b_fb"]
                )
                misses = (
                    stats["miss_tmo"] + stats["miss_bypass"] + stats["miss_unavail"]
                )
                slow_str = ", ".join(
                    f"{bn}:{el:.1f}s({src},{mib:.0f}MiB)"
                    for el, bn, src, mib in stats["slowest"]
                )
                logging.info(
                    "ckpt_cache iter summary: files=%d (local=%d rdma=%d tcp=%d fallback=%d[cd=%d] miss=%d[tmo=%d,bypass=%d,unavail=%d] empty=%d) tensors=%d bytes=%.2fGiB (local=%.2f rdma=%.2f tcp=%.2f fb=%.2f) elapsed=%.2fs (lookup=%.2f hdr=%.2f local=%.2f rdma=%.2f tcp=%.2f fb=%.2f) slowest=[%s]",
                    stats["files_total"],
                    stats["local"],
                    stats["rdma"],
                    stats["tcp"],
                    stats["fallback"],
                    stats["fb_cd"],
                    misses,
                    stats["miss_tmo"],
                    stats["miss_bypass"],
                    stats["miss_unavail"],
                    stats["empty"],
                    stats["tensors"],
                    total_b / (1 << 30),
                    stats["b_local"] / (1 << 30),
                    stats["b_rdma"] / (1 << 30),
                    stats["b_tcp"] / (1 << 30),
                    stats["b_fb"] / (1 << 30),
                    total_el,
                    stats["lookup_s"],
                    stats["hdr_s"],
                    stats["local_s"],
                    stats["rdma_s"],
                    stats["tcp_s"],
                    stats["fb_s"],
                    slow_str,
                )

        return _it()
