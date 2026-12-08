"""ShardReader abstraction, LocalFileSource, and CachedShardSource (Host-RAM cache)."""

import collections, json, logging, mmap, os, struct, threading, warnings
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


def parse_safetensors_header(raw):
    hlen = struct.unpack("<Q", raw[:8])[0] if len(raw) >= 8 else 0
    if not hlen or len(raw) < 8 + hlen:
        raise ValueError("invalid safetensors header")
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    if type(hdr) is not dict:
        raise ValueError("safetensors header must be a JSON object")
    return 8 + hlen, hdr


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
        b_bytes = 32 << 20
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

    is_cache_backed = staticmethod(lambda: True)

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
            plan = self._client.lookup_shard(path)
            if plan is None:
                return None
            try:
                db, hdr = self._load_header(plan)
            except Exception:
                plan.close()
                return None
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
        ok, buf = False, None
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
                                buf.copy_(self._cpu_sp.bufs[0][:wlen])
                if not ok:
                    mv = memoryview(buf.numpy())
                    try:
                        ok = self._client.stream_remote_range(
                            c, o[0], w0, wlen, lambda: mv, _noop
                        )
                    finally:
                        mv.release()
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

    def _read_tensor(self, o, off, nbytes, shape, dt, dev, sp=None):
        out = torch.empty(shape, dtype=dt, device=dev)
        if nbytes == 0:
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
            return out
        pool = sp or _StreamPool(dev, self._client.rdma_context_ptrs())

        def cb(bo, wr, n):
            pool.copy_from_slot(pool._idx, dst[wr : wr + n], bo, n)
            pool.mark_slot(pool._idx)

        try:
            rd_rdma = self._client.read_remote_range_rdma
            ok = pool.has_rdma and rd_rdma(c, o[0], rel, nbytes, pool.acquire_mr, cb)
            if not ok:
                ok = self._client.stream_remote_range(
                    c, o[0], rel, nbytes, pool.acquire, cb
                )
            if ok and sp is None:
                pool.sync_all()
            return out if ok else None
        finally:
            if sp is None:
                pool.close()

    def load_tensor(self, path, name, dt_out, copy_out=False, tensor_slice=None):
        try:
            o = self._open_shard(path)
            if o is None or name not in o[2]:
                return None
            m = o[2][name]
            dt, shape = _resolve_st_dtype(m["dtype"]), [int(d) for d in m["shape"]]
            b, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
            out = self._read_tensor(o, o[1] + b, e - b, shape, dt, "cpu")
            if out is None:
                return None
            if tensor_slice is not None:
                out = out[tensor_slice].clone()
            if dt_out is not None and dt_out != dt:
                return out.to(dt_out)
            return out.clone() if copy_out else out
        except Exception as exc:
            logging.debug("ckpt_cache load fallback (%s:%s): %s", path, name, exc)
            return None

    def _iter_shard(self, o, dev, sp, filt, stacked):
        its = ((k, v) for k, v in o[2].items() if k != "__metadata__")
        tgs = []
        for k, m in sorted(its, key=lambda kv: int(kv[1]["data_offsets"][0])):
            dt, shp = _resolve_st_dtype(m["dtype"]), [int(d) for d in m["shape"]]
            b, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
            if k in stacked and shp and shp[0] > 0:
                eb = (e - b) // shp[0]
                raw = (
                    (stacked[k].format(expert_id=i), o[1] + b + i * eb, eb, shp[1:])
                    for i in range(shp[0])
                )
            else:
                raw = () if k in stacked else ((k, o[1] + b, e - b, shp),)
            [
                tgs.append((nm, off, sz, dt, oshp))
                for nm, off, sz, oshp in raw
                if filt is None or filt(nm)
            ]
        c = o[0].chunks[0] if len(o[0].chunks) == 1 else None
        wcap, blk, idx = len(sp.bufs[0]), DIGEST_BLOCK_BYTES, 0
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
                    ok = sp.has_rdma and self._client.read_remote_range_rdma(
                        c, o[0], a0, a1 - a0, lambda: sp.slot_mr(slot), _noop
                    )
                    if not ok:
                        ok = self._client.stream_remote_range(
                            c, o[0], a0, a1 - a0, lambda: sp.slot_mv(slot), _noop
                        )
                    if ok:
                        try:
                            for nm, off, sz, dt, oshp in tgs[idx:ei]:
                                out = torch.empty(oshp, dtype=dt, device=dev)
                                if sz > 0:
                                    sp.copy_from_slot(
                                        slot, _u8(out), (off - c.offset) - a0, sz
                                    )
                                yield nm, out
                        finally:
                            sp.mark_slot(slot)
                        idx = ei
                        continue
            nm, off, sz, dt, oshp = tgs[idx]
            out = self._read_tensor(o, off, sz, oshp, dt, dev, sp)
            if out is None:
                raise RuntimeError(f"range read failed for {nm}")
            yield nm, out
            idx += 1

    def load_file_tensors(self, path, device):
        try:
            o = self._open_shard(path)
            if o is None:
                return None
            sp = _StreamPool(device, self._client.rdma_context_ptrs())
            try:
                return dict(self._iter_shard(o, device, sp, None, {}))
            finally:
                sp.sync_all()
                sp.close()
        except Exception:
            return None

    def iter_safetensors(
        self, files, device, local_copyout_filter=None, stacked_key_config=None
    ):
        dev, stacked, filt = (
            torch.device(device),
            stacked_key_config or {},
            local_copyout_filter,
        )

        def _fallback(path, yielded):
            with safe_open(path, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k in stacked:
                        sl = f.get_slice(k)
                        for i in range(sl.get_shape()[0]):
                            nm = stacked[k].format(expert_id=i)
                            if nm not in yielded and (filt is None or filt(nm)):
                                yielded.add(nm)
                                yield nm, sl[i].to(dev)
                    elif k not in yielded and (filt is None or filt(k)):
                        yielded.add(k)
                        yield k, f.get_tensor(k).to(dev)

        def _it():
            sp = None
            try:
                for path in sorted(files):
                    yielded, o = set(), self._open_shard(path)
                    if o is None:
                        yield from _fallback(path, yielded)
                        continue
                    sp, failed = (
                        sp or _StreamPool(dev, self._client.rdma_context_ptrs()),
                        False,
                    )
                    try:
                        for nm, t in self._iter_shard(o, dev, sp, filt, stacked):
                            yielded.add(nm)
                            yield nm, t
                    except Exception as exc:
                        logging.warning("ckpt_cache iter fallback on %s: %s", path, exc)
                        failed = True
                    finally:
                        sp.sync_all()
                        self.close_file(path)
                    if failed:
                        yield from _fallback(path, yielded)
            finally:
                if sp is not None:
                    sp.close()

        return _it()
