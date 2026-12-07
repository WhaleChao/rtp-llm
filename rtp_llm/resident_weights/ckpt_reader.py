"""ShardReader abstraction, LocalFileSource, and CachedShardSource (Host-RAM cache)."""

import json
import logging
import mmap
import os
import struct
import threading
import warnings
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Set, Tuple

import torch
from rtp_llm.resident_weights import ckpt_rdma
from rtp_llm.resident_weights.ckpt_store import (
    DEFAULT_RPC_TIMEOUT_S,
    DEFAULT_SOCKET,
    DIGEST_BLOCK_BYTES,
    UNAVAILABLE_COOLDOWN_S,
    ChunkRef,
    CkptCacheClient,
    ShardPlan,
    stat_file_identity,
)
from safetensors import safe_open

_BOUNCE_COUNT = 4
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


def create_shard_reader(
    ckpt_cache_config: Optional[Any] = None,
    *,
    socket_name: Optional[str] = None,
    timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
    unavailable_cooldown_s: float = UNAVAILABLE_COOLDOWN_S,
) -> "LocalFileSource":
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
    tmo = max(0.2, float(timeout_s))
    cd = max(0.0, float(unavailable_cooldown_s))
    return CachedShardSource(CkptCacheClient(sock, tmo, unavailable_cooldown_s=cd))


def _resolve_st_dtype(name: str) -> torch.dtype:
    if name not in _DT:
        raise ValueError(f"unsupported safetensors dtype: {name!r}")
    return _DT[name]


def parse_safetensors_header(raw: bytes) -> Tuple[int, Dict[str, Any]]:
    hlen = struct.unpack("<Q", raw[:8])[0] if len(raw) >= 8 else 0
    if not hlen or len(raw) < 8 + hlen:
        raise ValueError("invalid safetensors header")
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    if type(hdr) is not dict:
        raise ValueError("safetensors header must be a JSON object")
    return 8 + hlen, hdr


def _noop(*_a: Any, **_kw: Any) -> Any:
    return None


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
        b_bytes = min(32 << 20, max(8 << 20, len(ptrs) * (4 << 20)))
        cnt = _BOUNCE_COUNT if self.is_cuda else 1
        self.bufs = [
            torch.empty(b_bytes, dtype=torch.uint8, pin_memory=self.is_cuda)
            for _ in range(cnt)
        ]
        self.mvs = [memoryview(b.numpy()) for b in self.bufs]
        self.evs = [torch.cuda.Event() if self.is_cuda else None for _ in range(cnt)]
        self._mr_ptrs: list = []
        self._lkey_maps: list = [{} for _ in range(cnt)]
        for cp in ptrs:
            ok_nic, tmp = True, []
            for b in self.bufs:
                mp, lk, _rk, _e = ckpt_rdma.reg_mr(cp, b.data_ptr(), b_bytes, lw=True)
                if not mp:
                    ok_nic = False
                    break
                tmp.append((mp, lk))
            if ok_nic:
                for bi, (mp, lk) in enumerate(tmp):
                    self._mr_ptrs.append(mp)
                    self._lkey_maps[bi][cp] = lk
            else:
                for mp, _lk in tmp:
                    ckpt_rdma.dereg_mr(mp)
        self._idx, self._dirty = -1, False

    has_rdma = property(lambda s: bool(s._lkey_maps) and bool(s._lkey_maps[0]))

    def _next(self) -> int:
        self._idx = (self._idx + 1) % len(self.bufs)
        if self.evs[self._idx] is not None:
            self.evs[self._idx].synchronize()
        return self._idx

    acquire = lambda s: s.mvs[s._next()]
    slot_mr = lambda s, i: (s.bufs[i].data_ptr(), s._lkey_maps[i], s.mvs[i])
    acquire_mr = lambda s: s.slot_mr(s._next())

    def mark_slot(self, slot: int) -> None:
        if self.is_cuda:
            self._dirty = True
            self.evs[slot].record()

    def copy_from_slot(self, slot: int, dst: torch.Tensor, bo: int, n: int) -> None:
        dst.copy_(self.bufs[slot][bo : bo + n], non_blocking=self.is_cuda)

    def copy_pkt(self, dst: torch.Tensor, pos: int, bo: int, wr: int, n: int) -> None:
        self.copy_from_slot(self._idx, dst[pos + wr : pos + wr + n], bo, n)
        self.mark_slot(self._idx)

    def sync_all(self, only_dirty: bool = False) -> None:
        if self.is_cuda and (self._dirty or not only_dirty):
            torch.cuda.current_stream(self.device).synchronize()
            self._dirty = False

    def close(self) -> None:
        for mp in self._mr_ptrs:
            ckpt_rdma.dereg_mr(mp)
        self._mr_ptrs.clear()
        for m in self._lkey_maps:
            m.clear()


def _close_shard(entry) -> None:
    for mm in entry[3].values():
        try:
            mm.close()
        except (OSError, BufferError):
            pass
    entry[3].clear()
    entry[0].close()


class CachedShardSource(LocalFileSource):
    """Fail-open ShardReader backed by memfds, 1-sided RDMA Read, and TCP fallback."""

    def __init__(self, client: CkptCacheClient):
        self._client, self._lock, self._open = client, threading.Lock(), {}

    def is_cache_backed(self) -> bool:
        return True

    def _open_shard(self, path: str):
        key, ident = os.path.abspath(path), stat_file_identity(path)
        if ident is None:
            return None
        _r, mt, sz = ident
        with self._lock:
            cur = self._open[key] if key in self._open else None
            if cur is not None and (cur[0].mtime_ns, cur[0].size_bytes) == (mt, sz):
                return cur
            if cur is not None:
                _close_shard(self._open.pop(key))
            plan = self._client.lookup_shard(path)
            if plan is None:
                return None
            try:
                db, hdr = self._load_header(plan)
            except Exception:
                plan.close()
                return None
            opened = [plan, db, hdr, {}]
            self._open[key] = opened
            return opened

    @staticmethod
    def _load_header(plan: ShardPlan):
        c0, raw = plan.chunks[0] if plan.chunks else None, None
        if c0 is not None and c0.is_local and c0.length >= 8:
            with mmap.mmap(
                c0.fd, c0.length, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ
            ) as mm:
                hlen = struct.unpack("<Q", mm[:8])[0]
                if 8 + hlen <= c0.length:
                    raw = bytes(mm[: 8 + hlen])
        if raw is None:
            with open(plan.path, "rb") as f:
                pfx = f.read(8)
                hlen = struct.unpack("<Q", pfx)[0] if len(pfx) == 8 else 0
                raw = (pfx + f.read(hlen)) if hlen else b""
        return parse_safetensors_header(raw)

    def close_file(self, file_path: str) -> None:
        with self._lock:
            entry = self._open.pop(os.path.abspath(file_path), None)
        if entry is not None:
            self._client.release_shard_leases(entry[0])
            _close_shard(entry)

    def close_all(self) -> None:
        with self._lock:
            entries = list(self._open.values())
            self._open.clear()
        for e in entries:
            self._client.release_shard_leases(e[0])
            _close_shard(e)
        self._client.close()

    def get_header(self, path: str) -> Optional[Dict[str, Any]]:
        try:
            o = self._open_shard(path)
            return o[2] if o is not None else None
        except Exception:
            return None

    def _stream_remote(
        self,
        c: ChunkRef,
        plan: ShardPlan,
        rel: int,
        take: int,
        dst: torch.Tensor,
        pos: int,
        sp: Optional[_StreamPool],
    ):
        pool = sp or _StreamPool(dst.device, self._client.rdma_context_ptrs())
        cb = lambda bo, wr, n: pool.copy_pkt(dst, pos, bo, wr, n)
        try:
            ok = pool.has_rdma and self._client.read_remote_range_rdma(
                c, plan, rel, take, pool.acquire_mr, cb
            )
            if not ok:
                ok = self._client.stream_remote_range(
                    c, plan, rel, take, pool.acquire, cb
                )
            if ok and sp is None:
                pool.sync_all()
            return ok
        finally:
            if sp is None:
                pool.close()

    def _read_into(
        self,
        o,
        abs_off: int,
        length: int,
        dst: torch.Tensor,
        sp: Optional[_StreamPool] = None,
    ) -> bool:
        chunks, pos, cidx = o[0].chunks, 0, 0
        while pos < length:
            cur = abs_off + pos
            while (
                cidx < len(chunks) and chunks[cidx].offset + chunks[cidx].length <= cur
            ):
                cidx += 1
            if cidx >= len(chunks) or cur < chunks[cidx].offset:
                return False
            c = chunks[cidx]
            rel, take = cur - c.offset, min(length - pos, c.length - (cur - c.offset))
            if c.is_local:
                mm = (
                    o[3][c.fd]
                    if c.fd in o[3]
                    else o[3].setdefault(
                        c.fd,
                        mmap.mmap(
                            c.fd, c.length, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ
                        ),
                    )
                )
                mv = memoryview(mm)
                sub, src = mv[rel : rel + take], None
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        src = torch.frombuffer(sub, dtype=torch.uint8, count=take)
                    dst[pos : pos + take].copy_(src)
                finally:
                    del src
                    sub.release()
                    mv.release()
            elif not self._stream_remote(c, o[0], rel, take, dst, pos, sp):
                return False
            pos += take
        return True

    def _read_tensor(
        self,
        o,
        off: int,
        nbytes: int,
        shape: Sequence[int],
        dt: torch.dtype,
        dev: Any,
        sp: Optional[_StreamPool] = None,
    ):
        out = torch.empty(shape, dtype=dt, device=dev)
        flat = (out.reshape(1) if out.dim() == 0 else out).view(torch.uint8).reshape(-1)
        return (
            out if (nbytes == 0 or self._read_into(o, off, nbytes, flat, sp)) else None
        )

    def load_tensor(
        self,
        path: str,
        name: str,
        dt_out: Optional[torch.dtype],
        copy_out: bool = False,
        tensor_slice: Any = None,
    ):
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

    def _iter_shard(
        self,
        o,
        dev: Any,
        sp: _StreamPool,
        filt: Optional[Callable[[str], bool]],
        stacked: Dict[str, str],
    ):
        items = sorted(
            ((k, v) for k, v in o[2].items() if k != "__metadata__"),
            key=lambda kv: int(kv[1]["data_offsets"][0]),
        )
        tgs = []
        for key, m in items:
            dt, shape = _resolve_st_dtype(m["dtype"]), [int(d) for d in m["shape"]]
            b, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
            if key in stacked:
                if not shape or shape[0] <= 0:
                    continue
                eb = (e - b) // shape[0]
                raw = [
                    (stacked[key].format(expert_id=i), o[1] + b + i * eb, eb, shape[1:])
                    for i in range(shape[0])
                ]
            else:
                raw = [(key, o[1] + b, e - b, shape)]
            for name, off, sz, out_shape in raw:
                if filt is None or filt(name):
                    tgs.append((name, off, sz, dt, out_shape))

        c = o[0].chunks[0] if (sp.has_rdma and len(o[0].chunks) == 1) else None
        win_cap, blk, idx = len(sp.bufs[0]), DIGEST_BLOCK_BYTES, 0
        while idx < len(tgs):
            off0, sz0 = tgs[idx][1], tgs[idx][2]
            if c is not None and not c.is_local and sz0 > 0:
                rel0 = off0 - c.offset
                a0 = (rel0 // blk) * blk
                a1 = min(c.length, ((rel0 + sz0 + blk - 1) // blk) * blk)
                if 0 <= rel0 and a1 - a0 <= win_cap:
                    cur_end, end_idx = rel0 + sz0, idx + 1
                    while end_idx < len(tgs):
                        n_off, n_sz = tgs[end_idx][1], tgs[end_idx][2]
                        if n_sz == 0:
                            end_idx += 1
                            continue
                        n_rel = n_off - c.offset
                        if n_rel < a0 or n_rel - cur_end > (4 << 20):
                            break
                        na1 = min(c.length, ((n_rel + n_sz + blk - 1) // blk) * blk)
                        if na1 - a0 > win_cap:
                            break
                        a1, cur_end = max(a1, na1), max(cur_end, n_rel + n_sz)
                        end_idx += 1
                    slot = sp._next()
                    if self._client.read_remote_range_rdma(
                        c, o[0], a0, a1 - a0, lambda: sp.slot_mr(slot), lambda *_: None
                    ):
                        try:
                            for name, off, sz, dt, out_shape in tgs[idx:end_idx]:
                                out = torch.empty(out_shape, dtype=dt, device=dev)
                                if sz > 0:
                                    u8 = (
                                        (out.reshape(1) if out.dim() == 0 else out)
                                        .view(torch.uint8)
                                        .reshape(-1)
                                    )
                                    sp.copy_from_slot(
                                        slot, u8, (off - c.offset) - a0, sz
                                    )
                                yield name, out
                        finally:
                            sp.mark_slot(slot)
                        idx = end_idx
                        continue
            name, off, sz, dt, out_shape = tgs[idx]
            out = self._read_tensor(o, off, sz, out_shape, dt, dev, sp)
            if out is None:
                raise RuntimeError(f"range read failed for {name}")
            yield name, out
            idx += 1

    def load_file_tensors(self, path: str, device) -> Optional[Dict[str, torch.Tensor]]:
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
        self,
        files: Sequence[str],
        device,
        local_copyout_filter=None,
        stacked_key_config=None,
    ):
        dev, stacked = torch.device(device), stacked_key_config or {}

        def _fallback(path: str, yielded: Set[str]):
            with safe_open(path, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k in stacked:
                        sl = f.get_slice(k)
                        its = (
                            (stacked[k].format(expert_id=i), lambda i=i: sl[i])
                            for i in range(sl.get_shape()[0])
                        )
                    else:
                        its = ((k, lambda k=k: f.get_tensor(k)),)
                    for name, get in its:
                        if name not in yielded and (
                            local_copyout_filter is None or local_copyout_filter(name)
                        ):
                            yielded.add(name)
                            yield name, get().to(dev)

        def _it() -> Iterator[Tuple[str, torch.Tensor]]:
            sp: Optional[_StreamPool] = None
            try:
                for path in sorted(files):
                    yielded: Set[str] = set()
                    o = self._open_shard(path)
                    if o is None:
                        yield from _fallback(path, yielded)
                        continue
                    sp = sp or _StreamPool(dev, self._client.rdma_context_ptrs())
                    failed = False
                    try:
                        for name, tensor in self._iter_shard(
                            o, dev, sp, local_copyout_filter, stacked
                        ):
                            yielded.add(name)
                            yield name, tensor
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
