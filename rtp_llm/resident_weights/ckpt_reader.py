"""ShardReader abstraction, LocalFileSource, and CachedShardSource (Host-RAM cache)."""

import json
import logging
import mmap
import os
import struct
import threading
import warnings
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Set, Tuple, Union

import torch
from rtp_llm.resident_weights import ckpt_rdma
from rtp_llm.resident_weights.ckpt_store import (
    DEFAULT_RPC_TIMEOUT_S,
    DEFAULT_SOCKET,
    UNAVAILABLE_COOLDOWN_S,
    ChunkRef,
    CkptCacheClient,
    ShardPlan,
    stat_file_identity,
)
from safetensors import safe_open

_BOUNCE_COUNT, _BOUNCE_BYTES = 4, 8 << 20
_ST_DTYPE_MAP: Dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
for _st_name, _loader in (
    ("U64", lambda: torch.uint64),
    ("U32", lambda: torch.uint32),
    ("U16", lambda: torch.uint16),
    ("F8_E4M3", lambda: torch.float8_e4m3fn),
    ("F8_E5M2", lambda: torch.float8_e5m2),
    ("F8_E8M0", lambda: torch.float8_e8m0fnu),
):
    try:
        _ST_DTYPE_MAP[_st_name] = _loader()
    except AttributeError:
        pass


def _env_str(key: str, default: str) -> str:
    return os.environ[key] if key in os.environ else default


def all_ranks_true(value: bool, device: str) -> bool:
    """Agree before entering or skipping checkpoint-loader WORLD collectives."""
    dist = torch.distributed
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return bool(value)
    tensor_device = device if dist.get_backend() == "nccl" else "cpu"
    flag = torch.tensor(int(bool(value)), dtype=torch.int32, device=tensor_device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(int(flag.item()))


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
    else:
        sock = _env_str("CKPT_CACHE_SOCKET", DEFAULT_SOCKET).strip()
    if not sock:
        return LocalFileSource()
    return CachedShardSource(
        CkptCacheClient(
            sock,
            timeout_s=max(0.2, float(timeout_s)),
            unavailable_cooldown_s=max(0.0, float(unavailable_cooldown_s)),
        )
    )


def _resolve_st_dtype(name: str) -> torch.dtype:
    if name not in _ST_DTYPE_MAP:
        raise ValueError(f"unsupported safetensors dtype: {name!r}")
    return _ST_DTYPE_MAP[name]


def parse_safetensors_header(raw: bytes) -> Tuple[int, Dict[str, Any]]:
    hlen = struct.unpack("<Q", raw[:8])[0] if len(raw) >= 8 else 0
    if not hlen or len(raw) < 8 + hlen:
        raise ValueError("invalid safetensors header")
    header = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    if type(header) is not dict:
        raise ValueError("safetensors header must be a JSON object")
    return 8 + hlen, header


def _contiguous_dim0_slice(
    shape: Sequence[int], elem_bytes: int, sl: Tuple[Union[int, slice], ...]
) -> Optional[Tuple[int, int, Tuple[int, ...]]]:
    if not shape or elem_bytes <= 0 or not sl or any(x in (Ellipsis, None) for x in sl):
        return None
    if any(type(t) is not slice or t != slice(None) for t in sl[1:]):
        return None
    dim0, tail, row_bytes = shape[0], tuple(shape[1:]), elem_bytes
    for d in tail:
        row_bytes *= d
    head = sl[0]
    if type(head) is int:
        idx = head if head >= 0 else dim0 + head
        return (idx * row_bytes, row_bytes, tail) if 0 <= idx < dim0 else None
    if type(head) is slice:
        start, stop, step = head.indices(dim0)
        if step == 1:
            cnt = max(0, stop - start)
            return start * row_bytes, cnt * row_bytes, (cnt,) + tail
    return None


def _noop(*_a: Any, **_kw: Any) -> Any:
    return None


class LocalFileSource:
    """Default no-op ShardReader; `--ckpt_cache_socket=""` falls straight through."""

    is_cache_backed = staticmethod(lambda: False)
    is_available = staticmethod(lambda: False)
    read_file_meta_offsets = get_tensor_shape = get_tensor_type = _noop
    load_tensor = load_tensor_slice = load_file_tensors = iter_safetensors = _noop
    close_file = close_all = _noop


ShardReader = LocalFileSource


class _OpenShard:
    def __init__(self, plan: ShardPlan, data_base: int, header: Dict[str, Any]) -> None:
        self.plan = plan
        self.data_base = data_base
        self.header = header
        self._mmaps: Dict[int, mmap.mmap] = {}

    def get_local_mmap(self, chunk: ChunkRef) -> mmap.mmap:
        mm = self._mmaps[chunk.fd] if chunk.fd in self._mmaps else None
        if mm is None:
            mm = mmap.mmap(
                chunk.fd, chunk.length, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ
            )
            self._mmaps[chunk.fd] = mm
        return mm

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except (OSError, BufferError):
                pass
        self._mmaps.clear()
        self.plan.close()


class _StreamPool:
    """Reusable pinned bounce buffers (with optional RDMA MRs) + CUDA events."""

    def __init__(
        self,
        device: Union[str, torch.device],
        rdma_ctx: Optional[ckpt_rdma.RdmaContext] = None,
    ) -> None:
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        cnt = _BOUNCE_COUNT if self.is_cuda else 1
        self.buffers = [
            torch.empty(_BOUNCE_BYTES, dtype=torch.uint8, pin_memory=self.is_cuda)
            for _ in range(cnt)
        ]
        self.mvs = [memoryview(b.numpy()) for b in self.buffers]
        self.events = [torch.cuda.Event() if self.is_cuda else None for _ in range(cnt)]
        self.mrs: list[ckpt_rdma.RdmaMr] = []
        if rdma_ctx is not None:
            for b in self.buffers:
                mr = rdma_ctx.reg_mr(b.data_ptr(), _BOUNCE_BYTES, local_write=True)
                if mr is None:
                    self.close()
                    break
                self.mrs.append(mr)
        self._cursor, self._dirty = 0, False

    @property
    def has_rdma(self) -> bool:
        return len(self.mrs) == len(self.buffers) and len(self.mrs) > 0

    def next_slot(self):
        idx = self._cursor % len(self.buffers)
        self._cursor += 1
        if self.events[idx] is not None:
            self.events[idx].synchronize()
        mr = self.mrs[idx] if self.mrs else None
        return self.buffers[idx], self.mvs[idx], self.events[idx], mr

    def sync_all(self, only_if_dirty: bool = False) -> None:
        if self.is_cuda and (self._dirty or not only_if_dirty):
            torch.cuda.current_stream(self.device).synchronize()
            self._dirty = False

    def close(self) -> None:
        for mr in self.mrs:
            mr.close()
        self.mrs.clear()


class CachedShardSource(LocalFileSource):
    """Fail-open ShardReader backed by memfds, 1-sided RDMA Read, and TCP fallback."""

    def __init__(self, client: CkptCacheClient) -> None:
        self._client = client
        self._lock = threading.Lock()
        self._open_shards: Dict[str, _OpenShard] = {}

    def is_cache_backed(self) -> bool:
        return True

    def is_available(self) -> bool:
        return self._client.probe()

    def _get_or_open_shard(self, file_path: str) -> Optional[_OpenShard]:
        key, ident = os.path.abspath(file_path), stat_file_identity(file_path)
        if ident is None:
            return None
        _r, mtime_ns, size_bytes = ident
        with self._lock:
            cur = self._open_shards[key] if key in self._open_shards else None
            if cur is not None and (cur.plan.mtime_ns, cur.plan.size_bytes) == (
                mtime_ns,
                size_bytes,
            ):
                return cur
            if cur is not None:
                self._open_shards.pop(key).close()

        plan = self._client.lookup_shard(file_path)
        if plan is None:
            return None
        try:
            data_base, header = self._load_header(plan)
        except Exception:
            plan.close()
            return None

        opened = _OpenShard(plan, data_base, header)
        with self._lock:
            prev = self._open_shards[key] if key in self._open_shards else None
            if prev is not None and (prev.plan.mtime_ns, prev.plan.size_bytes) == (
                mtime_ns,
                size_bytes,
            ):
                opened.close()
                return prev
            if prev is not None:
                prev.close()
            self._open_shards[key] = opened
        return opened

    @staticmethod
    def _load_header(plan: ShardPlan) -> Tuple[int, Dict[str, Any]]:
        first, raw = plan.chunks[0] if plan.chunks else None, None
        if first is not None and first.is_local and first.length >= 8:
            with mmap.mmap(
                first.fd, first.length, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ
            ) as mm:
                hlen = struct.unpack("<Q", mm[:8])[0]
                if 8 + hlen <= first.length:
                    raw = bytes(mm[: 8 + hlen])
        if raw is None:
            with open(plan.path, "rb") as f:
                prefix = f.read(8)
                hlen = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
                raw = (prefix + f.read(hlen)) if hlen else b""
        return parse_safetensors_header(raw)

    def close_file(self, file_path: str) -> None:
        with self._lock:
            opened = self._open_shards.pop(os.path.abspath(file_path), None)
        if opened is not None:
            self._client.release_shard_leases(opened.plan)
            opened.close()

    def close_all(self) -> None:
        with self._lock:
            entries = list(self._open_shards.values())
            self._open_shards.clear()
        for opened in entries:
            self._client.release_shard_leases(opened.plan)
            opened.close()
        self._client.close()

    def _header(self, file_path: str) -> Optional[Dict[str, Any]]:
        try:
            opened = self._get_or_open_shard(file_path)
            return opened.header if opened is not None else None
        except Exception:
            return None

    def read_file_meta_offsets(self, file_path: str) -> Optional[Dict[str, int]]:
        h = self._header(file_path)
        if h is None:
            return None
        return {
            k: int(v["data_offsets"][0]) for k, v in h.items() if k != "__metadata__"
        }

    def get_tensor_shape(self, file_path: str, name: str) -> Optional[torch.Size]:
        h = self._header(file_path)
        return torch.Size(h[name]["shape"]) if (h is not None and name in h) else None

    def get_tensor_type(self, file_path: str, name: str) -> Optional[torch.dtype]:
        h = self._header(file_path)
        return (
            _resolve_st_dtype(h[name]["dtype"])
            if (h is not None and name in h)
            else None
        )

    def _stream_remote(
        self,
        c: ChunkRef,
        plan: ShardPlan,
        rel_off: int,
        take: int,
        dst_u8: torch.Tensor,
        pos: int,
        sp: Optional[_StreamPool],
    ) -> bool:
        pool = sp or _StreamPool(dst_u8.device, self._client.rdma_context())
        active: list = [None]
        try:

            def acquire() -> memoryview:
                active[0] = pool.next_slot()
                return active[0][1]

            def acquire_mr() -> Tuple[int, int, memoryview]:
                active[0] = pool.next_slot()
                buf_t, _mv, _ev, mr = active[0]
                return buf_t.data_ptr(), mr.lkey, _mv

            def on_pkt(buf_off: int, written: int, n: int) -> None:
                buf_t, _mv, ev, _mr = active[0]
                dst_u8[pos + written : pos + written + n].copy_(
                    buf_t[buf_off : buf_off + n], non_blocking=pool.is_cuda
                )
                pool._dirty = pool.is_cuda
                if ev is not None:
                    ev.record()

            ok = pool.has_rdma and self._client.read_remote_range_rdma(
                c, plan, rel_off, take, acquire_mr, on_pkt
            )
            if not ok:
                ok = self._client.stream_remote_range(
                    c, plan, rel_off, take, acquire, on_pkt
                )
            if ok and sp is None:
                pool.sync_all()
            return ok
        finally:
            if sp is None:
                pool.close()

    def _read_range_into(
        self,
        opened: _OpenShard,
        abs_off: int,
        length: int,
        dst_u8: torch.Tensor,
        sp: Optional[_StreamPool] = None,
    ) -> bool:
        chunks, pos, cidx = opened.plan.chunks, 0, 0
        while pos < length:
            cur_abs = abs_off + pos
            while (
                cidx < len(chunks)
                and chunks[cidx].offset + chunks[cidx].length <= cur_abs
            ):
                cidx += 1
            if cidx >= len(chunks) or cur_abs < chunks[cidx].offset:
                return False
            c = chunks[cidx]
            rel_off = cur_abs - c.offset
            take = min(length - pos, c.length - rel_off)
            if c.is_local:
                mv = memoryview(opened.get_local_mmap(c))
                sub, src_u8 = mv[rel_off : rel_off + take], None
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        src_u8 = torch.frombuffer(sub, dtype=torch.uint8, count=take)
                    dst_u8[pos : pos + take].copy_(src_u8)
                finally:
                    del src_u8
                    sub.release()
                    mv.release()
            elif not self._stream_remote(
                c, opened.plan, rel_off, take, dst_u8, pos, sp
            ):
                return False
            pos += take
        return True

    def _read_tensor(
        self,
        opened: _OpenShard,
        abs_off: int,
        nbytes: int,
        shape: Sequence[int],
        dt: torch.dtype,
        dev: Union[str, torch.device],
        sp: Optional[_StreamPool] = None,
    ) -> Optional[torch.Tensor]:
        out = torch.empty(shape, dtype=dt, device=dev)
        flat = (out.reshape(1) if out.dim() == 0 else out).view(torch.uint8).reshape(-1)
        if nbytes == 0 or self._read_range_into(opened, abs_off, nbytes, flat, sp):
            return out
        return None

    def _load_single(
        self,
        file_path: str,
        name: str,
        sl: Optional[Tuple[Union[int, slice], ...]],
        datatype: Optional[torch.dtype],
        copy_out: bool,
    ) -> Optional[torch.Tensor]:
        try:
            opened = self._get_or_open_shard(file_path)
            if opened is None or name not in opened.header:
                return None
            meta = opened.header[name]
            dt, shape = _resolve_st_dtype(meta["dtype"]), [
                int(d) for d in meta["shape"]
            ]
            begin, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            elem_sz = torch.empty((), dtype=dt).element_size()
            contig = _contiguous_dim0_slice(shape, elem_sz, sl) if sl else None
            if contig is not None:
                out = self._read_tensor(
                    opened,
                    opened.data_base + begin + contig[0],
                    contig[1],
                    contig[2],
                    dt,
                    "cpu",
                )
            else:
                out = self._read_tensor(
                    opened, opened.data_base + begin, end - begin, shape, dt, "cpu"
                )
                if out is not None and sl is not None:
                    out = out[sl].clone()
            if out is None:
                return None
            if datatype is not None and datatype != dt:
                return out.to(datatype)
            return out.clone() if copy_out else out
        except Exception as exc:
            logging.debug("ckpt_cache load fallback (%s:%s): %s", file_path, name, exc)
            return None

    def load_tensor(
        self,
        file_path: str,
        name: str,
        datatype: Optional[torch.dtype],
        copy_out: bool = False,
    ) -> Optional[torch.Tensor]:
        return self._load_single(file_path, name, None, datatype, copy_out)

    def load_tensor_slice(
        self,
        file_path: str,
        name: str,
        tensor_slice: Tuple[Union[int, slice], ...],
        datatype: Optional[torch.dtype],
        copy_out: bool = False,
    ) -> Optional[torch.Tensor]:
        sl = tensor_slice if type(tensor_slice) is tuple else (tensor_slice,)
        return self._load_single(file_path, name, sl, datatype, copy_out)

    def _iter_shard_entries(
        self,
        opened: _OpenShard,
        dev: Union[str, torch.device],
        sp: _StreamPool,
        copy_filter: Optional[Callable[[str], bool]],
        stacked: Dict[str, str],
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        for key, meta in sorted(
            ((k, v) for k, v in opened.header.items() if k != "__metadata__"),
            key=lambda kv: int(kv[1]["data_offsets"][0]),
        ):
            dt, shape = _resolve_st_dtype(meta["dtype"]), [
                int(d) for d in meta["shape"]
            ]
            begin, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nbytes = end - begin
            if key in stacked:
                if not shape or shape[0] <= 0:
                    continue
                eb = nbytes // shape[0]
                targets = [
                    (
                        stacked[key].format(expert_id=e),
                        opened.data_base + begin + e * eb,
                        eb,
                        shape[1:],
                    )
                    for e in range(shape[0])
                ]
            else:
                targets = [(key, opened.data_base + begin, nbytes, shape)]
            for out_name, off, sz, out_shape in targets:
                if copy_filter is not None and not copy_filter(out_name):
                    continue
                out = self._read_tensor(opened, off, sz, out_shape, dt, dev, sp)
                if out is None:
                    raise RuntimeError(f"range read failed for {out_name}")
                sp.sync_all(only_if_dirty=True)
                yield out_name, out

    def load_file_tensors(
        self, file_path: str, device: Union[str, torch.device]
    ) -> Optional[Dict[str, torch.Tensor]]:
        try:
            opened = self._get_or_open_shard(file_path)
            if opened is None:
                return None
            sp = _StreamPool(device, self._client.rdma_context())
            try:
                return dict(self._iter_shard_entries(opened, device, sp, None, {}))
            finally:
                sp.sync_all()
                sp.close()
        except Exception:
            return None

    def iter_safetensors(
        self,
        files: Sequence[str],
        device: Union[str, torch.device],
        local_copyout_filter: Optional[Callable[[str], bool]] = None,
        stacked_key_config: Optional[Dict[str, str]] = None,
    ) -> Optional[Iterator[Tuple[str, torch.Tensor]]]:
        dev, stacked = torch.device(device), stacked_key_config or {}

        def _fallback(
            path: str, yielded: Set[str]
        ) -> Iterator[Tuple[str, torch.Tensor]]:
            with safe_open(path, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k in stacked:
                        sl = f.get_slice(k)
                        items = (
                            (stacked[k].format(expert_id=e), lambda e=e: sl[e])
                            for e in range(sl.get_shape()[0])
                        )
                    else:
                        items = ((k, lambda k=k: f.get_tensor(k)),)
                    for name, getter in items:
                        if name not in yielded and (
                            local_copyout_filter is None or local_copyout_filter(name)
                        ):
                            yielded.add(name)
                            yield name, getter().to(dev)

        def _iterator() -> Iterator[Tuple[str, torch.Tensor]]:
            sp: Optional[_StreamPool] = None
            try:
                for path in sorted(files):
                    yielded: Set[str] = set()
                    opened = self._get_or_open_shard(path)
                    if opened is None:
                        yield from _fallback(path, yielded)
                        continue
                    if sp is None:
                        sp = _StreamPool(dev, self._client.rdma_context())
                    failed = False
                    try:
                        for name, tensor in self._iter_shard_entries(
                            opened, dev, sp, local_copyout_filter, stacked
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

        return _iterator()
