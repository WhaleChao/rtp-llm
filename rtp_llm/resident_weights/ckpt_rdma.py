"""Pure-stdlib ctypes wrapper for `_ckpt_rdma.so` (1-sided RDMA Read + TCP fallback)."""

import ctypes
import importlib.util
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

MR_LOCAL_WRITE, MR_REMOTE_READ = 1, 2
_c = ctypes
_P, _U8, _U16 = _c.POINTER, _c.c_uint8, _c.c_uint16
_U32, _U64 = _c.c_uint32, _c.c_uint64
_KS = "port_num active_mtu link_layer gid_index max_rd_atomic _pad".split()


class RdmaInfo(_c.Structure):
    _fields_ = [("dev_name", _c.c_char * 64), ("gid", _U8 * 16), ("lid", _U16)] + [
        (k, _U8) for k in _KS
    ]
    device_name = property(lambda s: s.dev_name.decode("utf-8", errors="replace"))
    gid_hex = property(lambda s: bytes(s.gid).hex())


_T = dict(zip("izqu", (_c.c_int, _c.c_size_t, _U64, _U32)))
_T.update(zip("hbvs", (_U16, _U8, _c.c_void_p, _c.c_char_p)))
_T.update(zip("PBIRn", (_P(_U32), _P(_U8), _P(_c.c_int), _P(RdmaInfo), None)))
_SIGS = [
    s.split(":")
    for s in (
        "mmap_ro:iz:q mmap_priv_rw:iz:q munmap:qz:n list_devs:vz:i open:sR:v close:v:n"
        " reg_mr:vqziPPI:v dereg_mr:v:n qp_create:vPP:v qp_connect:vuuhBb:i"
        " read:vququui:i read_multi:vvvvvvii:i qp_destroy:v:n"
    ).split()
]


def _load_library() -> Optional[_c.CDLL]:
    cands = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "_ckpt_rdma.so")]
    try:
        sp = importlib.util.find_spec("rtp_ckpt_cache")
        if sp and sp.origin:
            cands.append(os.path.join(os.path.dirname(sp.origin), "_ckpt_rdma.so"))
    except Exception:
        pass
    for path in cands:
        if os.path.isfile(path):
            try:
                lib = _c.CDLL(path)
                for name, args, ret in _SIGS:
                    fname = f"ckpt_rdma_{name}"
                    fn = lib[fname]
                    fn.argtypes, fn.restype = [_T[x] for x in args], _T[ret]
                    lib.__dict__[fname] = fn
                return lib
            except (OSError, AttributeError):
                continue
    return None


_LIB: Optional[_c.CDLL] = _load_library()
is_library_loaded = lambda: _LIB is not None
mmap_ro = lambda fd, ln: int(_LIB.ckpt_rdma_mmap_ro(fd, ln)) if _LIB else 0
mmap_priv_rw = lambda fd, ln: int(_LIB.ckpt_rdma_mmap_priv_rw(fd, ln)) if _LIB else 0
munmap = lambda a, ln: _LIB.ckpt_rdma_munmap(a, ln) if _LIB and a and ln > 0 else None
close_ctx = lambda p: _LIB.ckpt_rdma_close(p) if _LIB and p else None
dereg_mr = lambda p: _LIB.ckpt_rdma_dereg_mr(p) if _LIB and p else None
qp_destroy = lambda p: _LIB.ckpt_rdma_qp_destroy(p) if _LIB and p else None


def list_devs() -> List[str]:
    if _LIB is None:
        return []
    buf = _c.create_string_buffer(2048)
    if _LIB.ckpt_rdma_list_devs(_c.cast(buf, _c.c_void_p), 2048) <= 0:
        return []
    return [d for d in buf.value.decode("utf-8", errors="replace").split(",") if d]


def open_ctx(dev_name: str = "") -> Optional[Tuple[int, RdmaInfo]]:
    if _LIB is None:
        return None
    info = RdmaInfo()
    ptr = _LIB.ckpt_rdma_open(dev_name.encode() if dev_name else b"", _c.byref(info))
    return (int(ptr), info) if ptr else None


def open_ctxs(dev_spec: str = "", max_nics: int = 8) -> List[Tuple[int, RdmaInfo]]:
    if max_nics <= 0:
        return []
    sp = dev_spec.strip()
    devs = [d.strip() for d in sp.split(",") if d.strip()] if sp else list_devs()
    if not devs and not sp:
        one = open_ctx("")
        return [one] if one is not None else []
    return [c for d in devs[:max_nics] for c in (open_ctx(d),) if c is not None]


def reg_mr(ctx_ptr: int, addr: int, length: int, lw: bool = False, rr: bool = False):
    if not ctx_ptr or _LIB is None or addr == 0 or length <= 0:
        return 0, 0, 0, 22
    fl = (MR_LOCAL_WRITE if lw else 0) | (MR_REMOTE_READ if rr else 0)
    lk, rk, err, by = _U32(0), _U32(0), _c.c_int(0), _c.byref
    p = _LIB.ckpt_rdma_reg_mr(ctx_ptr, addr, length, fl, by(lk), by(rk), by(err))
    return (int(p or 0), int(lk.value), int(rk.value), int(err.value))


def qp_create(ctx_ptr: int, info: RdmaInfo) -> Optional[Tuple[int, Dict[str, Any]]]:
    if not ctx_ptr or _LIB is None:
        return None
    qp, psn = _U32(0), _U32(0)
    ptr = _LIB.ckpt_rdma_qp_create(ctx_ptr, _c.byref(qp), _c.byref(psn))
    if not ptr:
        return None
    hs = {"qpn": int(qp.value), "psn": int(psn.value), "lid": int(info.lid)}
    hs["gid"], hs["mtu"] = info.gid_hex, int(info.active_mtu)
    hs["dev"] = info.device_name
    return int(ptr), hs


def qp_connect(qp_ptr: int, peer: Dict[str, Any]) -> None:
    if not qp_ptr or _LIB is None:
        raise OSError("RDMA QP closed")
    gid_b = bytes.fromhex(str(peer["gid"]))
    if len(gid_b) != 16:
        raise ValueError(f"invalid GID length: {len(gid_b)}")
    lid = int(peer["lid"]) if "lid" in peer else 0
    mtu = int(peer["mtu"]) if "mtu" in peer else 0
    arr = (_U8 * 16).from_buffer_copy(gid_b)
    qpn, psn = int(peer["qpn"]), int(peer["psn"])
    rc = _LIB.ckpt_rdma_qp_connect(qp_ptr, qpn, psn, lid, arr, mtu)
    if rc != 0:
        raise OSError(f"ckpt_rdma_qp_connect failed: rc={rc}")


def qp_read(qp_ptr: int, la: int, lk: int, ra: int, rk: int, n: int, tmo: int) -> None:
    if not qp_ptr or _LIB is None:
        raise OSError("RDMA QP closed")
    rc = _LIB.ckpt_rdma_read(qp_ptr, la, lk, ra, rk, n, tmo)
    if rc != 0:
        raise OSError(f"ckpt_rdma_read failed: rc={rc}")


def qp_read_multi(ops: Sequence[Tuple[int, int, int, int, int, int]], tmo: int) -> None:
    n = len(ops)
    if n <= 1:
        if n == 1:
            qp_read(*ops[0], tmo)
        return
    if _LIB is None or any(not o[0] for o in ops):
        raise OSError("RDMA QP closed")
    ts = (_c.c_void_p, _U64, _U32, _U64, _U32, _U32)
    arrs = [(t * n)(*[o[i] for o in ops]) for i, t in enumerate(ts)]
    rc = _LIB.ckpt_rdma_read_multi(*arrs, n, tmo)
    if rc != 0:
        raise OSError(f"ckpt_rdma_read_multi failed: rc={rc}")
