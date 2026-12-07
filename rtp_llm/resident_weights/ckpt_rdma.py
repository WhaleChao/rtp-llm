"""Pure-stdlib ctypes wrapper for `_ckpt_rdma.so` (1-sided RDMA Read + safe TCP fallback)."""

import ctypes
import os
from typing import Any, Dict, Optional

MR_LOCAL_WRITE = 1
MR_REMOTE_READ = 2


class RdmaInfo(ctypes.Structure):
    _fields_ = [
        ("dev_name", ctypes.c_char * 64),
        ("gid", ctypes.c_uint8 * 16),
        ("lid", ctypes.c_uint16),
        ("port_num", ctypes.c_uint8),
        ("active_mtu", ctypes.c_uint8),
        ("link_layer", ctypes.c_uint8),
        ("gid_index", ctypes.c_uint8),
        ("max_rd_atomic", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]

    @property
    def device_name(self) -> str:
        return self.dev_name.decode("utf-8", errors="replace")

    @property
    def gid_hex(self) -> str:
        return bytes(self.gid).hex()


def _load_library() -> Optional[ctypes.CDLL]:
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "_ckpt_rdma.so")
    ]
    try:
        import importlib.util

        spec = importlib.util.find_spec("rtp_ckpt_cache")
        if spec and spec.origin:
            candidates.append(
                os.path.join(os.path.dirname(spec.origin), "_ckpt_rdma.so")
            )
    except Exception:
        pass
    for path in candidates:
        if os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                lib.ckpt_rdma_mmap_ro.argtypes = [ctypes.c_int, ctypes.c_size_t]
                lib.ckpt_rdma_mmap_ro.restype = ctypes.c_uint64
                lib.ckpt_rdma_mmap_priv_rw.argtypes = [ctypes.c_int, ctypes.c_size_t]
                lib.ckpt_rdma_mmap_priv_rw.restype = ctypes.c_uint64
                lib.ckpt_rdma_munmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
                lib.ckpt_rdma_munmap.restype = None
                lib.ckpt_rdma_open.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(RdmaInfo),
                ]
                lib.ckpt_rdma_open.restype = ctypes.c_void_p
                lib.ckpt_rdma_close.argtypes = [ctypes.c_void_p]
                lib.ckpt_rdma_close.restype = None
                lib.ckpt_rdma_reg_mr.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_int),
                ]
                lib.ckpt_rdma_reg_mr.restype = ctypes.c_void_p
                lib.ckpt_rdma_dereg_mr.argtypes = [ctypes.c_void_p]
                lib.ckpt_rdma_dereg_mr.restype = None
                lib.ckpt_rdma_qp_create.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.ckpt_rdma_qp_create.restype = ctypes.c_void_p
                lib.ckpt_rdma_qp_connect.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint16,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint8,
                ]
                lib.ckpt_rdma_qp_connect.restype = ctypes.c_int
                lib.ckpt_rdma_read.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    ctypes.c_uint32,
                    ctypes.c_uint64,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_int,
                ]
                lib.ckpt_rdma_read.restype = ctypes.c_int
                lib.ckpt_rdma_qp_destroy.argtypes = [ctypes.c_void_p]
                lib.ckpt_rdma_qp_destroy.restype = None
                return lib
            except OSError:
                continue
    return None


_LIB: Optional[ctypes.CDLL] = _load_library()


def is_library_loaded() -> bool:
    return _LIB is not None


def mmap_ro(fd: int, length: int) -> int:
    return int(_LIB.ckpt_rdma_mmap_ro(fd, length)) if _LIB is not None else 0


def mmap_priv_rw(fd: int, length: int) -> int:
    return int(_LIB.ckpt_rdma_mmap_priv_rw(fd, length)) if _LIB is not None else 0


def munmap(addr: int, length: int) -> None:
    if _LIB is not None and addr and length > 0:
        _LIB.ckpt_rdma_munmap(addr, length)


class RdmaMr:
    def __init__(self, ptr: int, addr: int, length: int, lkey: int, rkey: int) -> None:
        self._ptr = ptr
        self.addr = addr
        self.length = length
        self.lkey = lkey
        self.rkey = rkey

    def close(self) -> None:
        if self._ptr and _LIB is not None:
            _LIB.ckpt_rdma_dereg_mr(self._ptr)
            self._ptr = 0


class RdmaQp:
    def __init__(self, ptr: int, qpn: int, psn: int, info: RdmaInfo) -> None:
        self._ptr = ptr
        self.qpn = qpn
        self.psn = psn
        self.info = info

    def handshake_dict(self) -> Dict[str, Any]:
        return {
            "qpn": self.qpn,
            "psn": self.psn,
            "lid": int(self.info.lid),
            "gid": self.info.gid_hex,
            "mtu": int(self.info.active_mtu),
        }

    def connect(self, peer: Dict[str, Any]) -> None:
        if not self._ptr or _LIB is None:
            raise OSError("RDMA QP closed")
        gid_bytes = bytes.fromhex(str(peer["gid"]))
        if len(gid_bytes) != 16:
            raise ValueError(f"invalid GID length: {len(gid_bytes)}")
        gid_arr = (ctypes.c_uint8 * 16).from_buffer_copy(gid_bytes)
        rc = _LIB.ckpt_rdma_qp_connect(
            self._ptr,
            int(peer["qpn"]),
            int(peer["psn"]),
            int(peer["lid"]) if "lid" in peer else 0,
            gid_arr,
            int(peer["mtu"]) if "mtu" in peer else 0,
        )
        if rc != 0:
            raise OSError(f"ckpt_rdma_qp_connect failed: rc={rc}")

    def read(
        self, laddr: int, lkey: int, raddr: int, rkey: int, length: int, timeout_ms: int
    ) -> None:
        if not self._ptr or _LIB is None:
            raise OSError("RDMA QP closed")
        rc = _LIB.ckpt_rdma_read(
            self._ptr, laddr, lkey, raddr, rkey, length, timeout_ms
        )
        if rc != 0:
            raise OSError(f"ckpt_rdma_read failed: rc={rc}")

    def close(self) -> None:
        if self._ptr and _LIB is not None:
            _LIB.ckpt_rdma_qp_destroy(self._ptr)
            self._ptr = 0


class RdmaContext:
    def __init__(self, ptr: int, info: RdmaInfo) -> None:
        self._ptr = ptr
        self.info = info
        self.last_reg_errno: int = 0

    @property
    def device_name(self) -> str:
        return self.info.device_name

    def reg_mr(
        self,
        addr: int,
        length: int,
        local_write: bool = False,
        remote_read: bool = False,
    ) -> Optional[RdmaMr]:
        if not self._ptr or _LIB is None or addr == 0 or length <= 0:
            self.last_reg_errno = 22
            return None
        flags = (MR_LOCAL_WRITE if local_write else 0) | (
            MR_REMOTE_READ if remote_read else 0
        )
        lk, rk, err = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_int(0)
        ptr = _LIB.ckpt_rdma_reg_mr(
            self._ptr,
            addr,
            length,
            flags,
            ctypes.byref(lk),
            ctypes.byref(rk),
            ctypes.byref(err),
        )
        self.last_reg_errno = int(err.value)
        if not ptr:
            return None
        return RdmaMr(int(ptr), addr, length, int(lk.value), int(rk.value))

    def create_qp(self) -> Optional[RdmaQp]:
        if not self._ptr or _LIB is None:
            return None
        qpn, psn = ctypes.c_uint32(0), ctypes.c_uint32(0)
        ptr = _LIB.ckpt_rdma_qp_create(self._ptr, ctypes.byref(qpn), ctypes.byref(psn))
        if not ptr:
            return None
        return RdmaQp(int(ptr), int(qpn.value), int(psn.value), self.info)

    def close(self) -> None:
        if self._ptr and _LIB is not None:
            _LIB.ckpt_rdma_close(self._ptr)
            self._ptr = 0


def open_rdma_context(dev_name: str = "") -> Optional[RdmaContext]:
    if _LIB is None:
        return None
    info = RdmaInfo()
    raw = dev_name.encode("utf-8") if dev_name else b""
    ptr = _LIB.ckpt_rdma_open(raw, ctypes.byref(info))
    if not ptr:
        return None
    return RdmaContext(int(ptr), info)
