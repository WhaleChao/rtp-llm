"""Shared helpers for Host-RAM ckpt cache tests (stdlib at import time)."""

import hashlib
import os
import secrets
import shutil
import tempfile
import time
import unittest
import uuid
from rtp_llm.resident_weights.ckpt_store import CkptCacheDaemon, make_peer


def unique_socket(pfx: str) -> str:
    return f"ckpt_ut_{pfx}_{os.getpid()}_{uuid.uuid4().hex[:8]}"


def write_bytes(path: str, data: bytes) -> str:
    with open(path, "wb") as f:
        f.write(data)
    return path


def wait_ring_size(d: CkptCacheDaemon, want: int, tmo: float = 3.0) -> None:
    dl = time.monotonic() + tmo
    while time.monotonic() < dl and len(d._active_ring(True)) != want:
        time.sleep(0.05)


def make_daemon(sock: str, **kw) -> CkptCacheDaemon:
    kw.setdefault("advertise_host", "127.0.0.1")
    kw.setdefault("max_cache_bytes", 4 << 20)
    kw.setdefault("heartbeat_interval_s", 0.15)
    return CkptCacheDaemon(sock, "127.0.0.1", kw.pop("listen_port", 0), **kw)


peer_dict = lambda h, p, pid="": make_peer(pid or f"{h}:{p}", h, p, 100, 0, 100)


def start_4node_cluster(tmp: str, ds, **opts):
    tok = opts.pop("auth_token", "") or secrets.token_hex(16)
    roots = tuple(opts.pop("allowed_roots", ())) or (tmp, "/mnt/nas1")
    pfx = opts.pop("prefix", "n")
    opts.setdefault("peer_dead_timeout_s", 0.8)
    socks = [unique_socket(f"{pfx}{i}") for i in range(4)]
    nodes = [make_daemon(s, auth_token=tok, allowed_roots=roots, **opts) for s in socks]
    [d.start() or ds.append(d) for d in nodes]
    peers = [("127.0.0.1", n.bound_port) for n in nodes]
    for d in nodes:
        d._static_peers = list(peers)
        d._probe_peers_once()
    wait_ring_size(nodes[0], 4, 3.0)
    return socks, nodes


sum_pool_stats = lambda ns, ks: {k: sum(int(n.pool.stats()[k]) for n in ns) for k in ks}


def stop_daemons(ds) -> None:
    for d in ds:
        try:
            d.stop()
        except Exception:
            pass
    ds.clear()


class CkptTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir, self.daemons = tempfile.mkdtemp(prefix="ckpt_ut_"), []

    def tearDown(self) -> None:
        stop_daemons(self.daemons)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    wb = lambda s, n, d: write_bytes(os.path.join(s.tmpdir, n), d)
    c4 = lambda s, **kw: start_4node_cluster(s.tmpdir, s.daemons, **kw)


def tensor_sig(t):
    import torch

    u = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return tuple(t.shape), t.dtype, hashlib.blake2b(u, digest_size=16).hexdigest()


def build_torch_sample_shards(d: str, eshape):
    import json
    import safetensors.torch
    import torch

    os.makedirs(d, exist_ok=True)
    ts = {
        "embed": torch.randn(*eshape, dtype=torch.bfloat16),
        "w_f32": torch.randn(4, 6, dtype=torch.float32),
        "w_i64": torch.arange(12, dtype=torch.int64).reshape(3, 4),
        "w_bool": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
        "w_empty": torch.empty((0, 4), dtype=torch.bfloat16),
        "layers.0.moe.w": torch.arange(4096, dtype=torch.bfloat16).reshape(4, 32, 32),
    }
    if "float8_e4m3fn" in vars(torch):
        ts["w_fp8"] = torch.randn(32, 32).to(torch.float8_e4m3fn)
    ks = list(ts)
    s0, s1 = {k: ts[k] for k in ks[:3]}, {k: ts[k] for k in ks[3:]}
    p0, p1 = os.path.join(d, "p0.safetensors"), os.path.join(d, "p1.safetensors")
    safetensors.torch.save_file(s0, p0)
    safetensors.torch.save_file(s1, p1)
    wm = {**{k: "p0.safetensors" for k in s0}, **{k: "p1.safetensors" for k in s1}}
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    return ts, [p0, p1]
