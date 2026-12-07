"""Shared test helpers for Host-RAM checkpoint cache tests (pure-stdlib at import time)."""

import os
import secrets
import time
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

from rtp_llm.resident_weights.ckpt_store import CkptCacheDaemon


def unique_socket(prefix: str) -> str:
    return f"ckpt_cache_ut_{prefix}_{os.getpid()}_{uuid.uuid4().hex[:8]}"


def write_bytes(path: str, data: bytes) -> str:
    with open(path, "wb") as f:
        f.write(data)
    return path


def wait_ring_size(
    daemon: CkptCacheDaemon, expected: int, timeout_s: float = 3.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if len(daemon._active_ring(distributed=True)) == expected:
            return
        time.sleep(0.05)


def start_4node_cluster(
    tmpdir: str,
    daemons: List[CkptCacheDaemon],
    *,
    max_cache_bytes: int,
    chunk_threshold_bytes: int,
    sub_chunk_bytes: int,
    prefix: str = "n",
    peer_dead_timeout_s: float = 0.8,
    auth_token: str = "",
    allowed_roots: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[CkptCacheDaemon], str]:
    peers_file = os.path.join(tmpdir, f"peers_{prefix}_{uuid.uuid4().hex[:6]}.txt")
    write_bytes(peers_file, b"")
    tok = auth_token or secrets.token_hex(16)
    roots = tuple(allowed_roots) if allowed_roots is not None else (tmpdir, "/mnt/nas1")
    sockets = [unique_socket(f"{prefix}{i}") for i in range(4)]
    nodes: List[CkptCacheDaemon] = []
    for i in range(4):
        d = CkptCacheDaemon(
            sockets[i],
            "127.0.0.1",
            0,
            advertise_host="127.0.0.1",
            peers_file=peers_file,
            auth_token=tok,
            allowed_roots=roots,
            max_cache_bytes=max_cache_bytes,
            chunk_threshold_bytes=chunk_threshold_bytes,
            sub_chunk_bytes=sub_chunk_bytes,
            heartbeat_interval_s=0.15,
            peer_dead_timeout_s=peer_dead_timeout_s,
        )
        d.start()
        daemons.append(d)
        nodes.append(d)
    write_bytes(
        peers_file, "".join(f"127.0.0.1:{d.bound_port}\n" for d in nodes).encode()
    )
    wait_ring_size(nodes[0], 4, timeout_s=3.0)
    return sockets, nodes, peers_file


def sum_pool_stats(
    nodes: Sequence[CkptCacheDaemon], keys: Sequence[str]
) -> Dict[str, int]:
    out = {k: 0 for k in keys}
    for n in nodes:
        st = n.pool.stats()
        for k in keys:
            if k in st:
                out[k] += int(st[k])
    return out


def stop_daemons(
    daemons: List[CkptCacheDaemon], peers_file: Optional[str] = None
) -> None:
    for d in daemons:
        try:
            d.stop()
        except Exception:
            pass
    daemons.clear()
    if peers_file:
        try:
            os.unlink(peers_file)
        except OSError:
            pass


def build_torch_sample_shards(ckpt_dir: str, embed_shape: Tuple[int, int]):
    """Build two synthetic safetensors shards (local import keeps `_ckpt_test_util` stdlib-clean)."""
    import json

    import safetensors.torch
    import torch

    os.makedirs(ckpt_dir, exist_ok=True)
    tensors = {
        "embed": torch.randn(*embed_shape, dtype=torch.bfloat16),
        "w_f32": torch.randn(4, 6, dtype=torch.float32),
        "w_f16": torch.randn(4, 6, dtype=torch.float16),
        "w_i64": torch.arange(12, dtype=torch.int64).reshape(3, 4),
        "w_u8": torch.randint(0, 255, (64, 64), dtype=torch.uint8),
        "w_bool": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
        "w_scalar": torch.tensor(3.25, dtype=torch.float32),
        "w_empty": torch.empty((0, 4), dtype=torch.bfloat16),
        "layers.0.moe.w": torch.arange(4 * 32 * 32, dtype=torch.bfloat16).reshape(
            4, 32, 32
        ),
    }
    try:
        fp8_dt = torch.float8_e4m3fn
        tensors["w_fp8"] = torch.randn(64, 64, dtype=torch.float32).to(fp8_dt)
    except AttributeError:
        pass
    keys = list(tensors.keys())
    split = 4
    s0 = {k: tensors[k] for k in keys[:split]}
    s1 = {k: tensors[k] for k in keys[split:]}
    p0, p1 = os.path.join(ckpt_dir, "part-0.safetensors"), os.path.join(
        ckpt_dir, "part-1.safetensors"
    )
    safetensors.torch.save_file(s0, p0)
    safetensors.torch.save_file(s1, p1)
    wmap = {
        **{k: "part-0.safetensors" for k in s0},
        **{k: "part-1.safetensors" for k in s1},
    }
    with open(
        os.path.join(ckpt_dir, "model.safetensors.index.json"), "w", encoding="utf-8"
    ) as f:
        json.dump({"metadata": {}, "weight_map": wmap}, f)
    return tensors, [p0, p1]
