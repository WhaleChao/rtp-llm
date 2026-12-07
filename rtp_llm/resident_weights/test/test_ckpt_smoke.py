"""Live-daemon tp=2 Engine smoke test verifying cold fill, warm hit, and peer-kill fail-open."""

import json
import logging
import os
import shutil
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

from rtp_llm.resident_weights.ckpt_store import CkptCacheDaemon
from rtp_llm.resident_weights.test._ckpt_test_util import (
    start_4node_cluster,
    stop_daemons,
    sum_pool_stats,
)
from rtp_llm.test.utils.maga_server_manager import MagaServerManager

_MODEL_PATH = "/mnt/nas1/hf/Qwen2.5-0.5B-Instruct"
_PROMPT = (
    "Which recommended Flask alternative is most similar to Django North in syntax?"
)
_EXPECTED = " Flask is a lightweight web framework for Python, and"


def _env_opt(key: str, default: str = "") -> str:
    return os.environ[key] if key in os.environ else default


def _server_env(world_size: int) -> Dict[str, str]:
    cur = _env_opt("PYTHONPATH") or str(Path(__file__).resolve().parents[3])
    return {
        "WORLD_SIZE": str(world_size),
        "FLASHINFER_DISABLE_VERSION_CHECK": "1",
        "PATH": os.pathsep.join(
            filter(None, ("/usr/local/cuda/bin", _env_opt("PATH")))
        ),
        "PYTHONPATH": os.pathsep.join(
            str(Path(p).absolute()) if p else p for p in cur.split(os.pathsep)
        ),
    }


def _query_greedy(port: int, timeout_s: float = 120.0) -> str:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/",
        data=json.dumps(
            {
                "prompt": _PROMPT,
                "generate_config": {"max_new_tokens": 10, "top_k": 1, "top_p": 0.0},
                "yield_generator": False,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    last_err, deadline = None, time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                val = json.loads(resp.read().decode("utf-8"))["response"]
            return val[0] if type(val) is list else str(val)
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last_err = exc
            time.sleep(0.5)
    raise AssertionError(f"query timed out on port {port}: {last_err}")


class CkptCacheTp2SmokeTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls) -> None:
        from rtp_llm.test.utils import maga_server_manager

        while maga_server_manager.long_live_port_locks:
            maga_server_manager.long_live_port_locks.pop().__exit__(None, None, None)

    def setUp(self) -> None:
        logging.basicConfig(level=logging.INFO, force=True)
        self.tmpdir = tempfile.mkdtemp(prefix="ckpt_tp2_smoke_")
        self.daemons: List[CkptCacheDaemon] = []
        self.peers_file = None
        self.server: MagaServerManager | None = None
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        if self.server is not None:
            try:
                self.server.stop_server()
            finally:
                self.server = None
        stop_daemons(self.daemons, self.peers_file)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _boot_and_query(self, sock0: str, phase: str) -> float:
        work_dir = (
            Path(_env_opt("TEST_UNDECLARED_OUTPUTS_DIR") or "/tmp")
            / f"ckpt_tp2_{phase}"
        )
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        prev = _env_opt("MAGA_SERVER_WORK_DIR") or None
        os.environ["MAGA_SERVER_WORK_DIR"] = str(work_dir)
        base = _env_opt("SMOKE_ARGS", "--warm_up 0 --act_type FP16 --tp_size 2")
        self.server = MagaServerManager(
            env_args=_server_env(2),
            port=None,
            process_file_name=f"process_tp2_{phase}.log",
            smoke_args_str=f"{base} --ckpt_cache_socket {sock0}",
        )
        t0 = time.perf_counter()
        try:
            self.assertTrue(
                self.server.start_server(
                    _MODEL_PATH, "qwen_2", _MODEL_PATH, timeout=600
                )
            )
            boot_s = time.perf_counter() - t0
            self.assertEqual(_query_greedy(self.server.port), _EXPECTED)
            return boot_s
        finally:
            if self.server is not None:
                self.server.stop_server()
                self.server = None
            (
                os.environ.update({"MAGA_SERVER_WORK_DIR": prev})
                if prev is not None
                else os.environ.pop("MAGA_SERVER_WORK_DIR", None)
            )

    def test_tp2_cold_warm_and_peer_kill_resilience(self):
        if not os.path.isdir(_MODEL_PATH):
            self.skipTest(f"{_MODEL_PATH} not mounted")
        sockets, nodes, self.peers_file = start_4node_cluster(
            self.tmpdir,
            self.daemons,
            max_cache_bytes=1 << 30,
            chunk_threshold_bytes=256 << 20,
            sub_chunk_bytes=128 << 20,
            prefix="s",
        )
        keys = ("cold_fills", "local_hits", "remote_hits")
        cold_s = self._boot_and_query(sockets[0], "cold")
        st1 = sum_pool_stats(nodes, keys)
        p1_hits = st1["local_hits"] + st1["remote_hits"]
        self.assertGreater(st1["cold_fills"], 0)
        self.assertGreater(p1_hits, 0)

        warm_s = self._boot_and_query(sockets[0], "warm")
        st2 = sum_pool_stats(nodes, keys)
        d_fills, d_hits = (
            st2["cold_fills"] - st1["cold_fills"],
            (st2["local_hits"] + st2["remote_hits"]) - p1_hits,
        )
        self.assertEqual(d_fills, 0)
        self.assertGreater(d_hits, 0)

        nodes[2].stop()
        time.sleep(0.2)
        chaos_s = self._boot_and_query(sockets[0], "peer_kill")
        print(
            f"[ckpt_cache_tp2_smoke] cold_boot_s={cold_s:.2f}s warm_boot_s={warm_s:.2f}s "
            f"chaos_boot_s={chaos_s:.2f}s phase1_fills={st1['cold_fills']} "
            f"phase1_hits={p1_hits} phase2_delta_fills={d_fills} phase2_delta_hits={d_hits}",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
