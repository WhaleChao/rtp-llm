from __future__ import annotations

import io
import multiprocessing
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import OrderedDict
from unittest.mock import MagicMock, patch

from rtp_llm.config.py_config_modules import GrammarAdmissionConfig
from rtp_llm.dash_sc.inference import grammar_validator as grammar_validator_module
from rtp_llm.dash_sc.inference.core_dump_control import (
    _XGRAMMAR_SANDBOX_CORE_DUMP_ENV,
    _configure_xgrammar_sandbox_core_dump_for_current_process,
)
from rtp_llm.dash_sc.inference.grammar_validator import (
    GrammarCheckOverloaded,
    GrammarCheckTimeout,
    GrammarCheckUnavailable,
    GrammarValidator,
    _compile_exception_reply,
    _CRASH_CIRCUIT_MAX_ENTRIES,
    _DeferredDupFd,
    _enable_worker_faulthandler,
    _format_worker_exitcode,
    _GrammarCheckResult,
    _is_resource_exhaustion,
    _WorkerStatus,
)
from rtp_llm.ops import GrammarConfig


def _crash_with_faulthandler(fault_trace_fd) -> None:
    os.environ[_XGRAMMAR_SANDBOX_CORE_DUMP_ENV] = "0"
    _configure_xgrammar_sandbox_core_dump_for_current_process()
    with os.fdopen(fault_trace_fd.detach(), "wb", buffering=0) as fault_file:
        os.dup2(fault_file.fileno(), 2)
        _enable_worker_faulthandler(fault_file)
        os.kill(os.getpid(), signal.SIGSEGV)


class CompileExceptionReplyTest(unittest.TestCase):
    def test_resource_exhaustion_is_overloaded_and_retires_worker(self) -> None:
        for error in (MemoryError("out of memory"), RuntimeError("std::bad_alloc")):
            self.assertTrue(_is_resource_exhaustion(error))
            status, retire_after_reply, message = _compile_exception_reply(error)
            self.assertIs(status, _WorkerStatus.OVERLOADED)
            self.assertTrue(retire_after_reply)
            self.assertTrue(message)

    def test_compile_errors_are_invalid_regardless_of_message(self) -> None:
        class CompilerError(RuntimeError):
            pass

        errors = (
            RuntimeError("unsupported constraint"),
            RuntimeError("thread creation failed"),
            RuntimeError(),
            CompilerError("internal compiler assertion"),
            ValueError("invalid json schema"),
            TypeError("unsupported type"),
        )
        for error in errors:
            with self.subTest(error=error):
                status, retire_after_reply, message = _compile_exception_reply(error)
                self.assertIs(status, _WorkerStatus.INVALID)
                self.assertFalse(retire_after_reply)
                self.assertEqual(message, str(error) or type(error).__name__)

    def test_other_errors_are_unavailable_regardless_of_message(self) -> None:
        class InvalidGrammarError(Exception):
            pass

        for error in (
            OSError("invalid grammar"),
            InvalidGrammarError("unsupported constraint"),
        ):
            with self.subTest(error=error):
                status, retire_after_reply, message = _compile_exception_reply(error)
                self.assertIs(status, _WorkerStatus.UNAVAILABLE)
                self.assertTrue(retire_after_reply)
                self.assertEqual(message, str(error))

    def test_worker_headroom_respects_inherited_address_space_limit(self) -> None:
        resource = grammar_validator_module.resource
        baseline = 512 << 20
        headroom = 128 << 20
        expected_cap = baseline + headroom
        for inherited, expected in (
            (resource.RLIM_INFINITY, expected_cap),
            (2 * expected_cap, expected_cap),
            (baseline + (32 << 20), baseline + (32 << 20)),
        ):
            with self.subTest(inherited=inherited), patch.object(
                GrammarValidator, "_current_vsz_bytes", return_value=baseline
            ), patch.object(
                resource, "getrlimit", return_value=(inherited, resource.RLIM_INFINITY)
            ), patch.object(
                resource, "setrlimit"
            ) as set_limit:
                GrammarValidator._set_worker_memory_limit(headroom)
                set_limit.assert_called_once_with(
                    resource.RLIMIT_AS, (expected, expected)
                )

    def test_address_space_guard_detects_a_spent_worker(self) -> None:
        validator = GrammarValidator.__new__(GrammarValidator)
        resource = grammar_validator_module.resource
        cap = 1 << 30
        margin = 64 << 20
        for soft, vsz, exhausted in (
            (cap, cap - margin, True),
            (cap, cap - margin - 1, False),
            (resource.RLIM_INFINITY, cap, False),
        ):
            with self.subTest(soft=soft, vsz=vsz), patch.object(
                resource, "getrlimit", return_value=(soft, resource.RLIM_INFINITY)
            ) as get_limit, patch.object(
                GrammarValidator, "_current_vsz_bytes", return_value=vsz
            ):
                self.assertEqual(
                    validator._sandbox_address_space_exhausted(), exhausted
                )
                get_limit.assert_called_once_with(resource.RLIMIT_AS)

    def test_parent_detects_child_at_its_address_space_limit(self) -> None:
        validator = GrammarValidator.__new__(GrammarValidator)
        child = (
            "import resource, sys\n"
            "_, hard = resource.getrlimit(resource.RLIMIT_AS)\n"
            "resource.setrlimit(resource.RLIMIT_AS, (64 << 20, hard))\n"
            "print('ready', flush=True)\n"
            "sys.stdin.read(1)\n"
        )
        with subprocess.Popen(
            [sys.executable, "-S", "-c", child],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            self.assertEqual(proc.stdout.readline(), "ready\n")
            self.assertEqual(validator._address_space_soft_limit(proc.pid), 64 << 20)
            self.assertTrue(validator._sandbox_address_space_exhausted(proc.pid))
        self.assertEqual(proc.returncode, 0)

    def test_parent_handles_unlimited_or_unreadable_child_limit(self) -> None:
        validator = GrammarValidator.__new__(GrammarValidator)
        with patch(
            "builtins.open",
            return_value=io.StringIO(
                "Max address space         unlimited            unlimited            bytes\n"
            ),
        ):
            self.assertEqual(
                validator._address_space_soft_limit(123),
                grammar_validator_module.resource.RLIM_INFINITY,
            )
        with patch("builtins.open", side_effect=FileNotFoundError):
            self.assertFalse(validator._sandbox_address_space_exhausted(123))

    def test_spent_worker_is_retired_even_for_a_grammar_rejection(self) -> None:
        class _FakeConn:
            def __init__(self, messages):
                self._messages = list(messages)
                self.sent = []

            def send(self, payload):
                self.sent.append(payload)

            def recv(self):
                if not self._messages:
                    raise EOFError
                return self._messages.pop(0)

        validator = GrammarValidator.__new__(GrammarValidator)
        validator._worker_fault_file = io.BytesIO()
        validator._backend = object()

        def reject(kind, spec_str):
            raise RuntimeError("unsupported constraint")

        for initial_exhaustion in (True, False):
            with self.subTest(initial_exhaustion=initial_exhaustion):
                validator._compile = MagicMock(side_effect=reject)
                validator._sandbox_address_space_exhausted = MagicMock(
                    side_effect=[False, initial_exhaustion, True]
                )
                conn = _FakeConn([("ebnf", 'root ::= "x"')])
                validator._worker_loop(conn)

                self.assertEqual(
                    validator._compile.call_count, int(not initial_exhaustion)
                )
                self.assertEqual(conn.sent[0], ("__ready__", True))
                status, retire_after_reply, message = conn.sent[1]
                self.assertIs(status, _WorkerStatus.OVERLOADED)
                self.assertTrue(retire_after_reply)
                self.assertIn("address space exhausted", message)

        # A worker that started with a small limit can still serve a small grammar.
        validator._compile = MagicMock()
        validator._sandbox_address_space_exhausted = MagicMock(return_value=True)
        conn = _FakeConn([("ebnf", 'root ::= "x"')])
        validator._worker_loop(conn)
        validator._compile.assert_called_once()
        self.assertEqual(conn.sent[1], (_WorkerStatus.VALID, False, ""))

    def test_native_compiler_caches_a_valid_grammar_when_enabled(self) -> None:
        import xgrammar

        tokenizer = xgrammar.TokenizerInfo(
            [chr(i) for i in range(32, 127)] + ["<eos>"], stop_token_ids=[95]
        )
        for budget in (0, 1 << 30):
            with self.subTest(budget=budget):
                validator = GrammarValidator.__new__(GrammarValidator)
                validator._initialize_compiler(
                    tokenizer.serialize_json(),
                    GrammarConfig(),
                    GrammarAdmissionConfig(compiler_cache_bytes=budget),
                )
                validator._compile("regex", "[a-z]+")
                size = validator._backend.get_cache_size_bytes()
                self.assertEqual(size > 0, budget > 0)
                validator._compile("regex", "[a-z]+")
                self.assertEqual(validator._backend.get_cache_size_bytes(), size)

    def test_sandbox_compiler_budget(self) -> None:
        validator = GrammarValidator.__new__(GrammarValidator)
        admission = GrammarAdmissionConfig()
        self.assertEqual(admission.sandbox_process_memory_limit_mb, 10240)
        xgr = MagicMock()
        with patch.object(GrammarValidator, "_xgrammar", return_value=xgr):
            for configured, effective in (
                (admission.compiler_cache_bytes, 1 << 30),
                (2 << 30, 2 << 30),
                (0, 0),
                (-1, 0),
            ):
                with self.subTest(configured=configured):
                    admission.compiler_cache_bytes = configured
                    validator._initialize_compiler("{}", GrammarConfig(), admission)
                    xgr.GrammarCompiler.assert_called_with(
                        xgr.TokenizerInfo.deserialize_json.return_value,
                        max_threads=8,
                        cache_enabled=effective > 0,
                        cache_limit_bytes=effective,
                    )

    def test_sandbox_pool_size(self) -> None:
        config = GrammarConfig()
        with patch.object(GrammarValidator, "_build_backend"), patch.object(
            GrammarValidator, "_ensure_pool"
        ), patch.object(os, "sched_getaffinity", return_value=set(range(64))):
            for engine_threads, admission, expected in (
                (1, GrammarAdmissionConfig(), 1),
                (1, GrammarAdmissionConfig(sandbox_pool_size=0), 4),
                (32, GrammarAdmissionConfig(sandbox_pool_size=0), 1),
                (32, GrammarAdmissionConfig(sandbox_pool_size=3), 3),
            ):
                with self.subTest(engine_threads=engine_threads, admission=admission):
                    config.num_workers = engine_threads
                    validator = GrammarValidator("{}", config, admission)
                    self.addCleanup(validator.close)
                    self.assertEqual(validator._pool_target, expected)

    def test_thread_creation_resource_error_is_overloaded_and_retires_worker(
        self,
    ) -> None:
        for error in (
            BlockingIOError("Resource temporarily unavailable"),
            RuntimeError("Resource temporarily unavailable"),
        ):
            with self.subTest(error=error):
                self.assertEqual(
                    _compile_exception_reply(error),
                    (_WorkerStatus.OVERLOADED, True, str(error)),
                )

    def test_exit_code_format_includes_signal_name(self) -> None:
        self.assertEqual(
            _format_worker_exitcode(-signal.SIGSEGV),
            "terminated by SIGSEGV (signal 11)",
        )
        self.assertEqual(_format_worker_exitcode(7), "exited with code 7")
        self.assertEqual(_format_worker_exitcode(None), "exit status unavailable")

    def test_fault_trace_dupfd_is_created_only_during_serialization(self) -> None:
        deferred_fd = _DeferredDupFd(17)
        transferred_fd = object()
        with patch.object(
            grammar_validator_module, "DupFd", return_value=transferred_fd
        ) as dup_fd:
            dup_fd.assert_not_called()
            rebuild, args = deferred_fd.__reduce__()

        dup_fd.assert_called_once_with(17)
        self.assertIs(rebuild(*args), transferred_fd)

    def test_spawned_fatal_signal_writes_real_python_traceback(self) -> None:
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryFile(mode="w+b") as fault_file:
            process = context.Process(
                target=_crash_with_faulthandler,
                args=(_DeferredDupFd(fault_file.fileno()),),
            )
            process.start()
            try:
                process.join(timeout=10)
                self.assertFalse(process.is_alive())
                self.assertEqual(process.exitcode, -signal.SIGSEGV)
                fault_file.seek(0)
                fault_trace = fault_file.read().decode("utf-8", errors="replace")
            finally:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=10)

        self.assertIn("Fatal Python error: Segmentation fault", fault_trace)
        self.assertIn("_crash_with_faulthandler", fault_trace)


class GrammarValidatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = GrammarValidator.__new__(GrammarValidator)
        self.validator._check_grammar = MagicMock(return_value=True)
        self.validator._closed = False
        self.validator._crash_circuit_lock = threading.Lock()
        self.validator._crash_circuit = OrderedDict()
        self.validator._pool_lock = threading.Lock()
        self.validator._live = 1
        self.validator._last_spawn_error = ""

    def test_construction_warms_sandbox_pool(self) -> None:
        admission = grammar_validator_module.GrammarAdmissionConfig(sandbox_pool_size=1)
        config = MagicMock(num_workers=1, constrained_json_disable_any_whitespace=False)
        with patch.object(GrammarValidator, "_build_backend"), patch.object(
            GrammarValidator, "_ensure_pool"
        ) as warm_pool:
            validator = GrammarValidator("{}", config, admission)
            self.addCleanup(validator.close)
            warm_pool.assert_called_once_with()

    def test_json_object_allows_object_or_array(self) -> None:
        self.assertTrue(
            self.validator.validate_response_format({"type": "json_object"})
        )
        self.validator._check_grammar.assert_called_once_with(
            "json",
            {"anyOf": [{"type": "object"}, {"type": "array"}]},
        )

    def test_json_schema_preserves_request_schema(self) -> None:
        schema = {"type": "array", "items": {"type": "string"}}
        response_format = {
            "type": "json_schema",
            "json_schema": {"schema": schema},
        }

        self.assertTrue(self.validator.validate_response_format(response_format))
        self.validator._check_grammar.assert_called_once_with("json", schema)

    def test_worker_crash_is_transient_and_reports_signal_and_trace(self) -> None:
        self.validator._queue_timeout_s = 1.0
        self.validator._compile_timeout_s = 1.0
        self.validator._idle = queue.Queue()
        self.validator._ensure_pool = MagicMock()
        self.validator._retire = MagicMock()

        process = MagicMock()
        process.is_alive.return_value = True
        process.exitcode = -signal.SIGSEGV
        connection = MagicMock()
        connection.poll.return_value = True
        connection.recv.side_effect = EOFError
        fault_trace = io.BytesIO(b"xgrammar native stack trace")
        self.validator._idle.put((process, connection, fault_trace))

        with self.assertLogs(
            "rtp_llm.dash_sc.inference.grammar_validator", level="WARNING"
        ) as logs:
            with self.assertRaises(GrammarCheckUnavailable) as context:
                self.validator._compile_in_worker("ebnf", 'root ::= "x"')

        self.assertIn("SIGSEGV (signal 11)", str(context.exception))
        crash_logs = "\n".join(logs.output)
        self.assertIn("worker fatal traceback", crash_logs)
        self.assertIn("xgrammar native stack trace", crash_logs)
        self.assertIn(("ebnf", 'root ::= "x"'), self.validator._crash_circuit)

    def test_crash_circuit_is_keyed_bounded_and_expires(self) -> None:
        with patch.object(grammar_validator_module.time, "monotonic", return_value=100.0):
            for index in range(_CRASH_CIRCUIT_MAX_ENTRIES + 1):
                self.validator._record_native_crash(("ebnf", f"root ::= {index}"))

        self.assertEqual(len(self.validator._crash_circuit), _CRASH_CIRCUIT_MAX_ENTRIES)
        self.assertNotIn(("ebnf", "root ::= 0"), self.validator._crash_circuit)
        active_key = ("ebnf", "root ::= 1")
        with patch.object(grammar_validator_module.time, "monotonic", return_value=109.0):
            with self.assertRaises(GrammarCheckUnavailable):
                self.validator._raise_if_crash_circuit_open(active_key)
            self.validator._raise_if_crash_circuit_open(("ebnf", "different"))
        with patch.object(grammar_validator_module.time, "monotonic", return_value=110.0):
            self.validator._raise_if_crash_circuit_open(active_key)
        self.assertNotIn(active_key, self.validator._crash_circuit)

    def test_retryable_worker_outcomes_have_distinct_types(self) -> None:
        process = MagicMock()
        process.is_alive.return_value = True
        connection = MagicMock()
        connection.poll.return_value = True
        fault_file = io.BytesIO()
        self.validator._queue_timeout_s = 1.0
        self.validator._compile_timeout_s = 1.0
        self.validator._idle = queue.Queue()
        self.validator._ensure_pool = MagicMock()
        self.validator._retire = MagicMock()

        connection.recv.return_value = (
            _WorkerStatus.OVERLOADED,
            True,
            "out of memory",
        )
        self.validator._idle.put((process, connection, fault_file))
        with self.assertRaises(GrammarCheckOverloaded):
            self.validator._compile_in_worker("ebnf", 'root ::= "overload"')

        timeout_connection = MagicMock()
        timeout_connection.poll.return_value = False
        for exhausted, outcome in (
            (False, GrammarCheckTimeout),
            (True, GrammarCheckOverloaded),
        ):
            self.validator._idle.put((process, timeout_connection, io.BytesIO()))
            with self.subTest(exhausted=exhausted), patch.object(
                self.validator,
                "_sandbox_address_space_exhausted",
                return_value=exhausted,
            ) as check, self.assertRaises(outcome):
                self.validator._compile_in_worker("ebnf", 'root ::= "timeout"')
            check.assert_called_once_with(process.pid)

        self.validator._queue_timeout_s = 0.001
        with self.assertRaises(GrammarCheckOverloaded):
            self.validator._compile_in_worker("ebnf", 'root ::= "queue-full"')

        self.validator._live = 0
        self.validator._last_spawn_error = "cannot spawn"
        with self.assertRaises(GrammarCheckUnavailable) as unavailable:
            self.validator._compile_in_worker("ebnf", 'root ::= "pool-down"')
        self.assertNotIsInstance(unavailable.exception, GrammarCheckOverloaded)

    def test_spawn_failure_does_not_block_a_healthy_worker(self) -> None:
        self.validator._queue_timeout_s = 1.0
        self.validator._compile_timeout_s = 1.0
        self.validator._idle = queue.Queue()
        self.validator._ensure_pool = MagicMock()
        self.validator._last_spawn_error = "replacement failed"

        process = MagicMock()
        process.is_alive.return_value = True
        connection = MagicMock()
        connection.poll.return_value = True
        connection.recv.return_value = (_WorkerStatus.VALID, False, "")
        worker = (process, connection, io.BytesIO())
        self.validator._idle.put(worker)

        self.assertTrue(self.validator._compile_in_worker("ebnf", 'root ::= "ok"'))
        self.assertIs(self.validator._idle.get_nowait(), worker)

    def test_worker_startup_timeout_terminates_kills_and_joins(self) -> None:
        self.validator._mp = MagicMock()
        self.validator._worker_tokenizer_info_json = "{}"
        self.validator._worker_grammar_config = MagicMock()
        self.validator._worker_admission_config = MagicMock()
        self.validator._worker_memory_limit_bytes = 0
        self.validator._compile_timeout_s = 0
        self.validator._spawning = 1
        self.validator._replacement_failures = 0
        self.validator._replacement_not_before = 0.0
        self.validator._last_spawn_error = ""

        parent_conn = MagicMock()
        parent_conn.poll.return_value = False
        child_conn = MagicMock()
        process = MagicMock()
        process.is_alive.side_effect = (True, True)
        process.exitcode = None
        self.validator._mp.Pipe.return_value = (parent_conn, child_conn)
        self.validator._mp.Process.return_value = process

        with self.assertLogs(
            "rtp_llm.dash_sc.inference.grammar_validator", level="WARNING"
        ):
            self.assertFalse(self.validator._spawn_one())

        process.start.assert_called_once_with()
        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()
        self.assertGreaterEqual(process.join.call_count, 2)
        parent_conn.close.assert_called_once_with()
        child_conn.close.assert_called_once_with()
        self.assertEqual(self.validator._spawning, 0)
        self.assertEqual(self.validator._replacement_failures, 1)
        self.assertGreater(self.validator._replacement_not_before, 0.0)
        self.assertIn("readiness handshake timed out", self.validator._last_spawn_error)

    def test_replacement_backoff_uses_one_timer(self) -> None:
        self.validator._pool_target = 2
        self.validator._live = 1
        self.validator._spawning = 0
        self.validator._coordinator_running = False
        self.validator._replacement_timer = None
        self.validator._replacement_not_before = 105.0

        timer = MagicMock()
        with patch.object(
            grammar_validator_module.time, "monotonic", return_value=100.0
        ), patch.object(
            grammar_validator_module.threading, "Timer", return_value=timer
        ) as timer_factory:
            self.validator._ensure_pool()
            self.validator._ensure_pool()

        timer_factory.assert_called_once_with(
            5.0, self.validator._replacement_timer_fired
        )
        timer.start.assert_called_once_with()
        self.assertEqual(self.validator._live, 1)
        self.assertEqual(self.validator._spawning, 0)

    def test_close_is_idempotent_and_stops_idle_workers(self) -> None:
        self.validator._close_lock = threading.Lock()
        self.validator._idle = queue.Queue()
        self.validator._pool_target = 1
        self.validator._spawning = 0
        self.validator._coordinator_running = False
        self.validator._coordinator_thread = None
        self.validator._compile_timeout_s = 1.0
        self.validator._replacement_timer = MagicMock()

        process = MagicMock()
        process.is_alive.return_value = False
        connection = MagicMock()
        fault_file = MagicMock()
        self.validator._idle.put((process, connection, fault_file))

        self.validator.close()
        self.validator.close()

        connection.close.assert_called_once_with()
        fault_file.close.assert_called_once_with()
        self.assertTrue(self.validator._closed)
        self.assertEqual(self.validator._pool_target, 0)
        self.assertEqual(self.validator._live, 0)

    def test_only_worker_verdicts_enter_result_cache(self) -> None:
        self.validator._result_cache_max_entries = 4
        self.validator._result_cache_lock = threading.Lock()
        self.validator._result_cache = OrderedDict()
        self.validator._inflight_lock = threading.Lock()
        self.validator._inflight = {}
        self.validator._check_grammar_uncached = MagicMock(
            side_effect=[
                _GrammarCheckResult(False),
                _GrammarCheckResult(False),
                _GrammarCheckResult(False, "invalid grammar", cacheable=True),
            ]
        )

        key = ("ebnf", 'root ::= "x"')
        self.validator._check_grammar_singleflight(*key)
        self.validator._check_grammar_singleflight(*key)
        self.assertEqual(self.validator._check_grammar_uncached.call_count, 2)

        deterministic_key = ("ebnf", 'root ::= "y"')
        first = self.validator._check_grammar_singleflight(*deterministic_key)
        second = self.validator._check_grammar_singleflight(*deterministic_key)
        self.assertEqual(first, second)
        self.assertEqual(self.validator._check_grammar_uncached.call_count, 3)


if __name__ == "__main__":
    unittest.main()
