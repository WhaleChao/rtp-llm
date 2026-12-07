"""Check the FlexLB JVM heap selected from container limits and explicit overrides."""

import os
from pathlib import Path
import subprocess
import unittest


SETENV = Path(__file__).resolve().parents[1] / "environment/common/bin/setenv.sh"


def jvm_sizes(container_mb, **overrides):
    result = subprocess.run(
        [
            "bash",
            "-ec",
            'source "$1"; configure_jvm_memory "$2"; '
            'echo "$SERVICE_JVM_XMS $SERVICE_JVM_XMX $maxDirectMemory"',
            "test",
            str(SETENV),
            str(container_mb),
        ],
        env={"PATH": os.defpath, "SETENV_SETTED": "true", **overrides},
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return result.stdout.strip().split()


class JvmMemoryTest(unittest.TestCase):
    def test_default_heap_across_container_profiles(self):
        for container, heap in [
            (2048, 1310),
            (16383, 10485),
            (16384, 10485),
            (16385, 11265),
            (24576, 15728),
            (24577, 18432),
            (32768, 20971),
            (32769, 25601),
            (40960, 32768),
            (256000, 163840),
        ]:
            with self.subTest(container_mb=container):
                direct = (container - heap) // 2
                self.assertEqual(
                    jvm_sizes(container), [f"{heap}m", f"{heap}m", f"{direct}m"]
                )

    def test_explicit_direct_memory_limits_default_heap(self):
        self.assertEqual(
            jvm_sizes(40960, FLEXLB_JVM_MAX_DIRECT="8g"), ["26624m", "26624m", "8g"]
        )

    def test_direct_memory_follows_explicit_max_heap(self):
        self.assertEqual(jvm_sizes(40960, FLEXLB_JVM_XMX="4g"), ["4g", "4g", "18432m"])

    def test_explicit_initial_heap_does_not_change_direct_memory(self):
        self.assertEqual(jvm_sizes(40960, FLEXLB_JVM_XMS="4g"), ["4g", "32768m", "4096m"])

    def test_oversized_overrides_are_rejected(self):
        with self.assertRaises(subprocess.CalledProcessError):
            jvm_sizes(40960, FLEXLB_JVM_XMX="32g", FLEXLB_JVM_MAX_DIRECT="8g")
