#!/usr/bin/env python3
"""Offline tests for tools/verify_onnx_gpu.py (no GPU, no model download needed)."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

try:
    import verify_onnx_gpu as v
except ImportError as e:  # numpy missing in this interpreter
    raise unittest.SkipTest(f"verify_onnx_gpu needs numpy: {e}")

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "verify_onnx_gpu.py")


def adapter(vendor: int, flags: int = 0) -> SimpleNamespace:
    return SimpleNamespace(VendorId=vendor, Flags=flags)


def kernel(name: str, provider: str) -> dict:
    return {"cat": "Node", "name": f"{name}_kernel_time", "args": {"op_name": "Conv", "provider": provider}}


class DmlAdapterTests(unittest.TestCase):
    def test_picks_the_nvidia_adapter_behind_other_gpus(self) -> None:
        adapters = [adapter(0x1002), adapter(0x1002), adapter(0x10DE), adapter(0x1414, flags=0x2)]
        self.assertEqual(v.pick_dml_adapter(adapters, None), 2)

    def test_no_nvidia_adapter_gives_none(self) -> None:
        self.assertIsNone(v.pick_dml_adapter([adapter(0x1002), adapter(0x1414, flags=0x2)], None))

    def test_requested_index_wins_and_is_range_checked(self) -> None:
        adapters = [adapter(0x1002), adapter(0x10DE)]
        self.assertEqual(v.pick_dml_adapter(adapters, 0), 0)
        self.assertIsNone(v.pick_dml_adapter(adapters, 2))


class PlacementTests(unittest.TestCase):
    def test_counts_each_node_once_per_provider(self) -> None:
        events = [
            kernel("conv1", "DmlExecutionProvider"),
            kernel("conv1", "DmlExecutionProvider"),
            kernel("shape", "CPUExecutionProvider"),
            {"cat": "Session", "name": "model_run"},
        ]
        counts = v.node_placement(events)
        self.assertEqual(counts["DmlExecutionProvider"], 1)
        self.assertEqual(counts["CPUExecutionProvider"], 1)

    def test_cpu_only_placement_leaves_the_gpu_at_zero(self) -> None:
        counts = v.node_placement([kernel("conv1", "CPUExecutionProvider"), kernel("fc", "CPUExecutionProvider")])
        self.assertEqual(counts["CUDAExecutionProvider"], 0)


class ArgumentTests(unittest.TestCase):
    def run_script(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, timeout=120)

    def test_non_positive_runs_are_rejected_before_any_work(self) -> None:
        for runs in ("0", "-3"):
            r = self.run_script("--model", "does-not-exist.onnx", "--runs", runs)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("--runs must be at least 1", r.stderr)


if __name__ == "__main__":
    unittest.main()
