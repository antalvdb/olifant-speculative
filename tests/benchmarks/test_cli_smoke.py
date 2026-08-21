"""Smoke tests: verify benchmark CLI scripts are importable and respond to --help."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _help_exits_zero(script):
    result = subprocess.run(
        [sys.executable, script, "--help"],
        capture_output=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr.decode()


def test_run_benchmark_help():
    _help_exits_zero("benchmarks/run_benchmark.py")


def test_run_benchmark_true_help():
    _help_exits_zero("benchmarks/run_benchmark_true.py")


def test_run_benchmark_kv_help():
    _help_exits_zero("benchmarks/run_benchmark_kv.py")


def test_efficiency_help():
    _help_exits_zero("benchmarks/efficiency.py")
