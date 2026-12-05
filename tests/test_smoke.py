"""Smoke tests for package metadata, CLI end-to-end sample, and lightweight benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_import_package() -> None:
    import yubi_bonds

    assert yubi_bonds.__version__ == "1.0.0"


def test_cli_sample_smoke() -> None:
    from yubi_bonds.cli import main

    assert main(["--sample"]) == 0


def test_benchmark_smoke() -> None:
    from yubi_bonds.benchmark import run_benchmark

    res = run_benchmark(
        n_bonds=200,
        unique_templates=50,
        n_ref_bonds=50,
        n_ref_solver=10,
        n_latency_samples=20,
        repeats=2,
    )
    assert res["baseline_assumptions"]["portfolio_size"] == 200
    assert res["throughput_bonds_per_sec"]["pricing_speedup_x"]["mean"] > 10.0


def test_subprocess_cli_smoke() -> None:
    root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "yubi_bonds.cli", "--sample"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["total_bonds"] == 12
    assert parsed["priced_count"] == 12
    assert parsed["error_count"] == 0
