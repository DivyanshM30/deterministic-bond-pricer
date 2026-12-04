"""Phase 0 smoke tests for package layout, CLI stub, and benchmark stub."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_import_package() -> None:
    import yubi_bonds

    assert yubi_bonds.__version__ == "0.1.0"


def test_cli_sample_stub() -> None:
    from yubi_bonds.cli import main

    assert main(["--sample"]) == 0


def test_benchmark_stub() -> None:
    from yubi_bonds.benchmark import main

    assert main() == 0


def test_subprocess_cli_smoke() -> None:
    root = Path(__file__).resolve().parent.parent
    env = {"PYTHONPATH": str(root / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "yubi_bonds.cli", "--sample"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert '"status": "stub_ok"' in proc.stdout
