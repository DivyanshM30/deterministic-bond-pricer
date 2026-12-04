"""Pytest configuration ensuring src/ is importable without editable install."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def pytest_configure(config) -> None:
    """Register custom markers without adding extra root config files."""
    config.addinivalue_line("markers", "slow: long-running stress or large parity tests")

