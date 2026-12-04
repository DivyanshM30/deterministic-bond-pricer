"""Benchmark harness stub (implemented in Phase 4)."""

from __future__ import annotations

import json
import platform
import sys

import numpy as np


def main() -> int:
    """Print environment info and stub status."""
    payload = {
        "status": "stub_ok",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
