"""Thin CLI entry point for the Yubi bond pricing engine."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    parser = argparse.ArgumentParser(description="Yubi Bond Pricing Engine CLI")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run end-to-end pricing on the seeded sample portfolio.",
    )
    args = parser.parse_args(argv)
    if args.sample:
        print(json.dumps({"status": "stub_ok"}, sort_keys=True))
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
