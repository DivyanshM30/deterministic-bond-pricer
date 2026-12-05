"""Thin CLI entry point for the Yubi bond pricing engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from yubi_bonds.errors import YubiBondError
from yubi_bonds.io import load_json_file, price_portfolio, to_canonical_json, to_csv_string
from yubi_bonds.sample_data import generate_sample_portfolio_dict


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Yubi Bond Pricing Engine CLI")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--sample",
        action="store_true",
        help="Run end-to-end pricing on the seeded sample portfolio.",
    )
    group.add_argument(
        "--input",
        type=str,
        help="Path to portfolio JSON input file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write output (defaults to stdout).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "csv"),
        default="json",
        help="Output serialization format (default: json).",
    )
    parser.add_argument(
        "--mode",
        choices=("ref", "fast"),
        default="ref",
        help="Pricing engine mode: exact Decimal 'ref' or vectorised NumPy 'fast'.",
    )
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Include full cash-flow schedules in JSON output (ref mode).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.sample and args.input is None:
        parser.print_help()
        return 0

    try:
        raw_portfolio = (
            generate_sample_portfolio_dict(n_bonds=12, seed=42)
            if args.sample
            else load_json_file(args.input)
        )
        result = price_portfolio(
            raw_portfolio,
            mode=args.mode,
            include_schedule=args.schedule,
        )
        rendered = (
            to_canonical_json(result)
            if args.format == "json"
            else to_csv_string(result)
        )
    except (YubiBondError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.output:
        Path(args.output).write_text(rendered + ("\n" if not rendered.endswith("\n") else ""), encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
