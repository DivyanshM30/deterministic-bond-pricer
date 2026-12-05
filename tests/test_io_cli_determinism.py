"""Tests for portfolio I/O, mixed valid/invalid batch handling, CSV, and Invariant 10 determinism."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bonds.cli import main as cli_main
from yubi_bonds.io import canonical_sha256, price_portfolio, to_canonical_json, to_csv_string
from yubi_bonds.sample_data import generate_sample_portfolio_dict


def test_mixed_valid_and_invalid_batch_isolates_errors() -> None:
    portfolio = generate_sample_portfolio_dict(n_bonds=3, seed=7)
    # Inject a contradictory bond (maturity <= issue) and an unknown-calendar bond
    portfolio["bonds"].append(
        {
            "term_sheet": {
                "isin": "BAD-MATURITY",
                "issue_date": "2026-01-01",
                "maturity_date": "2025-01-01",
                "coupon_rate": "0.05",
                "coupon_frequency": "semi",
                "day_count": "30/360 US",
            },
            "yield_rate": "0.05",
        }
    )
    portfolio["bonds"].append(
        {
            "term_sheet": {
                "isin": "BAD-CALENDAR",
                "issue_date": "2024-01-01",
                "maturity_date": "2028-01-01",
                "coupon_rate": "0.05",
                "coupon_frequency": "semi",
                "day_count": "30/360 US",
                "calendar_name": "MARS_EXCHANGE",
            },
            "yield_rate": "0.05",
        }
    )

    out = price_portfolio(portfolio, mode="ref", include_schedule=True)
    assert out["total_bonds"] == 5
    assert out["priced_count"] == 3
    assert out["error_count"] == 2
    assert out["results"][0]["status"] == "ok"
    assert "cash_flows" in out["results"][0]
    assert out["results"][3]["isin"] == "BAD-MATURITY"
    assert out["results"][3]["status"] == "error"
    assert out["results"][3]["error_code"] == "VALIDATION_ERROR"
    assert out["results"][4]["isin"] == "BAD-CALENDAR"
    assert out["results"][4]["error_code"] == "CALENDAR_ERROR"

    # CSV export includes both priced rows and error rows cleanly
    csv_text = to_csv_string(out)
    lines = csv_text.strip().splitlines()
    assert len(lines) == 6  # header + 5 bonds


def test_invariant_10_cross_process_sha256_determinism(tmp_path: Path) -> None:
    portfolio = generate_sample_portfolio_dict(n_bonds=8, seed=42)
    in_file = tmp_path / "portfolio.json"
    in_file.write_text(json.dumps(portfolio, sort_keys=True), encoding="utf-8")

    root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")

    hashes: list[str] = []
    for mode in ("ref", "ref"):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "yubi_bonds.cli",
                "--input",
                str(in_file),
                "--mode",
                mode,
                "--schedule",
            ],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        hashes.append(hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest())

    assert hashes[0] == hashes[1]

    # Also test fast mode CLI + file output
    out_csv = tmp_path / "out.csv"
    assert cli_main(["--input", str(in_file), "--mode", "fast", "--format", "csv", "--output", str(out_csv)]) == 0
    assert out_csv.exists()
    assert len(out_csv.read_text(encoding="utf-8").strip().splitlines()) == 9


@given(seed=st.integers(min_value=1, max_value=10_000), n_bonds=st.integers(min_value=1, max_value=6))
@settings(max_examples=20, deadline=None)
def test_property_invariant_10_determinism(seed: int, n_bonds: int) -> None:
    p = generate_sample_portfolio_dict(n_bonds=n_bonds, seed=seed)
    out1 = price_portfolio(p, mode="ref", include_schedule=True)
    out2 = price_portfolio(p, mode="ref", include_schedule=True)
    assert canonical_sha256(out1) == canonical_sha256(out2)
    assert to_canonical_json(out1) == to_canonical_json(out2)
