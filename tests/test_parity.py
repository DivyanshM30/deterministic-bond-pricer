"""Parity tests verifying fast NumPy path matches Decimal reference oracle on 10,000+ bonds."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from yubi_bonds.calendars import CalendarRegistry
from yubi_bonds.curve import DiscountCurve, price_from_curve
from yubi_bonds.errors import ScheduleError
from yubi_bonds.models import CompoundingConvention
from yubi_bonds.pricing_fast import (
    PreparedBatch,
    price_batch_curve_fast,
    price_batch_fast,
    solve_yield_batch_fast,
)
from yubi_bonds.pricing_ref import (
    ValuationContext,
    build_valuation_context,
    price_and_derivatives_from_context,
)
from yubi_bonds.risk import compute_risk_from_context
from yubi_bonds.sample_data import (
    DEFAULT_VALUATION_DATE,
    default_sample_curves,
    generate_random_bonds,
)


def _valid_contexts(n_target: int, seed: int = 42) -> tuple[list[ValuationContext], np.ndarray]:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    # Oversample slightly in case a random date hits a 1-day weekend payment-date collision
    bonds, yields = generate_random_bonds(int(n_target * 1.05) + 50, seed=seed)
    ctxs: list[ValuationContext] = []
    valid_y: list[float] = []
    for b, y in zip(bonds, yields):
        try:
            ctx = build_valuation_context(b, cal, DEFAULT_VALUATION_DATE)
        except ScheduleError:
            continue
        ctxs.append(ctx)
        valid_y.append(float(y))
        if len(ctxs) == n_target:
            break
    assert len(ctxs) == n_target
    return ctxs, np.array(valid_y, dtype=np.float64)


def _run_parity_check(n: int, seed: int) -> dict[str, float]:
    ctxs, y_np = _valid_contexts(n, seed=seed)
    batch = PreparedBatch.from_contexts(ctxs)
    worst_clean = 0.0
    worst_dirty = 0.0
    worst_acc = 0.0

    for comp in (
        CompoundingConvention.STREET,
        CompoundingConvention.ANNUAL,
        CompoundingConvention.CONTINUOUS,
    ):
        fast_res = price_batch_fast(batch, y_np, compounding=comp, compute_risk=True)

        max_clean_err = 0.0
        max_dirty_err = 0.0
        max_acc_err = 0.0
        max_dur_err = 0.0
        max_conv_err = 0.0

        for i, ctx in enumerate(ctxs):
            y_dec = Decimal(str(y_np[i]))
            dirty_ref, _, _ = price_and_derivatives_from_context(ctx, y_dec, comp)
            acc_ref = ctx.accrued_per_100
            clean_ref = dirty_ref - acc_ref

            max_dirty_err = max(max_dirty_err, abs(fast_res.dirty_price[i] - float(dirty_ref)))
            max_clean_err = max(max_clean_err, abs(fast_res.clean_price[i] - float(clean_ref)))
            max_acc_err = max(max_acc_err, abs(fast_res.accrued_interest[i] - float(acc_ref)))

            if i < 500:
                rm = compute_risk_from_context(ctx, y_dec, comp)
                max_dur_err = max(max_dur_err, abs(fast_res.modified_duration[i] - float(rm.modified_duration)))
                max_conv_err = max(max_conv_err, abs(fast_res.convexity[i] - float(rm.convexity)))

        assert max_dirty_err < 1e-9, f"{comp}: dirty parity {max_dirty_err}"
        assert max_clean_err < 1e-9, f"{comp}: clean parity {max_clean_err}"
        assert max_acc_err < 1e-11, f"{comp}: accrued parity {max_acc_err}"
        assert max_dur_err < 1e-9, f"{comp}: mod_dur parity {max_dur_err}"
        assert max_conv_err < 1e-7, f"{comp}: convexity parity {max_conv_err}"
        worst_clean = max(worst_clean, max_clean_err)
        worst_dirty = max(worst_dirty, max_dirty_err)
        worst_acc = max(worst_acc, max_acc_err)

    return {"max_clean_err": worst_clean, "max_dirty_err": worst_dirty, "max_acc_err": worst_acc}


def test_fast_vs_decimal_parity_200_bonds() -> None:
    _run_parity_check(200, seed=101)


@pytest.mark.slow
def test_invariant_1_fast_vs_decimal_parity_10000_bonds() -> None:
    _run_parity_check(10_000, seed=42)


def test_fast_curve_and_batch_yield_solver_parity() -> None:
    ctxs, y_np = _valid_contexts(1000, seed=99)
    batch = PreparedBatch.from_contexts(ctxs)

    # Round-trip fast pricing -> fast batch yield solver
    priced = price_batch_fast(batch, y_np, compounding=CompoundingConvention.STREET, compute_risk=False)
    solved = solve_yield_batch_fast(batch, priced.clean_price, is_clean=True, compounding=CompoundingConvention.STREET)
    assert np.all(solved.converged)
    assert np.max(np.abs(solved.yield_rate - y_np)) < 1e-9

    # Curve pricing parity against Decimal reference
    curve = DiscountCurve.from_input(default_sample_curves()[0])
    fast_clean, fast_dirty = price_batch_curve_fast(batch, curve)
    for i, ctx in enumerate(ctxs):
        ref_clean, ref_dirty = price_from_curve(ctx, curve)
        assert abs(fast_clean[i] - float(ref_clean)) < 1e-9
        assert abs(fast_dirty[i] - float(ref_dirty)) < 1e-9
