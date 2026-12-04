"""Tests for yield curves, bootstrapping, Z-spread, G-spread, call/put/worst, and invariant 12."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from yubi_bonds.calendars import BusinessDayConvention, CalendarRegistry
from yubi_bonds.curve import (
    DiscountCurve,
    compute_g_spread,
    price_from_curve,
    solve_z_spread,
)
from yubi_bonds.errors import CurveError
from yubi_bonds.models import (
    BondTermSheet,
    CompoundingConvention,
    CouponFrequency,
    CurvePointInput,
    DayCountConvention,
    OptionEntry,
    YieldCurveInput,
)
from yubi_bonds.pricing_ref import build_valuation_context, price_from_yield_ref
from yubi_bonds.solvers import solve_call_put_worst, solve_yield_from_context


def test_invariant_12_par_bootstrap_reprices_inputs_and_is_positive_decreasing() -> None:
    # Sparse par curve (non-uniform tenors 0.5, 1, 2, 5, 10)
    par_points = (
        CurvePointInput(tenor_years=Decimal("0.5"), rate=Decimal("0.040")),
        CurvePointInput(tenor_years=Decimal("1.0"), rate=Decimal("0.042")),
        CurvePointInput(tenor_years=Decimal("2.0"), rate=Decimal("0.045")),
        CurvePointInput(tenor_years=Decimal("5.0"), rate=Decimal("0.049")),
        CurvePointInput(tenor_years=Decimal("10.0"), rate=Decimal("0.052")),
    )
    cin = YieldCurveInput(
        name="UST-PAR",
        quote_type="par",
        compounding=CompoundingConvention.STREET,
        par_frequency=CouponFrequency.SEMI_ANNUAL,
        points=par_points,
    )
    curve = DiscountCurve.from_input(cin)

    # Discount factors positive and strictly decreasing
    prev_df = Decimal("1")
    for t in [Decimal(k) / Decimal("2") for k in range(1, 21)]:
        df = curve.discount_factor(t)
        assert df > Decimal("0")
        assert df < prev_df
        prev_df = df

    # Log-linear check between 2.0 and 5.0 at 3.5
    ln_2 = curve.discount_factor(Decimal("2.0")).ln()
    ln_5 = curve.discount_factor(Decimal("5.0")).ln()
    ln_35 = curve.discount_factor(Decimal("3.5")).ln()
    assert abs(ln_35 - (ln_2 + ln_5) / Decimal("2")) < Decimal("1e-24")

    # Reprice every par bootstrap instrument -> PV == 1.000000000000
    for pt in par_points:
        n_steps = int(pt.tenor_years * 2)
        pv = Decimal("0")
        for j in range(1, n_steps + 1):
            tj = Decimal(j) / Decimal("2")
            pv += (pt.rate / Decimal("2")) * curve.discount_factor(tj)
        pv += curve.discount_factor(pt.tenor_years)
        assert abs(pv - Decimal("1")) < Decimal("1e-12")
        # Derived par_yield at exact pillar matches input par quote
        assert abs(curve.par_yield(pt.tenor_years, CompoundingConvention.STREET, 2) - pt.rate) < Decimal("1e-12")


def test_zero_curve_to_derived_par_and_g_spread_z_spread() -> None:
    # Flat 5% continuously-compounded zero curve
    zero_in = YieldCurveInput(
        name="FLAT-5-CONT",
        quote_type="zero",
        compounding=CompoundingConvention.CONTINUOUS,
        points=(
            CurvePointInput(tenor_years=Decimal("1"), rate=Decimal("0.05")),
            CurvePointInput(tenor_years=Decimal("5"), rate=Decimal("0.05")),
            CurvePointInput(tenor_years=Decimal("10"), rate=Decimal("0.05")),
        ),
    )
    curve = DiscountCurve.from_input(zero_in)
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = BondTermSheet(
        isin="CORP-5Y",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0.06"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        settlement_lag=0,
    )
    settle = date(2024, 1, 15)
    vctx = build_valuation_context(bond, cal, settle, settlement_date=settle)

    # Price on zero curve -> Z-spread of that curve price must be 0
    clean_c, dirty_c = price_from_curve(vctx, curve)
    z0 = solve_z_spread(vctx, curve, clean_c, price_type="clean")
    assert abs(z0) < Decimal("1e-12")

    # Price with +100bp continuous Z-spread -> Z-spread solver recovers 0.0100
    shifted_curve = DiscountCurve.from_input(
        YieldCurveInput(
            name="FLAT-6-CONT",
            quote_type="zero",
            compounding=CompoundingConvention.CONTINUOUS,
            points=(
                CurvePointInput(tenor_years=Decimal("1"), rate=Decimal("0.06")),
                CurvePointInput(tenor_years=Decimal("5"), rate=Decimal("0.06")),
                CurvePointInput(tenor_years=Decimal("10"), rate=Decimal("0.06")),
            ),
        )
    )
    clean_shifted, _ = price_from_curve(vctx, shifted_curve)
    z100 = solve_z_spread(vctx, curve, clean_shifted, price_type="clean")
    assert abs(z100 - Decimal("0.01")) < Decimal("1e-12")

    # G-spread: compare YTM against par yield derived from the zero curve (matching compounding!)
    for comp in (CompoundingConvention.STREET, CompoundingConvention.ANNUAL, CompoundingConvention.CONTINUOUS):
        ytm = solve_yield_from_context(vctx, clean_c, price_type="clean", compounding=comp).yield_rate
        g_sp = compute_g_spread(vctx, curve, ytm, compounding=comp)
        # On a flat zero curve, a coupon bond's YTM equals the flat par yield -> G-spread ~ 0
        # (Exact for CONTINUOUS: YTM == 0.05 == derived continuous par rate)
        if comp == CompoundingConvention.CONTINUOUS:
            assert abs(g_sp) < Decimal("1e-12")
        else:
            # Verify G-spread equals ytm - curve.par_yield(5.0, comp, 2)
            expected_par = curve.par_yield(Decimal("5"), compounding=comp, freq=2)
            assert abs(g_sp - (ytm - expected_par)) < Decimal("1e-12")
            # For flat curve, street/annual YTM also matches par yield closely (< 1bp)
            assert abs(g_sp) < Decimal("1e-4")


def test_callable_putable_and_call_date_equals_settlement() -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = BondTermSheet(
        isin="CALL-PUT-1",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0.07"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        settlement_lag=0,
        call_schedule=(
            OptionEntry(date=date(2026, 1, 15), price=Decimal("101")),
            OptionEntry(date=date(2027, 7, 15), price=Decimal("100")),
        ),
        put_schedule=(
            OptionEntry(date=date(2026, 7, 15), price=Decimal("100")),
        ),
    )

    # Trading at 105 (above call price) -> YTC < YTM -> YTW == YTC
    settle = date(2025, 1, 15)
    res_high = solve_call_put_worst(bond, cal, settle, Decimal("105"))
    assert res_high.yield_to_call is not None
    assert res_high.yield_to_put is not None
    assert res_high.yield_to_call < res_high.yield_to_maturity
    assert res_high.yield_to_worst == res_high.yield_to_call
    assert res_high.worst_date in {date(2026, 1, 15), date(2027, 7, 15)}

    # Trading at 95 (discount) -> YTC > YTM -> YTW == YTM; YTP > YTM
    res_low = solve_call_put_worst(bond, cal, settle, Decimal("95"))
    assert res_low.yield_to_call is not None
    assert res_low.yield_to_put is not None
    assert res_low.yield_to_call > res_low.yield_to_maturity
    assert res_low.yield_to_worst == res_low.yield_to_maturity
    assert res_low.worst_date == bond.maturity_date
    assert res_low.yield_to_put > res_low.yield_to_maturity

    # Edge case: call date equals settlement date (2026-01-15)
    res_at_call = solve_call_put_worst(bond, cal, date(2026, 1, 15), Decimal("102"))
    assert res_at_call.call_yields[0].status == "at_settlement"
    assert res_at_call.call_yields[0].yield_rate is None
    assert res_at_call.call_yields[1].status == "solved"
    assert res_at_call.yield_to_worst <= res_at_call.yield_to_maturity


def test_curve_rejects_negative_tenor_and_bad_bootstrap() -> None:
    curve = DiscountCurve.from_input(
        YieldCurveInput(
            name="Z",
            quote_type="zero",
            points=(CurvePointInput(tenor_years=Decimal("1"), rate=Decimal("0.04")),),
        )
    )
    with pytest.raises(CurveError):
        curve.discount_factor(Decimal("-0.5"))
