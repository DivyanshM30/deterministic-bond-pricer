"""Tests for Decimal reference pricer, yield solver, risk metrics, and invariants 2-6, 11."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bonds.calendars import BusinessDayConvention, CalendarRegistry
from yubi_bonds.daycount import year_fraction
from yubi_bonds.errors import PricingError, SolverError
from yubi_bonds.models import (
    BondTermSheet,
    CompoundingConvention,
    CouponFrequency,
    DayCountConvention,
    RoundingConfig,
)
from yubi_bonds.pricing_ref import build_valuation_context, price_from_yield_ref
from yubi_bonds.risk import compute_fd_risk, compute_risk, compute_risk_from_context
from yubi_bonds.schedule import generate_schedule
from yubi_bonds.solvers import solve_yield_from_price


def _std_bond(
    *,
    freq: CouponFrequency = CouponFrequency.SEMI_ANNUAL,
    dc: DayCountConvention = DayCountConvention.THIRTY_360_US,
    coupon: Decimal = Decimal("0.06"),
    redemption: Decimal = Decimal("100"),
) -> BondTermSheet:
    return BondTermSheet(
        isin="TEST-BOND",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=coupon,
        coupon_frequency=freq,
        day_count=dc,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        settlement_lag=0,
        redemption_price=redemption,
    )


@pytest.mark.parametrize(
    "freq",
    [
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMI_ANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
    ],
)
@pytest.mark.parametrize("dc", [DayCountConvention.THIRTY_360_US, DayCountConvention.ACT_ACT_ICMA])
def test_invariant_4_par_identity_on_coupon_date(freq: CouponFrequency, dc: DayCountConvention) -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = _std_bond(freq=freq, dc=dc, coupon=Decimal("0.06"))
    sched = generate_schedule(bond, cal)
    # Test on issue date and an interior coupon date
    for settle in (bond.issue_date, sched.periods[1].accrual_start):
        res = price_from_yield_ref(
            bond,
            cal,
            settle,
            Decimal("0.06"),
            compounding=CompoundingConvention.STREET,
            settlement_date=settle,
        )
        assert res.accrued_interest == Decimal("0")
        assert abs(res.unrounded_clean_price - Decimal("100")) < Decimal("1e-18")
        assert res.clean_price == Decimal("100.000000")


@pytest.mark.parametrize("comp", list(CompoundingConvention))
def test_invariant_5_zero_coupon_closed_form(comp: CompoundingConvention) -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = BondTermSheet(
        isin="ZC-1",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0"),
        coupon_frequency=CouponFrequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
        redemption_price=Decimal("105"),
        settlement_lag=0,
    )
    settle = date(2025, 3, 10)
    y = Decimal("0.0525")
    res = price_from_yield_ref(bond, cal, settle, y, compounding=comp, settlement_date=settle)
    t = year_fraction(settle, bond.maturity_date, bond.day_count)
    if comp == CompoundingConvention.CONTINUOUS:
        expected = bond.redemption_price * (-y * t).exp()
    elif comp == CompoundingConvention.ANNUAL:
        expected = bond.redemption_price / ((Decimal("1") + y) ** t)
    else:
        expected = bond.redemption_price / ((Decimal("1") + y / Decimal("2")) ** (Decimal("2") * t))
    assert abs(res.unrounded_dirty_price - expected) < Decimal("1e-20")
    assert res.accrued_interest == Decimal("0")


def test_settlement_edge_cases_and_extreme_yields() -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = _std_bond()

    # On issue date
    res_issue = price_from_yield_ref(bond, cal, bond.issue_date, Decimal("0.06"), settlement_date=bond.issue_date)
    assert res_issue.accrued_interest == Decimal("0")

    # On maturity date
    res_mat = price_from_yield_ref(bond, cal, bond.maturity_date, Decimal("0.06"), settlement_date=bond.maturity_date)
    assert res_mat.accrued_interest == Decimal("0")
    assert res_mat.clean_price == Decimal("100.000000")
    assert res_mat.dirty_price == Decimal("100.000000")
    with pytest.raises(SolverError):
        solve_yield_from_price(bond, cal, bond.maturity_date, Decimal("100"), settlement_date=bond.maturity_date)

    # After maturity date -> must error
    with pytest.raises(PricingError):
        price_from_yield_ref(
            bond, cal, bond.maturity_date + timedelta(days=1), Decimal("0.05"),
            settlement_date=bond.maturity_date + timedelta(days=1),
        )

    # Before issue date -> must error
    with pytest.raises(PricingError):
        price_from_yield_ref(
            bond, cal, bond.issue_date - timedelta(days=1), Decimal("0.05"),
            settlement_date=bond.issue_date - timedelta(days=1),
        )

    # Zero, negative, and 100% yields + round-trip
    for y_test in (Decimal("0"), Decimal("-0.025"), Decimal("-0.10"), Decimal("1.00")):
        p = price_from_yield_ref(bond, cal, date(2025, 4, 1), y_test, settlement_date=date(2025, 4, 1))
        solved = solve_yield_from_price(
            bond, cal, date(2025, 4, 1), p.unrounded_clean_price, settlement_date=date(2025, 4, 1)
        )
        assert abs(solved.yield_rate - y_test) < Decimal("1e-11")

    # Unsolvable target prices raise structured SolverError
    with pytest.raises(SolverError):
        solve_yield_from_price(bond, cal, date(2025, 4, 1), Decimal("-10"), price_type="dirty", settlement_date=date(2025, 4, 1))
    with pytest.raises(SolverError):
        solve_yield_from_price(bond, cal, date(2025, 4, 1), Decimal("1e20"), price_type="dirty", settlement_date=date(2025, 4, 1))


def test_rounding_modes() -> None:
    from yubi_bonds.pricing_ref import round_price

    val = Decimal("100.1234565")
    assert round_price(val, RoundingConfig(price_decimals=6, rounding_mode="ROUND_HALF_UP")) == Decimal("100.123457")
    assert round_price(val, RoundingConfig(price_decimals=6, rounding_mode="ROUND_HALF_EVEN")) == Decimal("100.123456")


@pytest.mark.parametrize("comp", list(CompoundingConvention))
def test_invariant_11_risk_matches_finite_differences(comp: CompoundingConvention) -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = _std_bond(dc=DayCountConvention.ACT_ACT_ICMA)
    settle = date(2025, 4, 10)
    y = Decimal("0.055")
    vctx = build_valuation_context(bond, cal, settle, settlement_date=settle)
    rm = compute_risk_from_context(vctx, y, comp)
    fd_mod, fd_conv, fd_dv01 = compute_fd_risk(vctx, y, comp, bump=Decimal("0.00001"))

    assert abs(rm.modified_duration - fd_mod) < Decimal("1e-7")
    assert abs(rm.convexity - fd_conv) < Decimal("1e-5")
    assert abs(rm.dv01 - fd_dv01) < Decimal("1e-9")

    # Check Macaulay/Modified relationship
    if comp == CompoundingConvention.CONTINUOUS:
        assert abs(rm.macaulay_duration - rm.modified_duration) < Decimal("1e-20")
    elif comp == CompoundingConvention.ANNUAL:
        assert abs(rm.macaulay_duration / (Decimal("1") + y) - rm.modified_duration) < Decimal("1e-20")
    else:
        assert abs(rm.macaulay_duration / (Decimal("1") + y / Decimal("2")) - rm.modified_duration) < Decimal("1e-20")


@given(
    y_bps=st.integers(min_value=-200, max_value=2000),
    settle_offset=st.integers(min_value=0, max_value=1400),
    comp=st.sampled_from(list(CompoundingConvention)),
)
@settings(max_examples=60, deadline=None)
def test_property_invariant_2_and_6_roundtrip_and_accrued(
    y_bps: int, settle_offset: int, comp: CompoundingConvention
) -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = _std_bond(dc=DayCountConvention.ACT_ACT_ICMA)
    settle = bond.issue_date + timedelta(days=settle_offset)
    y = Decimal(y_bps) / Decimal("10000")

    res = price_from_yield_ref(bond, cal, settle, y, compounding=comp, settlement_date=settle)
    # Invariant 6: dirty == clean + accrued (unrounded exact), 0 <= accrued <= period coupon
    assert abs(res.unrounded_dirty_price - (res.unrounded_clean_price + res.unrounded_accrued_interest)) < Decimal("1e-24")
    sched = generate_schedule(bond, cal)
    period_coupon_per_100 = sched.periods[0].coupon_amount * (Decimal("100") / bond.face_value)
    assert Decimal("0") <= res.unrounded_accrued_interest <= period_coupon_per_100

    # Invariant 2: round-trip price -> yield -> price
    solved = solve_yield_from_price(
        bond, cal, settle, res.unrounded_clean_price, compounding=comp, settlement_date=settle
    )
    res2 = price_from_yield_ref(bond, cal, settle, solved.yield_rate, compounding=comp, settlement_date=settle)
    assert abs(res2.unrounded_clean_price - res.unrounded_clean_price) < Decimal("1e-10")


@given(
    y1_bps=st.integers(min_value=-200, max_value=1500),
    delta_bps=st.integers(min_value=1, max_value=500),
    comp=st.sampled_from(list(CompoundingConvention)),
)
@settings(max_examples=50, deadline=None)
def test_property_invariant_3_monotonicity(
    y1_bps: int, delta_bps: int, comp: CompoundingConvention
) -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = _std_bond()
    settle = date(2025, 3, 17)
    y1 = Decimal(y1_bps) / Decimal("10000")
    y2 = Decimal(y1_bps + delta_bps) / Decimal("10000")
    p1 = price_from_yield_ref(bond, cal, settle, y1, compounding=comp, settlement_date=settle)
    p2 = price_from_yield_ref(bond, cal, settle, y2, compounding=comp, settlement_date=settle)
    assert p1.unrounded_dirty_price > p2.unrounded_dirty_price


def test_invariant_6_accrued_continuous_within_period() -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = _std_bond(dc=DayCountConvention.ACT_ACT_ICMA)
    prev_acc = Decimal("-1")
    d = date(2024, 1, 15)
    while d < date(2024, 7, 15):
        res = price_from_yield_ref(bond, cal, d, Decimal("0.05"), settlement_date=d)
        if d == date(2024, 1, 15):
            assert res.unrounded_accrued_interest == Decimal("0")
        assert res.unrounded_accrued_interest >= prev_acc
        # Daily step <= 1 day's max accrual + rounding tolerance
        if prev_acc >= 0:
            assert res.unrounded_accrued_interest - prev_acc < Decimal("0.05")
        prev_acc = res.unrounded_accrued_interest
        d += timedelta(days=1)


def test_optional_quantlib_crosscheck() -> None:
    ql = pytest.importorskip("QuantLib")
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = _std_bond(dc=DayCountConvention.THIRTY_360_US, coupon=Decimal("0.05"))
    settle = date(2025, 4, 15)
    res = price_from_yield_ref(bond, cal, settle, Decimal("0.045"), settlement_date=settle)

    ql_issue = ql.Date(15, 1, 2024)
    ql_mat = ql.Date(15, 1, 2029)
    ql_settle = ql.Date(15, 4, 2025)
    ql.Settings.instance().evaluationDate = ql_settle
    sched = ql.Schedule(
        ql_issue, ql_mat, ql.Period(ql.Semiannual), ql.NullCalendar(),
        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False
    )
    ql_bond = ql.FixedRateBond(0, 100.0, sched, [0.05], ql.Thirty360(ql.Thirty360.BondBasis))
    ql_clean = ql_bond.cleanPrice(0.045, ql.Thirty360(ql.Thirty360.BondBasis), ql.Compounded, ql.Semiannual, ql_settle)
    assert abs(float(res.clean_price) - ql_clean) < 1e-6
