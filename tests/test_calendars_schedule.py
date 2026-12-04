"""Tests for calendars, business-day adjustments, schedule generation, and invariants 7 & 9."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from yubi_bonds.calendars import BusinessDayConvention, CalendarRegistry, HolidayCalendar
from yubi_bonds.daycount import is_end_of_month
from yubi_bonds.errors import CalendarError, ScheduleError
from yubi_bonds.models import (
    AmortisationEntry,
    BondTermSheet,
    CouponFrequency,
    DayCountConvention,
    StepUpEntry,
    StubRule,
)
from yubi_bonds.schedule import generate_schedule


def test_calendar_business_day_conventions() -> None:
    # 2025-05-31 is Saturday; 2025-06-02 Monday is a custom holiday
    cal = HolidayCalendar(name="CUSTOM", holidays=frozenset({date(2025, 6, 2)}))
    sat = date(2025, 5, 31)
    assert cal.adjust(sat, BusinessDayConvention.UNADJUSTED) == sat
    assert cal.adjust(sat, BusinessDayConvention.FOLLOWING) == date(2025, 6, 3)
    assert cal.adjust(sat, BusinessDayConvention.PRECEDING) == date(2025, 5, 30)
    # Modified Following crosses from May to June -> falls back to Preceding (May 30)
    assert cal.adjust(sat, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 5, 30)
    # Settlement lag T+2 from Friday 2025-05-30 skips weekend + Monday holiday -> Wednesday 2025-06-04
    assert cal.add_business_days(date(2025, 5, 30), 2) == date(2025, 6, 4)


def test_calendar_registry_unknown_raises() -> None:
    reg = CalendarRegistry.default()
    with pytest.raises(CalendarError):
        reg.get("NON_EXISTENT")


def test_schedule_stubs_eom_and_double_stub() -> None:
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")

    # EOM preserved across Feb 28 / Feb 29 (semi-annual ending Aug 31)
    bond_eom = BondTermSheet(
        isin="EOM-1",
        issue_date=date(2023, 8, 31),
        maturity_date=date(2025, 8, 31),
        coupon_rate=Decimal("0.04"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        eom_rule=True,
    )
    sched_eom = generate_schedule(bond_eom, cal)
    ends = [p.unadjusted_end for p in sched_eom.periods]
    assert ends == [date(2024, 2, 29), date(2024, 8, 31), date(2025, 2, 28), date(2025, 8, 31)]

    # Stub on both sides (first_coupon_date and last_coupon_date)
    bond_dbl = BondTermSheet(
        isin="DBL-STUB",
        issue_date=date(2024, 2, 10),
        first_coupon_date=date(2024, 6, 15),
        last_coupon_date=date(2025, 6, 15),
        maturity_date=date(2025, 9, 15),
        coupon_rate=Decimal("0.06"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    sched_dbl = generate_schedule(bond_dbl, cal)
    assert [(p.unadjusted_start, p.unadjusted_end) for p in sched_dbl.periods] == [
        (date(2024, 2, 10), date(2024, 6, 15)),
        (date(2024, 6, 15), date(2024, 12, 15)),
        (date(2024, 12, 15), date(2025, 6, 15)),
        (date(2025, 6, 15), date(2025, 9, 15)),
    ]

    # Long first stub vs short first stub
    bond_lf = BondTermSheet(
        isin="LONG-FIRST",
        issue_date=date(2024, 2, 1),
        maturity_date=date(2025, 7, 1),
        coupon_rate=Decimal("0.05"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        stub_rule=StubRule.LONG_FIRST,
    )
    sched_lf = generate_schedule(bond_lf, cal)
    assert [(p.unadjusted_start, p.unadjusted_end) for p in sched_lf.periods] == [
        (date(2024, 2, 1), date(2025, 1, 1)),
        (date(2025, 1, 1), date(2025, 7, 1)),
    ]

    # StubRule.NONE rejects irregular dates
    bond_none = BondTermSheet(
        isin="NONE-ERR",
        issue_date=date(2024, 2, 1),
        maturity_date=date(2025, 7, 1),
        coupon_rate=Decimal("0.05"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        stub_rule=StubRule.NONE,
    )
    with pytest.raises(ScheduleError):
        generate_schedule(bond_none, cal)


def test_edge_cases_50yr_monthly_feb29_amortisation_stepup_zero_actact() -> None:
    cal = HolidayCalendar(name="NY", holidays=frozenset({date(2028, 2, 29)}))

    # 50-year monthly bond -> 600 periods
    bond_50y = BondTermSheet(
        isin="50Y-MON",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2074, 1, 15),
        coupon_rate=Decimal("0.045"),
        coupon_frequency=CouponFrequency.MONTHLY,
        day_count=DayCountConvention.ACT_360,
    )
    sched_50y = generate_schedule(bond_50y, cal)
    assert len(sched_50y.periods) == 600
    assert sched_50y.total_cash_flow == sched_50y.total_coupons + sched_50y.total_principal

    # Feb-29 maturity on a holiday
    bond_feb29 = BondTermSheet(
        isin="FEB29-HOL",
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
        coupon_rate=Decimal("0.05"),
        coupon_frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    sched_feb29 = generate_schedule(bond_feb29, cal)
    assert sched_feb29.periods[-1].unadjusted_end == date(2028, 2, 29)
    # Modified Following: Feb 29 2028 is a holiday -> Mar 1 crosses month -> Preceding Feb 28
    assert sched_feb29.periods[-1].payment_date == date(2028, 2, 28)

    # Amortising bond with tiny final balance (99.9999 repaid, 0.0001 at maturity) + step-up
    bond_amort = BondTermSheet(
        isin="AMORT-TINY",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon_rate=Decimal("0.04"),
        coupon_frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        amortisation_schedule=(
            AmortisationEntry(date=date(2025, 1, 1), amount=Decimal("99.9999")),
        ),
        step_up_schedule=(
            StepUpEntry(effective_date=date(2025, 1, 1), coupon_rate=Decimal("0.08")),
        ),
    )
    sched_amort = generate_schedule(bond_amort, cal)
    assert sched_amort.periods[0].principal_amount == Decimal("99.9999")
    assert sched_amort.periods[1].notional_start == Decimal("0.0001")
    assert sched_amort.periods[1].principal_amount == Decimal("0.0001")
    assert sched_amort.periods[1].coupon_rate == Decimal("0.08")
    assert sched_amort.total_principal == Decimal("100")
    assert sched_amort.total_cash_flow == sched_amort.total_coupons + sched_amort.total_principal

    # Zero-coupon with Act/Act ICMA and Act/Act ISDA
    for dc in (DayCountConvention.ACT_ACT_ICMA, DayCountConvention.ACT_ACT_ISDA):
        zc = BondTermSheet(
            isin=f"ZC-{dc.name}",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=Decimal("0"),
            coupon_frequency=CouponFrequency.ZERO,
            day_count=dc,
        )
        zc_sched = generate_schedule(zc, cal)
        assert len(zc_sched.periods) == 1
        assert zc_sched.total_coupons == Decimal("0")
        assert zc_sched.total_principal == Decimal("100")


@given(
    issue_offset=st.integers(min_value=0, max_value=365 * 5),
    term_days=st.integers(min_value=90, max_value=365 * 10),
    freq=st.sampled_from(
        [
            CouponFrequency.ANNUAL,
            CouponFrequency.SEMI_ANNUAL,
            CouponFrequency.QUARTERLY,
            CouponFrequency.MONTHLY,
        ]
    ),
    stub=st.sampled_from(
        [
            StubRule.SHORT_FIRST,
            StubRule.LONG_FIRST,
            StubRule.SHORT_LAST,
            StubRule.LONG_LAST,
        ]
    ),
    bdc=st.sampled_from(list(BusinessDayConvention)),
    eom=st.booleans(),
)
@settings(max_examples=80, deadline=None)
def test_property_schedule_invariants(
    issue_offset: int,
    term_days: int,
    freq: CouponFrequency,
    stub: StubRule,
    bdc: BusinessDayConvention,
    eom: bool,
) -> None:
    issue = date(2020, 1, 1) + timedelta(days=issue_offset)
    maturity = issue + timedelta(days=term_days)
    cal = CalendarRegistry.default().get("WEEKENDS_ONLY")
    bond = BondTermSheet(
        isin="PROP-SCHED",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=Decimal("0.05"),
        coupon_frequency=freq,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=bdc,
        stub_rule=stub,
        eom_rule=eom,
    )
    try:
        sched = generate_schedule(bond, cal)
    except ScheduleError as exc:
        if "Non-increasing payment_date" in str(exc):
            assume(False)
        raise
    assert len(sched.periods) >= 1
    for i, row in enumerate(sched.periods):
        assert row.accrual_start < row.accrual_end
        assert row.unadjusted_end <= maturity
        assert row.payment_date == cal.adjust(row.unadjusted_end, bdc)
        if bdc != BusinessDayConvention.UNADJUSTED:
            assert cal.is_business_day(row.payment_date)
        if i > 0:
            prev = sched.periods[i - 1]
            assert prev.accrual_end == row.accrual_start
            assert prev.payment_date < row.payment_date
    if eom and is_end_of_month(maturity) and stub in (StubRule.SHORT_FIRST, StubRule.LONG_FIRST):
        for row in sched.periods:
            assert is_end_of_month(row.unadjusted_end)
    assert sched.total_cash_flow == sched.total_coupons + sched.total_principal
