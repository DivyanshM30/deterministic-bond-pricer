"""Tests for all 7 ISDA/ICMA day-count conventions, leap years, Feb EOM, and additivity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from yubi_bonds.daycount import day_count, year_fraction
from yubi_bonds.errors import DayCountError
from yubi_bonds.models import CouponFrequency, DayCountConvention


def test_thirty_360_us_feb_eom_and_31st() -> None:
    # Feb 28 (non-leap) to Feb 28 (non-leap) -> both EOM Feb -> d1=30, d2=30 -> 360/360 = 1
    assert year_fraction(date(2023, 2, 28), date(2024, 2, 29), DayCountConvention.THIRTY_360_US) == Decimal("1")
    # Feb 28, 2023 to Mar 31, 2023: d1 becomes 30, then d2==31 and d1==30 -> d2=30 -> 30 days
    assert day_count(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_360_US) == 30
    # Jan 30 to Mar 31: d1=30, d2=31 -> d2=30 -> 60 days
    assert day_count(date(2024, 1, 30), date(2024, 3, 31), DayCountConvention.THIRTY_360_US) == 60
    # Jan 29 to Jan 31: d1=29, d2 stays 31 because d1 != 30, 31 -> 2 days
    assert day_count(date(2024, 1, 29), date(2024, 1, 31), DayCountConvention.THIRTY_360_US) == 2


def test_thirty_e_360_vs_thirty_e_360_isda() -> None:
    # Eurobond 30E/360 does NOT adjust Feb EOM
    assert day_count(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_E_360) == 32
    # 30E/360 ISDA DOES adjust start Feb EOM to 30, and end Feb EOM to 30 unless termination_date
    assert (
        day_count(
            date(2023, 2, 28),
            date(2023, 3, 31),
            DayCountConvention.THIRTY_E_360_ISDA,
            termination_date=date(2025, 3, 31),
        )
        == 30
    )
    # When end is Feb 28 AND termination_date == end, d2 remains 28 -> 360 - 2 = 358
    assert (
        day_count(
            date(2022, 2, 28),
            date(2023, 2, 28),
            DayCountConvention.THIRTY_E_360_ISDA,
            termination_date=date(2023, 2, 28),
        )
        == 358
    )
    # When end is Feb 28 AND NOT termination_date, d2 becomes 30 -> 360
    assert (
        day_count(
            date(2022, 2, 28),
            date(2023, 2, 28),
            DayCountConvention.THIRTY_E_360_ISDA,
            termination_date=date(2024, 2, 29),
        )
        == 360
    )


def test_act_360_and_act_365f() -> None:
    # 2024 is leap year: Jan 1 to Jul 1 = 31+29+31+30+31+30 = 182 days
    assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACT_360) == Decimal(182) / Decimal(360)
    assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACT_365F) == Decimal(182) / Decimal(365)


def test_act_act_isda_across_leap_boundary() -> None:
    # 2023-07-01 to 2024-07-01:
    # 2023: 184 / 365, 2024: 182 / 366
    expected = Decimal(184) / Decimal(365) + Decimal(182) / Decimal(366)
    actual = year_fraction(date(2023, 7, 1), date(2024, 7, 1), DayCountConvention.ACT_ACT_ISDA)
    assert abs(actual - expected) < Decimal("1e-26")
    # Exact calendar year 2024 -> 1
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA) == Decimal("1")


def test_act_act_icma_regular_stub_and_additivity() -> None:
    # Regular semi-annual period 2024-01-15 to 2024-07-15 -> exactly 0.5
    yf_reg = year_fraction(
        date(2024, 1, 15),
        date(2024, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=CouponFrequency.SEMI_ANNUAL,
    )
    assert yf_reg == Decimal("0.5")

    # Additivity within a reference period and across quasi-periods
    quasi = (
        (date(2023, 7, 15), date(2024, 1, 15)),
        (date(2024, 1, 15), date(2024, 7, 15)),
    )
    split_d = date(2024, 2, 20)
    part1 = year_fraction(
        date(2023, 10, 1),
        split_d,
        DayCountConvention.ACT_ACT_ICMA,
        frequency=CouponFrequency.SEMI_ANNUAL,
        quasi_periods=quasi,
    )
    part2 = year_fraction(
        split_d,
        date(2024, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=CouponFrequency.SEMI_ANNUAL,
        quasi_periods=quasi,
    )
    whole = year_fraction(
        date(2023, 10, 1),
        date(2024, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=CouponFrequency.SEMI_ANNUAL,
        quasi_periods=quasi,
    )
    assert abs((part1 + part2) - whole) < Decimal("1e-26")


def test_day_count_invalid_order_raises() -> None:
    with pytest.raises(DayCountError):
        year_fraction(date(2024, 5, 1), date(2024, 4, 1), DayCountConvention.ACT_365F)
