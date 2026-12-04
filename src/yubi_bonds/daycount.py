"""Exact ISDA / ICMA day-count fraction and day-count implementations using Decimal."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal, localcontext
from typing import Sequence

from yubi_bonds.errors import DayCountError
from yubi_bonds.models import CouponFrequency, DayCountConvention

_DC_PREC = 34


def is_leap_year(year: int) -> bool:
    """Return True if `year` is a Gregorian leap year."""
    return calendar.isleap(year)


def days_in_year(year: int) -> int:
    """Return 366 for leap years and 365 otherwise."""
    return 366 if is_leap_year(year) else 365


def last_day_of_month(year: int, month: int) -> int:
    """Return the last calendar day (28..31) of `(year, month)`."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == last_day_of_month(d.year, d.month)


def is_last_day_of_feb(d: date) -> bool:
    """Return True if `d` is Feb 28 (non-leap) or Feb 29 (leap)."""
    return d.month == 2 and d.day == last_day_of_month(d.year, 2)


def add_months(d: date, months: int, *, eom: bool = True) -> date:
    """Add `months` (positive or negative) to `d`, honoring end-of-month if requested."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    max_day = last_day_of_month(target_year, target_month)
    if eom and is_end_of_month(d):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


def _thirty_360_days(d1: int, m1: int, y1: int, d2: int, m2: int, y2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def day_count(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    termination_date: date | None = None,
) -> int:
    """Return the numerator day count between `start` and `end` under `convention`."""
    if end < start:
        raise DayCountError(f"end date {end} is before start date {start}")
    if end == start:
        return 0

    if convention in (
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_ACT_ICMA,
    ):
        return (end - start).days

    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if convention == DayCountConvention.THIRTY_360_US:
        # ISDA 2006 4.16(f) / US Bond Basis with Feb EOM adjustment
        if is_last_day_of_feb(start) and is_last_day_of_feb(end):
            d2 = 30
        if is_last_day_of_feb(start):
            d1 = 30
        if d2 == 31 and d1 in (30, 31):
            d2 = 30
        if d1 == 31:
            d1 = 30
        return _thirty_360_days(d1, m1, y1, d2, m2, y2)

    if convention == DayCountConvention.THIRTY_E_360:
        # ISDA 2006 4.16(g) Eurobond Basis
        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30
        return _thirty_360_days(d1, m1, y1, d2, m2, y2)

    if convention == DayCountConvention.THIRTY_E_360_ISDA:
        # ISDA 2006 4.16(h) 30E/360 (ISDA)
        if d1 == 31 or is_last_day_of_feb(start):
            d1 = 30
        if d2 == 31 or (is_last_day_of_feb(end) and end != termination_date):
            d2 = 30
        return _thirty_360_days(d1, m1, y1, d2, m2, y2)

    raise DayCountError(f"Unsupported day-count convention: {convention}")


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: CouponFrequency | int | None = None,
    termination_date: date | None = None,
    quasi_periods: Sequence[tuple[date, date]] | None = None,
) -> Decimal:
    """Compute exact ISDA / ICMA year fraction from `start` to `end` as Decimal."""
    if end < start:
        raise DayCountError(f"end date {end} is before start date {start}")
    if end == start:
        return Decimal("0")

    with localcontext() as ctx:
        ctx.prec = _DC_PREC

        if convention in (
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.THIRTY_E_360_ISDA,
            DayCountConvention.ACT_360,
        ):
            days = day_count(start, end, convention, termination_date=termination_date)
            res = Decimal(days) / Decimal(360)
        elif convention == DayCountConvention.ACT_365F:
            res = Decimal((end - start).days) / Decimal(365)
        elif convention == DayCountConvention.ACT_ACT_ISDA:
            # ISDA 2006 4.16(b): split at calendar year boundaries
            y1, y2 = start.year, end.year
            if y1 == y2:
                res = Decimal((end - start).days) / Decimal(days_in_year(y1))
            else:
                first = Decimal((date(y1 + 1, 1, 1) - start).days) / Decimal(days_in_year(y1))
                middle = Decimal(y2 - y1 - 1)
                last = Decimal((end - date(y2, 1, 1)).days) / Decimal(days_in_year(y2))
                res = first + middle + last
        elif convention == DayCountConvention.ACT_ACT_ICMA:
            # ISDA 2006 4.16(c) / ICMA Rule 251
            if frequency is None:
                raise DayCountError("Act/Act ICMA requires `frequency`")
            if isinstance(frequency, CouponFrequency):
                freq = 1 if frequency == CouponFrequency.ZERO else frequency.periods_per_year
            else:
                freq = 1 if frequency == 0 else int(frequency)
            if freq <= 0:
                raise DayCountError(f"Invalid frequency for Act/Act ICMA: {frequency}")

            if quasi_periods:
                total = Decimal("0")
                for q_start, q_end in quasi_periods:
                    ov_start = max(start, q_start)
                    ov_end = min(end, q_end)
                    if ov_end > ov_start:
                        denom = Decimal(freq) * Decimal((q_end - q_start).days)
                        total += Decimal((ov_end - ov_start).days) / denom
                res = total
            else:
                if ref_start is None or ref_end is None:
                    raise DayCountError("Act/Act ICMA requires `ref_start` and `ref_end`")
                if ref_end <= ref_start:
                    raise DayCountError(
                        f"Act/Act ICMA ref_end {ref_end} must be after ref_start {ref_start}"
                    )
                denom = Decimal(freq) * Decimal((ref_end - ref_start).days)
                res = Decimal((end - start).days) / denom
        else:
            raise DayCountError(f"Unsupported day-count convention: {convention}")

    # Coerce result to caller's active Decimal context precision (e.g. 28 digits)
    return +res
