"""Deterministic fixed-income coupon and amortisation schedule generator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, getcontext, localcontext

from yubi_bonds.calendars import BusinessDayConvention, HolidayCalendar
from yubi_bonds.daycount import add_months, is_end_of_month, year_fraction
from yubi_bonds.errors import ScheduleError
from yubi_bonds.models import BondTermSheet, CouponFrequency, StubRule

_SCHED_PREC = 34


@dataclass(frozen=True, slots=True)
class CashFlowRow:
    """Immutable cash-flow period record."""

    period_index: int
    unadjusted_start: date
    unadjusted_end: date
    accrual_start: date
    accrual_end: date
    payment_date: date
    quasi_periods: tuple[tuple[date, date], ...]
    year_fraction: Decimal
    coupon_rate: Decimal
    notional_start: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cash_flow: Decimal


@dataclass(frozen=True, slots=True)
class BondSchedule:
    """Immutable schedule of cash flows for a single bond."""

    isin: str
    periods: tuple[CashFlowRow, ...]
    total_coupons: Decimal
    total_principal: Decimal
    total_cash_flow: Decimal


def _generate_backward_dates(anchor: date, start_limit: date, step: int, eom: bool) -> tuple[list[date], bool]:
    """Generate dates backward from `anchor` stopping at `<= start_limit`.

    Returns `(strictly_after_limit_dates_ascending, hit_exact)`.
    """
    dates_desc = [anchor]
    k = 1
    while True:
        d = add_months(anchor, -k * step, eom=eom)
        if d <= start_limit:
            hit_exact = d == start_limit
            dates_desc.reverse()
            return dates_desc, hit_exact
        dates_desc.append(d)
        k += 1


def _generate_forward_dates(anchor: date, end_limit: date, step: int, eom: bool) -> tuple[list[date], bool]:
    """Generate dates forward from `anchor` stopping at `>= end_limit`.

    Returns `(strictly_before_limit_dates_ascending, hit_exact)`.
    """
    dates_asc = [anchor]
    k = 1
    while True:
        d = add_months(anchor, k * step, eom=eom)
        if d >= end_limit:
            hit_exact = d == end_limit
            return dates_asc, hit_exact
        dates_asc.append(d)
        k += 1


def _build_unadjusted_boundaries(bond: BondTermSheet) -> list[date]:
    """Build strictly increasing unadjusted period boundaries `[issue_date, ..., maturity_date]`."""
    if bond.coupon_frequency == CouponFrequency.ZERO:
        return [bond.issue_date, bond.maturity_date]

    step = bond.coupon_frequency.months_per_period
    eom_bwd = bond.eom_rule and is_end_of_month(bond.maturity_date)

    # Case 1: Both first and last coupon dates explicitly provided
    if bond.first_coupon_date is not None and bond.last_coupon_date is not None:
        if bond.first_coupon_date == bond.last_coupon_date:
            boundaries = [bond.issue_date, bond.first_coupon_date, bond.maturity_date]
        else:
            eom_int = bond.eom_rule and is_end_of_month(bond.last_coupon_date)
            interior, hit = _generate_backward_dates(
                bond.last_coupon_date, bond.first_coupon_date, step, eom_int
            )
            if not hit and bond.stub_rule == StubRule.NONE:
                raise ScheduleError(
                    "Interior dates between first_coupon_date and last_coupon_date do not align cleanly"
                )
            boundaries = [bond.issue_date, bond.first_coupon_date, *interior, bond.maturity_date]
        return _dedup_sorted(boundaries)

    # Case 2: Only first_coupon_date provided
    if bond.first_coupon_date is not None:
        if bond.first_coupon_date == bond.maturity_date:
            return [bond.issue_date, bond.maturity_date]
        tail, _ = _generate_backward_dates(bond.maturity_date, bond.first_coupon_date, step, eom_bwd)
        boundaries = [bond.issue_date, bond.first_coupon_date, *tail]
        return _dedup_sorted(boundaries)

    # Case 3: Only last_coupon_date provided
    if bond.last_coupon_date is not None:
        eom_last = bond.eom_rule and is_end_of_month(bond.last_coupon_date)
        head, hit = _generate_backward_dates(bond.last_coupon_date, bond.issue_date, step, eom_last)
        if not hit:
            if bond.stub_rule == StubRule.NONE:
                raise ScheduleError("Front stub exists before last_coupon_date with stub_rule='none'")
            if bond.stub_rule == StubRule.LONG_FIRST and len(head) >= 2:
                head = head[1:]
        boundaries = [bond.issue_date, *head, bond.maturity_date]
        return _dedup_sorted(boundaries)

    # Case 4: Standard backward or forward schedule generation
    if bond.stub_rule in (StubRule.SHORT_LAST, StubRule.LONG_LAST):
        eom_fwd = bond.eom_rule and is_end_of_month(bond.issue_date)
        head, hit = _generate_forward_dates(bond.issue_date, bond.maturity_date, step, eom_fwd)
        if not hit and bond.stub_rule == StubRule.LONG_LAST and len(head) >= 2:
            head = head[:-1]
        return _dedup_sorted([*head, bond.maturity_date])

    tail, hit = _generate_backward_dates(bond.maturity_date, bond.issue_date, step, eom_bwd)
    if not hit:
        if bond.stub_rule == StubRule.NONE:
            raise ScheduleError("Irregular stub generated with stub_rule='none'")
        if bond.stub_rule == StubRule.LONG_FIRST and len(tail) >= 2:
            tail = tail[1:]
    return _dedup_sorted([bond.issue_date, *tail])


def _dedup_sorted(dates: list[date]) -> list[date]:
    out: list[date] = []
    for d in dates:
        if not out:
            out.append(d)
        elif d > out[-1]:
            out.append(d)
        elif d < out[-1]:
            raise ScheduleError(f"Non-monotonic schedule dates generated: {dates}")
    if len(out) < 2:
        raise ScheduleError("Schedule must contain at least 2 distinct dates")
    return out


def _build_quasi_periods(
    unadj_start: date,
    unadj_end: date,
    is_first: bool,
    is_last: bool,
    step: int,
    eom_flag: bool,
    adjusted_accrual: bool,
    calendar: HolidayCalendar,
    bdc: BusinessDayConvention,
    is_zero: bool,
) -> tuple[tuple[date, date], ...]:
    """Construct notional quasi-coupon periods for Act/Act ICMA and stub accrued interest."""
    eff_step = 12 if is_zero else step

    def _adj(d: date) -> date:
        return calendar.adjust(d, bdc) if adjusted_accrual else d

    if not is_zero:
        expected_prev = add_months(unadj_end, -eff_step, eom=eom_flag)
        expected_next = add_months(unadj_start, eff_step, eom=eom_flag)
        if expected_prev == unadj_start or expected_next == unadj_end:
            return ((_adj(unadj_start), _adj(unadj_end)),)

    # Front stub or zero-coupon: step backward from unadj_end
    if is_first or not is_last:
        pts = [unadj_end]
        k = 1
        while True:
            q = add_months(unadj_end, -k * eff_step, eom=eom_flag)
            pts.append(q)
            if q <= unadj_start:
                break
            k += 1
        pts.reverse()
    else:
        # Back stub: step forward from unadj_start
        pts = [unadj_start]
        k = 1
        while True:
            q = add_months(unadj_start, k * eff_step, eom=eom_flag)
            pts.append(q)
            if q >= unadj_end:
                break
            k += 1

    adj_pts = [_adj(p) for p in pts]
    return tuple((adj_pts[i], adj_pts[i + 1]) for i in range(len(adj_pts) - 1))


def _resolve_coupon_rate(bond: BondTermSheet, period_start: date) -> Decimal:
    """Return the effective annualized coupon rate for a period starting at `period_start`."""
    rate = bond.coupon_rate
    for su in bond.step_up_schedule:
        if su.effective_date <= period_start:
            rate = su.coupon_rate
        else:
            break
    return rate


def generate_schedule(bond: BondTermSheet, calendar: HolidayCalendar) -> BondSchedule:
    """Generate the complete deterministic cash-flow schedule for `bond`."""
    boundaries = _build_unadjusted_boundaries(bond)
    is_zero = bond.coupon_frequency == CouponFrequency.ZERO
    step = bond.coupon_frequency.months_per_period
    eom_flag = bond.eom_rule and is_end_of_month(bond.maturity_date)

    # Index amortisation entries by the period in which they fall: (unadj_start, unadj_end]
    amort_entries = list(bond.amortisation_schedule)
    amort_idx = 0

    rows: list[CashFlowRow] = []
    remaining_notional = bond.face_value
    total_coupons = Decimal("0")
    total_principal = Decimal("0")
    total_cf = Decimal("0")
    prev_payment_date: date | None = None

    outer_ctx = getcontext()
    num_periods = len(boundaries) - 1
    with localcontext() as ctx:
        ctx.prec = _SCHED_PREC

        for idx in range(num_periods):
            unadj_start = boundaries[idx]
            unadj_end = boundaries[idx + 1]
            is_first = idx == 0
            is_last = idx == num_periods - 1

            accrual_start = (
                calendar.adjust(unadj_start, bond.business_day_convention)
                if bond.adjusted_accrual
                else unadj_start
            )
            accrual_end = (
                calendar.adjust(unadj_end, bond.business_day_convention)
                if bond.adjusted_accrual
                else unadj_end
            )
            payment_date = calendar.adjust(unadj_end, bond.business_day_convention)

            if accrual_end <= accrual_start:
                raise ScheduleError(
                    f"Adjusted accrual_end ({accrual_end}) <= accrual_start ({accrual_start})"
                )
            if prev_payment_date is not None and payment_date <= prev_payment_date:
                raise ScheduleError(
                    f"Non-increasing payment_date {payment_date} after {prev_payment_date}"
                )
            prev_payment_date = payment_date

            quasi = _build_quasi_periods(
                unadj_start=unadj_start,
                unadj_end=unadj_end,
                is_first=is_first,
                is_last=is_last,
                step=step,
                eom_flag=eom_flag,
                adjusted_accrual=bond.adjusted_accrual,
                calendar=calendar,
                bdc=bond.business_day_convention,
                is_zero=is_zero,
            )

            yf = year_fraction(
                accrual_start,
                accrual_end,
                bond.day_count,
                frequency=bond.coupon_frequency,
                termination_date=bond.maturity_date,
                quasi_periods=quasi if bond.day_count.value == "Act/Act ICMA" else None,
            )

            period_notional_start = remaining_notional
            rate = Decimal("0") if is_zero else _resolve_coupon_rate(bond, unadj_start)
            coupon_amt = period_notional_start * rate * yf

            # Sum any amortisation falling in (unadj_start, unadj_end]
            period_amort = Decimal("0")
            while amort_idx < len(amort_entries) and amort_entries[amort_idx].date <= unadj_end:
                period_amort += amort_entries[amort_idx].amount
                amort_idx += 1

            if is_last:
                # Repay all remaining principal at maturity scaled by redemption_price/100
                final_principal = period_notional_start * (bond.redemption_price / Decimal("100"))
                principal_amt = final_principal
                remaining_notional = Decimal("0")
            else:
                principal_amt = period_amort
                remaining_notional = period_notional_start - period_amort
                if remaining_notional < Decimal("-1e-9"):
                    raise ScheduleError("Amortisation exceeded remaining notional")
                if remaining_notional < Decimal("0"):
                    remaining_notional = Decimal("0")

            period_total = coupon_amt + principal_amt
            total_coupons += coupon_amt
            total_principal += principal_amt
            total_cf += period_total

            c_out = outer_ctx.plus(coupon_amt)
            p_out = outer_ctx.plus(principal_amt)
            rows.append(
                CashFlowRow(
                    period_index=idx + 1,
                    unadjusted_start=unadj_start,
                    unadjusted_end=unadj_end,
                    accrual_start=accrual_start,
                    accrual_end=accrual_end,
                    payment_date=payment_date,
                    quasi_periods=quasi,
                    year_fraction=yf,
                    coupon_rate=rate,
                    notional_start=outer_ctx.plus(period_notional_start),
                    coupon_amount=c_out,
                    principal_amount=p_out,
                    total_cash_flow=outer_ctx.add(c_out, p_out),
                )
            )

    t_coup = outer_ctx.plus(total_coupons)
    t_prin = outer_ctx.plus(total_principal)
    return BondSchedule(
        isin=bond.isin,
        periods=tuple(rows),
        total_coupons=t_coup,
        total_principal=t_prin,
        total_cash_flow=outer_ctx.add(t_coup, t_prin),
    )
