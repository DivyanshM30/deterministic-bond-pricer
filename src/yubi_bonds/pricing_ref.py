"""Decimal reference bond pricer (source of truth / numerical oracle)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, getcontext, localcontext

from yubi_bonds.calendars import HolidayCalendar
from yubi_bonds.daycount import add_months, year_fraction
from yubi_bonds.errors import PricingError
from yubi_bonds.models import (
    BondTermSheet,
    CompoundingConvention,
    CouponFrequency,
    DayCountConvention,
    RoundingConfig,
)
from yubi_bonds.schedule import BondSchedule, CashFlowRow, generate_schedule

_REF_PREC = 34


@dataclass(frozen=True, slots=True)
class PreparedCashFlow:
    """Discountable future cash flow with exact period-time and year-time coordinates."""

    payment_date: date
    cash_flow_per_100: Decimal
    period_time: Decimal  # p_k = f * t_k
    time_years: Decimal   # t_k


@dataclass(frozen=True, slots=True)
class ValuationContext:
    """Precomputed settlement & remaining cash flows per 100 initial face."""

    bond: BondTermSheet
    schedule: BondSchedule
    settlement_date: date
    accrued_per_100: Decimal
    future_flows: tuple[PreparedCashFlow, ...]
    compounding_freq: int  # f used for STREET (periods_per_year, or 2 for ZERO)
    is_at_maturity: bool
    at_maturity_redemption_per_100: Decimal


@dataclass(frozen=True, slots=True)
class PriceResult:
    """Exact Decimal pricing output per 100 face value."""

    isin: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    unrounded_clean_price: Decimal
    unrounded_dirty_price: Decimal
    unrounded_accrued_interest: Decimal


def round_price(value: Decimal, rounding: RoundingConfig) -> Decimal:
    """Round a Decimal value according to `RoundingConfig`."""
    quant = Decimal(1).scaleb(-rounding.price_decimals)
    mode = ROUND_HALF_UP if rounding.rounding_mode == "ROUND_HALF_UP" else ROUND_HALF_EVEN
    return value.quantize(quant, rounding=mode)


def resolve_settlement_date(
    bond: BondTermSheet,
    valuation_date: date,
    calendar: HolidayCalendar,
    settlement_date: date | None = None,
) -> date:
    """Resolve and validate the settlement date."""
    settle = (
        settlement_date
        if settlement_date is not None
        else calendar.add_business_days(valuation_date, bond.settlement_lag)
    )
    if settle < bond.issue_date:
        raise PricingError(
            f"Settlement date {settle} is before issue_date {bond.issue_date}",
            details={"isin": bond.isin, "settlement_date": settle.isoformat()},
        )
    if settle > bond.maturity_date:
        raise PricingError(
            f"Settlement date {settle} is after maturity_date {bond.maturity_date}",
            details={"isin": bond.isin, "settlement_date": settle.isoformat()},
        )
    return settle


def _is_regular_period(row: CashFlowRow, bond: BondTermSheet) -> bool:
    if bond.coupon_frequency == CouponFrequency.ZERO:
        return False
    if len(row.quasi_periods) != 1:
        return False
    step = bond.coupon_frequency.months_per_period
    eom_flag = bond.eom_rule and (
        row.unadjusted_end.day >= 28
    )
    return (
        add_months(row.unadjusted_end, -step, eom=eom_flag) == row.unadjusted_start
        or add_months(row.unadjusted_start, step, eom=eom_flag) == row.unadjusted_end
    )


def _period_icma_length(row: CashFlowRow, bond: BondTermSheet) -> Decimal:
    """Return length of period in coupon-period units (1 for regular, exact ICMA fraction for stubs)."""
    if _is_regular_period(row, bond):
        return Decimal("1")
    f = Decimal(bond.coupon_frequency.periods_per_year)
    icma_yf = year_fraction(
        row.accrual_start,
        row.accrual_end,
        DayCountConvention.ACT_ACT_ICMA,
        frequency=bond.coupon_frequency,
        termination_date=bond.maturity_date,
        quasi_periods=row.quasi_periods,
    )
    return f * icma_yf


def compute_accrued_per_100(
    bond: BondTermSheet,
    schedule: BondSchedule,
    settlement_date: date,
) -> tuple[Decimal, int | None]:
    """Return `(accrued_interest_per_100, active_period_idx)` at `settlement_date`."""
    if settlement_date == bond.maturity_date:
        return Decimal("0"), None

    scale = Decimal("100") / bond.face_value
    for idx, row in enumerate(schedule.periods):
        if row.accrual_start <= settlement_date < row.accrual_end:
            if bond.coupon_frequency == CouponFrequency.ZERO or settlement_date == row.accrual_start:
                return Decimal("0"), idx
            with localcontext() as ctx:
                ctx.prec = _REF_PREC
                acc_yf = year_fraction(
                    row.accrual_start,
                    settlement_date,
                    bond.day_count,
                    frequency=bond.coupon_frequency,
                    termination_date=bond.maturity_date,
                    quasi_periods=(
                        row.quasi_periods
                        if bond.day_count == DayCountConvention.ACT_ACT_ICMA
                        else None
                    ),
                )
                accrued = row.notional_start * row.coupon_rate * acc_yf * scale
            return +accrued, idx

    raise PricingError(
        f"Settlement date {settlement_date} does not fall inside any schedule period",
        details={"isin": bond.isin, "settlement_date": settlement_date.isoformat()},
    )


def build_valuation_context(
    bond: BondTermSheet,
    calendar: HolidayCalendar,
    valuation_date: date,
    *,
    settlement_date: date | None = None,
    schedule: BondSchedule | None = None,
) -> ValuationContext:
    """Build exact cash-flow time coordinates from `settlement_date` forward."""
    settle = resolve_settlement_date(bond, valuation_date, calendar, settlement_date)
    sched = schedule if schedule is not None else generate_schedule(bond, calendar)
    scale = Decimal("100") / bond.face_value

    if settle == bond.maturity_date:
        last_row = sched.periods[-1]
        red_per_100 = last_row.principal_amount * scale
        return ValuationContext(
            bond=bond,
            schedule=sched,
            settlement_date=settle,
            accrued_per_100=Decimal("0"),
            future_flows=(),
            compounding_freq=2 if bond.coupon_frequency == CouponFrequency.ZERO else bond.coupon_frequency.periods_per_year,
            is_at_maturity=True,
            at_maturity_redemption_per_100=+red_per_100,
        )

    accrued, active_idx = compute_accrued_per_100(bond, sched, settle)
    assert active_idx is not None

    outer_ctx = getcontext()
    flows: list[PreparedCashFlow] = []

    with localcontext() as ctx:
        ctx.prec = _REF_PREC

        if bond.coupon_frequency == CouponFrequency.ZERO:
            # Standard street convention for zero-coupon bonds uses semi-annual f=2
            comp_freq = 2
            last_row = sched.periods[-1]
            t_rem = year_fraction(
                settle,
                last_row.accrual_end,
                bond.day_count,
                frequency=bond.coupon_frequency,
                termination_date=bond.maturity_date,
                quasi_periods=(
                    last_row.quasi_periods
                    if bond.day_count == DayCountConvention.ACT_ACT_ICMA
                    else None
                ),
            )
            p_rem = Decimal(comp_freq) * t_rem
            cf_100 = last_row.total_cash_flow * scale
            flows.append(
                PreparedCashFlow(
                    payment_date=last_row.payment_date,
                    cash_flow_per_100=outer_ctx.plus(cf_100),
                    period_time=outer_ctx.plus(p_rem),
                    time_years=outer_ctx.plus(t_rem),
                )
            )
        else:
            comp_freq = bond.coupon_frequency.periods_per_year
            f_dec = Decimal(comp_freq)
            active_row = sched.periods[active_idx]
            full_yf = active_row.year_fraction
            if settle == active_row.accrual_start:
                rem_frac = Decimal("1")
            elif full_yf > Decimal("0"):
                acc_yf = year_fraction(
                    active_row.accrual_start,
                    settle,
                    bond.day_count,
                    frequency=bond.coupon_frequency,
                    termination_date=bond.maturity_date,
                    quasi_periods=(
                        active_row.quasi_periods
                        if bond.day_count == DayCountConvention.ACT_ACT_ICMA
                        else None
                    ),
                )
                rem_frac = (full_yf - acc_yf) / full_yf
                if rem_frac < Decimal("0"):
                    rem_frac = Decimal("0")
            else:
                rem_frac = Decimal("0")

            first_period_len = _period_icma_length(active_row, bond)
            cum_periods = first_period_len * rem_frac

            for idx in range(active_idx, len(sched.periods)):
                row = sched.periods[idx]
                if idx > active_idx:
                    cum_periods += _period_icma_length(row, bond)
                t_yrs = cum_periods / f_dec
                cf_100 = row.total_cash_flow * scale
                flows.append(
                    PreparedCashFlow(
                        payment_date=row.payment_date,
                        cash_flow_per_100=outer_ctx.plus(cf_100),
                        period_time=outer_ctx.plus(cum_periods),
                        time_years=outer_ctx.plus(t_yrs),
                    )
                )

    return ValuationContext(
        bond=bond,
        schedule=sched,
        settlement_date=settle,
        accrued_per_100=accrued,
        future_flows=tuple(flows),
        compounding_freq=comp_freq,
        is_at_maturity=False,
        at_maturity_redemption_per_100=Decimal("0"),
    )


def discount_factor_and_derivs(
    yield_rate: Decimal,
    period_time: Decimal,
    time_years: Decimal,
    comp_freq: int,
    compounding: CompoundingConvention,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return `(DF, dDF/dy, d2DF/dy2)` for a cash flow at `(period_time, time_years)`."""
    if compounding == CompoundingConvention.CONTINUOUS:
        df = (-yield_rate * time_years).exp()
        ddf = -time_years * df
        d2df = (time_years * time_years) * df
        return df, ddf, d2df

    f_dec = Decimal("1") if compounding == CompoundingConvention.ANNUAL else Decimal(comp_freq)
    p = time_years if compounding == CompoundingConvention.ANNUAL else period_time
    base = Decimal("1") + (yield_rate / f_dec)
    if base <= Decimal("0"):
        raise PricingError(
            f"Yield {yield_rate} causes non-positive compounding base {base}",
            details={"yield_rate": str(yield_rate), "compounding": compounding.value},
        )
    df = base ** (-p)
    ddf = -time_years * (base ** (-p - Decimal("1")))
    d2df = time_years * (time_years + (Decimal("1") / f_dec)) * (base ** (-p - Decimal("2")))
    return df, ddf, d2df


def price_and_derivatives_from_context(
    ctx: ValuationContext,
    yield_rate: Decimal,
    compounding: CompoundingConvention = CompoundingConvention.STREET,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return unrounded `(dirty_price, dP/dy, d2P/dy2)` per 100 face."""
    if ctx.is_at_maturity:
        return ctx.at_maturity_redemption_per_100, Decimal("0"), Decimal("0")

    outer_ctx = getcontext()
    dirty = Decimal("0")
    dp = Decimal("0")
    d2p = Decimal("0")

    with localcontext() as lctx:
        lctx.prec = _REF_PREC
        for flow in ctx.future_flows:
            df, ddf, d2df = discount_factor_and_derivs(
                yield_rate,
                flow.period_time,
                flow.time_years,
                ctx.compounding_freq,
                compounding,
            )
            dirty += flow.cash_flow_per_100 * df
            dp += flow.cash_flow_per_100 * ddf
            d2p += flow.cash_flow_per_100 * d2df

    return outer_ctx.plus(dirty), outer_ctx.plus(dp), outer_ctx.plus(d2p)


def price_from_yield_ref(
    bond: BondTermSheet,
    calendar: HolidayCalendar,
    valuation_date: date,
    yield_rate: Decimal,
    *,
    compounding: CompoundingConvention = CompoundingConvention.STREET,
    rounding: RoundingConfig | None = None,
    settlement_date: date | None = None,
    schedule: BondSchedule | None = None,
) -> PriceResult:
    """Reference Decimal pricer returning clean, dirty, and accrued per 100 face."""
    rnd = rounding if rounding is not None else RoundingConfig()
    vctx = build_valuation_context(
        bond,
        calendar,
        valuation_date,
        settlement_date=settlement_date,
        schedule=schedule,
    )
    unrounded_dirty, _, _ = price_and_derivatives_from_context(vctx, yield_rate, compounding)
    unrounded_accrued = vctx.accrued_per_100
    unrounded_clean = unrounded_dirty - unrounded_accrued

    return PriceResult(
        isin=bond.isin,
        settlement_date=vctx.settlement_date,
        clean_price=round_price(unrounded_clean, rnd),
        dirty_price=round_price(unrounded_dirty, rnd),
        accrued_interest=round_price(unrounded_accrued, rnd),
        unrounded_clean_price=unrounded_clean,
        unrounded_dirty_price=unrounded_dirty,
        unrounded_accrued_interest=unrounded_accrued,
    )
