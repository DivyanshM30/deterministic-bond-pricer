"""Analytic fixed-income risk measures: Macaulay/Modified duration, convexity, DV01."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, getcontext, localcontext

from yubi_bonds.calendars import HolidayCalendar
from yubi_bonds.errors import PricingError
from yubi_bonds.models import BondTermSheet, CompoundingConvention
from yubi_bonds.pricing_ref import (
    ValuationContext,
    build_valuation_context,
    discount_factor_and_derivs,
    price_and_derivatives_from_context,
)
from yubi_bonds.schedule import BondSchedule

_RISK_PREC = 34


@dataclass(frozen=True, slots=True)
class RiskMetrics:
    """Analytic fixed-income risk sensitivities per 100 face."""

    isin: str
    dirty_price: Decimal
    clean_price: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal  # Dollar price drop for +1bp (+0.0001) yield move, per 100 face


def compute_risk_from_context(
    vctx: ValuationContext,
    yield_rate: Decimal,
    compounding: CompoundingConvention = CompoundingConvention.STREET,
) -> RiskMetrics:
    """Compute exact analytic duration, convexity, and DV01 from `ValuationContext`."""
    if vctx.is_at_maturity:
        p = vctx.at_maturity_redemption_per_100
        return RiskMetrics(
            isin=vctx.bond.isin,
            dirty_price=p,
            clean_price=p,
            macaulay_duration=Decimal("0"),
            modified_duration=Decimal("0"),
            convexity=Decimal("0"),
            dv01=Decimal("0"),
        )

    outer_ctx = getcontext()
    with localcontext() as lctx:
        lctx.prec = _RISK_PREC
        dirty = Decimal("0")
        dp = Decimal("0")
        d2p = Decimal("0")
        weighted_t = Decimal("0")

        for flow in vctx.future_flows:
            df, ddf, d2df = discount_factor_and_derivs(
                yield_rate,
                flow.period_time,
                flow.time_years,
                vctx.compounding_freq,
                compounding,
            )
            pv = flow.cash_flow_per_100 * df
            dirty += pv
            weighted_t += flow.time_years * pv
            dp += flow.cash_flow_per_100 * ddf
            d2p += flow.cash_flow_per_100 * d2df

        if dirty <= Decimal("0"):
            raise PricingError("Dirty price must be positive to compute duration/convexity")

        mac_dur = weighted_t / dirty
        mod_dur = -dp / dirty
        convexity = d2p / dirty
        dv01 = -dp * Decimal("0.0001")
        clean = dirty - vctx.accrued_per_100

    return RiskMetrics(
        isin=vctx.bond.isin,
        dirty_price=outer_ctx.plus(dirty),
        clean_price=outer_ctx.plus(clean),
        macaulay_duration=outer_ctx.plus(mac_dur),
        modified_duration=outer_ctx.plus(mod_dur),
        convexity=outer_ctx.plus(convexity),
        dv01=outer_ctx.plus(dv01),
    )


def compute_risk(
    bond: BondTermSheet,
    calendar: HolidayCalendar,
    valuation_date: date,
    yield_rate: Decimal,
    *,
    compounding: CompoundingConvention = CompoundingConvention.STREET,
    settlement_date: date | None = None,
    schedule: BondSchedule | None = None,
) -> RiskMetrics:
    """Compute exact analytic duration, convexity, and DV01 for a bond."""
    vctx = build_valuation_context(
        bond,
        calendar,
        valuation_date,
        settlement_date=settlement_date,
        schedule=schedule,
    )
    return compute_risk_from_context(vctx, yield_rate, compounding)


def compute_fd_risk(
    vctx: ValuationContext,
    yield_rate: Decimal,
    compounding: CompoundingConvention = CompoundingConvention.STREET,
    bump: Decimal = Decimal("0.0001"),
) -> tuple[Decimal, Decimal, Decimal]:
    """Return central finite-difference `(mod_duration, convexity, dv01)` for validation."""
    with localcontext() as lctx:
        lctx.prec = _RISK_PREC
        p0, _, _ = price_and_derivatives_from_context(vctx, yield_rate, compounding)
        p_up, _, _ = price_and_derivatives_from_context(vctx, yield_rate + bump, compounding)
        p_dn, _, _ = price_and_derivatives_from_context(vctx, yield_rate - bump, compounding)
        dp_fd = (p_up - p_dn) / (Decimal("2") * bump)
        d2p_fd = (p_up - Decimal("2") * p0 + p_dn) / (bump * bump)
        mod_dur_fd = -dp_fd / p0
        conv_fd = d2p_fd / p0
        dv01_fd = ((p_dn - p_up) / Decimal("2")) * (Decimal("0.0001") / bump)
    return +mod_dur_fd, +conv_fd, +dv01_fd
