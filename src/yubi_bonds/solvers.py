"""Deterministic yield-from-price solver using safeguarded Newton-Raphson with bisection fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, getcontext, localcontext
from typing import Literal

from yubi_bonds.calendars import HolidayCalendar
from yubi_bonds.daycount import year_fraction
from yubi_bonds.errors import PricingError, SolverError
from yubi_bonds.models import BondTermSheet, CompoundingConvention, CouponFrequency, DayCountConvention
from yubi_bonds.pricing_ref import (
    PreparedCashFlow,
    ValuationContext,
    _period_icma_length,
    build_valuation_context,
    price_and_derivatives_from_context,
)
from yubi_bonds.schedule import BondSchedule

_SOLVER_PREC = 34


@dataclass(frozen=True, slots=True)
class YieldSolveResult:
    """Output of yield-from-price root finding."""

    yield_rate: Decimal
    iterations: int
    price_residual: Decimal
    method: str


def _domain_lower_bound(comp_freq: int, compounding: CompoundingConvention) -> Decimal:
    if compounding == CompoundingConvention.CONTINUOUS:
        return Decimal("-50")
    f_eff = Decimal("1") if compounding == CompoundingConvention.ANNUAL else Decimal(comp_freq)
    return -f_eff + Decimal("1e-7")


def _build_bracket_candidates(
    y_min: Decimal,
    y_guess: Decimal,
    compounding: CompoundingConvention,
) -> list[Decimal]:
    base_grid = [
        Decimal("-0.99"),
        Decimal("-0.9"),
        Decimal("-0.5"),
        Decimal("-0.2"),
        Decimal("-0.05"),
        Decimal("0"),
        Decimal("0.02"),
        Decimal("0.05"),
        Decimal("0.10"),
        Decimal("0.25"),
        Decimal("0.50"),
        Decimal("1.0"),
        Decimal("2.0"),
        Decimal("5.0"),
        Decimal("10.0"),
        Decimal("25.0"),
        Decimal("50.0"),
    ]
    if compounding == CompoundingConvention.CONTINUOUS:
        base_grid = [Decimal("-20"), Decimal("-10"), Decimal("-5"), Decimal("-2"), *base_grid]
    candidates = [y_min, *base_grid]
    if y_guess > y_min:
        candidates.append(y_guess)
    # Deduplicate and sort deterministically
    return sorted({c for c in candidates if c >= y_min})


def solve_yield_from_context(
    vctx: ValuationContext,
    target_price: Decimal,
    *,
    price_type: Literal["clean", "dirty"] = "clean",
    compounding: CompoundingConvention = CompoundingConvention.STREET,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
    initial_guess: Decimal | None = None,
) -> YieldSolveResult:
    """Solve yield-to-maturity from clean or dirty price using safeguarded Newton-Raphson."""
    if vctx.is_at_maturity:
        raise SolverError(
            "Yield is undefined when settlement_date equals maturity_date",
            details={"isin": vctx.bond.isin, "settlement_date": vctx.settlement_date.isoformat()},
        )
    if max_iter < 1:
        raise SolverError("max_iter must be >= 1")

    target_dirty = (
        target_price + vctx.accrued_per_100 if price_type == "clean" else target_price
    )
    if target_dirty <= Decimal("0"):
        raise SolverError(
            f"Target dirty price ({target_dirty}) must be strictly positive",
            details={"isin": vctx.bond.isin, "target_dirty": str(target_dirty)},
        )

    outer_ctx = getcontext()
    y_min = _domain_lower_bound(vctx.compounding_freq, compounding)
    y_guess = (
        initial_guess
        if initial_guess is not None
        else (vctx.bond.coupon_rate if vctx.bond.coupon_rate > Decimal("0") else Decimal("0.05"))
    )
    if y_guess <= y_min:
        y_guess = Decimal("0.05")

    with localcontext() as lctx:
        lctx.prec = _SOLVER_PREC

        def eval_fn(y_val: Decimal) -> tuple[Decimal, Decimal]:
            p, dp, _ = price_and_derivatives_from_context(vctx, y_val, compounding)
            return p - target_dirty, dp

        # Quick check at initial guess
        try:
            f0, dp0 = eval_fn(y_guess)
            if abs(f0) <= tol:
                return YieldSolveResult(
                    yield_rate=outer_ctx.plus(y_guess),
                    iterations=0,
                    price_residual=outer_ctx.plus(f0),
                    method="initial_guess",
                )
        except PricingError:
            pass

        # Deterministic bracket scan
        candidates = _build_bracket_candidates(y_min, y_guess, compounding)
        lo: Decimal | None = None
        hi: Decimal | None = None
        f_lo = Decimal("0")
        f_hi = Decimal("0")

        prev_y: Decimal | None = None
        prev_f = Decimal("0")
        for cand in candidates:
            try:
                fc, _ = eval_fn(cand)
            except PricingError:
                continue
            if abs(fc) <= tol:
                return YieldSolveResult(
                    yield_rate=outer_ctx.plus(cand),
                    iterations=0,
                    price_residual=outer_ctx.plus(fc),
                    method="bracket_hit",
                )
            if fc > Decimal("0"):
                lo = cand
                f_lo = fc
            elif fc < Decimal("0") and lo is not None:
                hi = cand
                f_hi = fc
                break
            elif fc < Decimal("0") and prev_y is None:
                # Even at y_min, price is below target -> impossible
                break
            prev_y = cand
            prev_f = fc

        if lo is None or hi is None:
            raise SolverError(
                "Target price cannot be bracketed within valid yield domain",
                details={
                    "isin": vctx.bond.isin,
                    "target_dirty": str(target_dirty),
                    "y_min": str(y_min),
                },
            )

        # Safeguarded Newton-Raphson with guaranteed bisection fallback (rtsafe)
        y = y_guess if lo < y_guess < hi else (lo + hi) / Decimal("2")
        prev_step = hi - lo
        step = prev_step
        used_fallback = False

        for it in range(1, max_iter + 1):
            fy, dfy = eval_fn(y)
            if fy > Decimal("0"):
                lo = y
                f_lo = fy
            else:
                hi = y
                f_hi = fy

            if abs(fy) <= tol and (abs(step) <= tol or (hi - lo) <= tol or (dfy != 0 and abs(fy / dfy) <= tol)):
                return YieldSolveResult(
                    yield_rate=outer_ctx.plus(y),
                    iterations=it,
                    price_residual=outer_ctx.plus(fy),
                    method="newton_bisection_fallback" if used_fallback else "newton",
                )

            # Decide between Newton step and bisection
            newton_ok = False
            if dfy != Decimal("0"):
                cand_step = fy / dfy
                y_newton = y - cand_step
                # Stay strictly inside (lo, hi) and ensure sufficient decrease
                if lo < y_newton < hi and abs(Decimal("2") * fy) <= abs(prev_step * dfy):
                    prev_step = step
                    step = cand_step
                    y = y_newton
                    newton_ok = True

            if not newton_ok:
                used_fallback = True
                prev_step = step
                y_mid = (lo + hi) / Decimal("2")
                step = y_mid - y
                y = y_mid

            if abs(step) <= tol * Decimal("1e-2") and abs(fy) <= tol:
                fy_chk, _ = eval_fn(y)
                if abs(fy_chk) <= tol:
                    return YieldSolveResult(
                        yield_rate=outer_ctx.plus(y),
                        iterations=it,
                        price_residual=outer_ctx.plus(fy_chk),
                        method="newton_bisection_fallback" if used_fallback else "newton",
                    )

        # Final check after max_iter
        fy_final, _ = eval_fn(y)
        if abs(fy_final) <= tol:
            return YieldSolveResult(
                yield_rate=outer_ctx.plus(y),
                iterations=max_iter,
                price_residual=outer_ctx.plus(fy_final),
                method="newton_bisection_fallback" if used_fallback else "newton",
            )

        raise SolverError(
            f"Yield solver did not converge within {max_iter} iterations",
            details={
                "isin": vctx.bond.isin,
                "iterations": max_iter,
                "last_estimate": str(outer_ctx.plus(y)),
                "last_residual": str(outer_ctx.plus(fy_final)),
            },
        )


def solve_yield_from_price(
    bond: BondTermSheet,
    calendar: HolidayCalendar,
    valuation_date: date,
    target_price: Decimal,
    *,
    price_type: Literal["clean", "dirty"] = "clean",
    compounding: CompoundingConvention = CompoundingConvention.STREET,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
    settlement_date: date | None = None,
    schedule: BondSchedule | None = None,
) -> YieldSolveResult:
    """Convenience wrapper building ValuationContext and solving yield from price."""
    vctx = build_valuation_context(
        bond,
        calendar,
        valuation_date,
        settlement_date=settlement_date,
        schedule=schedule,
    )
    return solve_yield_from_context(
        vctx,
        target_price,
        price_type=price_type,
        compounding=compounding,
        tol=tol,
        max_iter=max_iter,
    )


@dataclass(frozen=True, slots=True)
class WorkoutYield:
    """Yield solved to a specific call or put exercise date."""

    option_type: Literal["call", "put"]
    exercise_date: date
    exercise_price: Decimal
    yield_rate: Decimal | None
    iterations: int
    status: str  # "solved" | "at_settlement"


@dataclass(frozen=True, slots=True)
class OptionAnalysisResult:
    """Yield-to-maturity, yield-to-call, yield-to-put, and yield-to-worst summary."""

    isin: str
    settlement_date: date
    yield_to_maturity: Decimal
    yield_to_call: Decimal | None
    yield_to_put: Decimal | None
    yield_to_worst: Decimal
    worst_date: date
    call_yields: tuple[WorkoutYield, ...]
    put_yields: tuple[WorkoutYield, ...]


def build_workout_context(
    vctx: ValuationContext,
    calendar: HolidayCalendar,
    workout_date: date,
    workout_clean_price: Decimal,
) -> ValuationContext:
    """Truncate `ValuationContext` to a call/put `workout_date` at `workout_clean_price` per 100 face."""
    bond = vctx.bond
    sched = vctx.schedule
    settle = vctx.settlement_date
    if workout_date <= settle:
        raise SolverError(
            f"Workout date {workout_date} must be strictly after settlement_date {settle}"
        )
    if workout_date > bond.maturity_date:
        raise SolverError(
            f"Workout date {workout_date} is after maturity_date {bond.maturity_date}"
        )

    scale = Decimal("100") / bond.face_value
    outer_ctx = getcontext()
    flows: list[PreparedCashFlow] = []
    comp_freq = vctx.compounding_freq

    with localcontext() as lctx:
        lctx.prec = _SOLVER_PREC

        if bond.coupon_frequency == CouponFrequency.ZERO:
            t_rem = year_fraction(
                settle,
                workout_date,
                bond.day_count,
                frequency=bond.coupon_frequency,
                termination_date=workout_date,
            )
            cf_100 = workout_clean_price
            flows.append(
                PreparedCashFlow(
                    payment_date=calendar.adjust(workout_date, bond.business_day_convention),
                    cash_flow_per_100=outer_ctx.plus(cf_100),
                    period_time=outer_ctx.plus(Decimal(comp_freq) * t_rem),
                    time_years=outer_ctx.plus(t_rem),
                )
            )
        else:
            f_dec = Decimal(comp_freq)
            active_idx: int | None = None
            for idx, row in enumerate(sched.periods):
                if row.accrual_start <= settle < row.accrual_end:
                    active_idx = idx
                    break
            assert active_idx is not None

            cum_periods = Decimal("0")
            for idx in range(active_idx, len(sched.periods)):
                row = sched.periods[idx]
                period_len = _period_icma_length(row, bond)

                if row.unadjusted_end < workout_date:
                    # Full intermediate period before workout_date
                    if idx == active_idx:
                        if settle == row.accrual_start:
                            rem_frac = Decimal("1")
                        else:
                            acc_yf = year_fraction(
                                row.accrual_start,
                                settle,
                                bond.day_count,
                                frequency=bond.coupon_frequency,
                                termination_date=bond.maturity_date,
                                quasi_periods=(
                                    row.quasi_periods
                                    if bond.day_count == DayCountConvention.ACT_ACT_ICMA
                                    else None
                                ),
                            )
                            rem_frac = (row.year_fraction - acc_yf) / row.year_fraction
                        cum_periods += period_len * max(rem_frac, Decimal("0"))
                    else:
                        cum_periods += period_len

                    flows.append(
                        PreparedCashFlow(
                            payment_date=row.payment_date,
                            cash_flow_per_100=outer_ctx.plus(row.total_cash_flow * scale),
                            period_time=outer_ctx.plus(cum_periods),
                            time_years=outer_ctx.plus(cum_periods / f_dec),
                        )
                    )
                else:
                    # Workout date lands on row.unadjusted_end or strictly inside row
                    if workout_date == row.unadjusted_end:
                        stub_coupon = row.coupon_amount * scale
                        frac_to_workout = Decimal("1")
                    else:
                        stub_yf = year_fraction(
                            row.accrual_start,
                            workout_date,
                            bond.day_count,
                            frequency=bond.coupon_frequency,
                            termination_date=workout_date,
                            quasi_periods=(
                                row.quasi_periods
                                if bond.day_count == DayCountConvention.ACT_ACT_ICMA
                                else None
                            ),
                        )
                        stub_coupon = row.notional_start * row.coupon_rate * stub_yf * scale
                        frac_to_workout = (
                            stub_yf / row.year_fraction if row.year_fraction > Decimal("0") else Decimal("0")
                        )

                    if idx == active_idx:
                        if settle == row.accrual_start:
                            frac_settled = Decimal("0")
                        else:
                            acc_yf = year_fraction(
                                row.accrual_start,
                                settle,
                                bond.day_count,
                                frequency=bond.coupon_frequency,
                                termination_date=bond.maturity_date,
                                quasi_periods=(
                                    row.quasi_periods
                                    if bond.day_count == DayCountConvention.ACT_ACT_ICMA
                                    else None
                                ),
                            )
                            frac_settled = (
                                acc_yf / row.year_fraction if row.year_fraction > Decimal("0") else Decimal("0")
                            )
                        cum_periods += period_len * max(frac_to_workout - frac_settled, Decimal("0"))
                    else:
                        cum_periods += period_len * frac_to_workout

                    redemption_100 = row.notional_start * (workout_clean_price / Decimal("100")) * scale
                    cf_final = stub_coupon + redemption_100
                    flows.append(
                        PreparedCashFlow(
                            payment_date=calendar.adjust(workout_date, bond.business_day_convention),
                            cash_flow_per_100=outer_ctx.plus(cf_final),
                            period_time=outer_ctx.plus(cum_periods),
                            time_years=outer_ctx.plus(cum_periods / f_dec),
                        )
                    )
                    break

    return ValuationContext(
        bond=bond,
        schedule=sched,
        settlement_date=settle,
        accrued_per_100=vctx.accrued_per_100,
        future_flows=tuple(flows),
        compounding_freq=comp_freq,
        is_at_maturity=False,
        at_maturity_redemption_per_100=Decimal("0"),
    )


def solve_call_put_worst(
    bond: BondTermSheet,
    calendar: HolidayCalendar,
    valuation_date: date,
    target_price: Decimal,
    *,
    price_type: Literal["clean", "dirty"] = "clean",
    compounding: CompoundingConvention = CompoundingConvention.STREET,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
    settlement_date: date | None = None,
    schedule: BondSchedule | None = None,
) -> OptionAnalysisResult:
    """Compute YTM, YTC across call schedule, YTP across put schedule, and Yield-to-Worst."""
    vctx = build_valuation_context(
        bond,
        calendar,
        valuation_date,
        settlement_date=settlement_date,
        schedule=schedule,
    )
    ytm_res = solve_yield_from_context(
        vctx,
        target_price,
        price_type=price_type,
        compounding=compounding,
        tol=tol,
        max_iter=max_iter,
    )
    ytm = ytm_res.yield_rate

    call_results: list[WorkoutYield] = []
    for opt in bond.call_schedule:
        if opt.date < vctx.settlement_date:
            continue
        if opt.date == vctx.settlement_date:
            call_results.append(
                WorkoutYield(
                    option_type="call",
                    exercise_date=opt.date,
                    exercise_price=opt.price,
                    yield_rate=None,
                    iterations=0,
                    status="at_settlement",
                )
            )
            continue
        wctx = build_workout_context(vctx, calendar, opt.date, opt.price)
        wres = solve_yield_from_context(
            wctx,
            target_price,
            price_type=price_type,
            compounding=compounding,
            tol=tol,
            max_iter=max_iter,
        )
        call_results.append(
            WorkoutYield(
                option_type="call",
                exercise_date=opt.date,
                exercise_price=opt.price,
                yield_rate=wres.yield_rate,
                iterations=wres.iterations,
                status="solved",
            )
        )

    put_results: list[WorkoutYield] = []
    for opt in bond.put_schedule:
        if opt.date < vctx.settlement_date:
            continue
        if opt.date == vctx.settlement_date:
            put_results.append(
                WorkoutYield(
                    option_type="put",
                    exercise_date=opt.date,
                    exercise_price=opt.price,
                    yield_rate=None,
                    iterations=0,
                    status="at_settlement",
                )
            )
            continue
        wctx = build_workout_context(vctx, calendar, opt.date, opt.price)
        wres = solve_yield_from_context(
            wctx,
            target_price,
            price_type=price_type,
            compounding=compounding,
            tol=tol,
            max_iter=max_iter,
        )
        put_results.append(
            WorkoutYield(
                option_type="put",
                exercise_date=opt.date,
                exercise_price=opt.price,
                yield_rate=wres.yield_rate,
                iterations=wres.iterations,
                status="solved",
            )
        )

    valid_calls = [c for c in call_results if c.yield_rate is not None]
    valid_puts = [p for p in put_results if p.yield_rate is not None]

    ytc = min((c.yield_rate for c in valid_calls), default=None)  # type: ignore[type-var]
    ytp = max((p.yield_rate for p in valid_puts), default=None)  # type: ignore[type-var]

    # Yield-to-worst is minimum over YTM and callable workout yields
    worst_y = ytm
    worst_d = bond.maturity_date
    for c in valid_calls:
        assert c.yield_rate is not None
        if c.yield_rate < worst_y:
            worst_y = c.yield_rate
            worst_d = c.exercise_date

    return OptionAnalysisResult(
        isin=bond.isin,
        settlement_date=vctx.settlement_date,
        yield_to_maturity=ytm,
        yield_to_call=ytc,
        yield_to_put=ytp,
        yield_to_worst=worst_y,
        worst_date=worst_d,
        call_yields=tuple(call_results),
        put_yields=tuple(put_results),
    )
