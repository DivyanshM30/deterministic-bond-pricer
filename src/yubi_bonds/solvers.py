"""Deterministic yield-from-price solver using safeguarded Newton-Raphson with bisection fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, getcontext, localcontext
from typing import Literal

from yubi_bonds.calendars import HolidayCalendar
from yubi_bonds.errors import PricingError, SolverError
from yubi_bonds.models import BondTermSheet, CompoundingConvention
from yubi_bonds.pricing_ref import (
    ValuationContext,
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
