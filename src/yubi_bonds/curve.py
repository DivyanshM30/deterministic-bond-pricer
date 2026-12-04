"""Yield curve bootstrapping, log-linear discount factor interpolation, PV, Z-spread, and G-spread."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, getcontext, localcontext
from typing import Literal

from yubi_bonds.errors import CurveError, PricingError, SolverError
from yubi_bonds.models import CompoundingConvention, CouponFrequency, YieldCurveInput
from yubi_bonds.pricing_ref import ValuationContext

_CURVE_PREC = 34


def _dec_ln(x: Decimal) -> Decimal:
    if x <= Decimal("0"):
        raise CurveError(f"Cannot take log of non-positive discount factor {x}")
    return x.ln()


def _zero_rate_to_df(
    t: Decimal,
    rate: Decimal,
    compounding: CompoundingConvention,
    freq: int,
) -> Decimal:
    if compounding == CompoundingConvention.CONTINUOUS:
        return (-rate * t).exp()
    f_dec = Decimal("1") if compounding == CompoundingConvention.ANNUAL else Decimal(freq)
    base = Decimal("1") + (rate / f_dec)
    if base <= Decimal("0"):
        raise CurveError(f"Non-positive compounding base {base} for zero rate {rate}")
    return base ** (-(f_dec * t))


def _df_at_segment(
    t: Decimal,
    t0: Decimal,
    ln_df0: Decimal,
    t1: Decimal,
    ln_df1: Decimal,
) -> Decimal:
    w = (t - t0) / (t1 - t0)
    return (ln_df0 + w * (ln_df1 - ln_df0)).exp()


@dataclass(frozen=True, slots=True)
class DiscountCurve:
    """Immutable discount-factor curve with log-linear interpolation on discount factors."""

    name: str
    tenors: tuple[Decimal, ...]          # Includes t=0 at index 0
    discount_factors: tuple[Decimal, ...]  # DF(0)=1 at index 0
    log_dfs: tuple[Decimal, ...]         # ln(DF(0))=0 at index 0
    source_quote_type: Literal["zero", "par"]
    source_compounding: CompoundingConvention
    source_par_frequency: CouponFrequency
    source_quotes: tuple[tuple[Decimal, Decimal], ...]

    @classmethod
    def from_input(cls, curve_input: YieldCurveInput) -> DiscountCurve:
        """Construct and optionally bootstrap a `DiscountCurve` from `YieldCurveInput`."""
        outer_ctx = getcontext()
        with localcontext() as lctx:
            lctx.prec = _CURVE_PREC
            tenors: list[Decimal] = [Decimal("0")]
            dfs: list[Decimal] = [Decimal("1")]
            ln_dfs: list[Decimal] = [Decimal("0")]
            quotes = tuple((pt.tenor_years, pt.rate) for pt in curve_input.points)

            if curve_input.quote_type == "zero":
                freq = (
                    2
                    if curve_input.par_frequency == CouponFrequency.ZERO
                    else curve_input.par_frequency.periods_per_year
                )
                for t, r in quotes:
                    df = _zero_rate_to_df(t, r, curve_input.compounding, freq)
                    if df <= Decimal("0"):
                        raise CurveError(f"Non-positive discount factor at tenor {t}")
                    tenors.append(t)
                    dfs.append(df)
                    ln_dfs.append(_dec_ln(df))
            else:
                # Bootstrap par yields sequentially using log-linear DF interpolation for intermediate dates
                f_int = curve_input.par_frequency.periods_per_year
                f_dec = Decimal(f_int)
                dt = Decimal("1") / f_dec

                for t_mat, par_rate in quotes:
                    # Generate coupon payment dates up to t_mat
                    pay_times: list[Decimal] = []
                    # Step backward from t_mat by dt so stub (if any) is at front
                    cur = t_mat
                    while cur > Decimal("1e-12"):
                        pay_times.append(cur)
                        cur -= dt
                    pay_times.reverse()
                    # Payment accrual fractions (short front stub if pay_times[0] < dt)
                    deltas: list[Decimal] = []
                    prev_t = Decimal("0")
                    for pt in pay_times:
                        deltas.append(pt - prev_t)
                        prev_t = pt

                    t_prev_pillar = tenors[-1]
                    ln_df_prev = ln_dfs[-1]

                    # Known PV from payments <= t_prev_pillar
                    known_pv = Decimal("0")
                    unknown_terms: list[tuple[Decimal, Decimal]] = []
                    for pt, d_t in zip(pay_times, deltas):
                        cf = par_rate * d_t
                        if pt <= t_prev_pillar:
                            known_pv += cf * _interp_df_raw(pt, tenors, ln_dfs)
                        else:
                            unknown_terms.append((pt, cf))

                    # Solve for ln_df_new at t_mat such that known_pv + unknown_pv + DF(t_mat) = 1
                    # Note: unknown_terms includes the final coupon at t_mat
                    def par_residual(ln_df_cand: Decimal) -> Decimal:
                        pv = known_pv + ln_df_cand.exp()
                        for pt, cf in unknown_terms:
                            pv += cf * _df_at_segment(pt, t_prev_pillar, ln_df_prev, t_mat, ln_df_cand)
                        return pv - Decimal("1")

                    # Bracket ln_df_cand in [-50, +10] (DF in (e^-50, e^10))
                    lo_ln = Decimal("-30")
                    hi_ln = Decimal("5")
                    f_lo = par_residual(lo_ln)
                    f_hi = par_residual(hi_ln)
                    if f_lo > Decimal("0") or f_hi < Decimal("0"):
                        raise CurveError(
                            f"Cannot bootstrap par curve at tenor {t_mat} with rate {par_rate}"
                        )
                    # Note par_residual is strictly increasing in ln_df_cand
                    for _ in range(120):
                        mid = (lo_ln + hi_ln) / Decimal("2")
                        f_mid = par_residual(mid)
                        if abs(f_mid) <= Decimal("1e-26") or (hi_ln - lo_ln) <= Decimal("1e-26"):
                            ln_df_new = mid
                            break
                        if f_mid < Decimal("0"):
                            lo_ln = mid
                        else:
                            hi_ln = mid
                    else:
                        ln_df_new = (lo_ln + hi_ln) / Decimal("2")

                    df_new = ln_df_new.exp()
                    if df_new <= Decimal("0"):
                        raise CurveError(f"Bootstrapped non-positive DF at tenor {t_mat}")
                    tenors.append(t_mat)
                    dfs.append(df_new)
                    ln_dfs.append(ln_df_new)

        return cls(
            name=curve_input.name,
            tenors=tuple(outer_ctx.plus(x) for x in tenors),
            discount_factors=tuple(outer_ctx.plus(x) for x in dfs),
            log_dfs=tuple(outer_ctx.plus(x) for x in ln_dfs),
            source_quote_type=curve_input.quote_type,
            source_compounding=curve_input.compounding,
            source_par_frequency=curve_input.par_frequency,
            source_quotes=quotes,
        )

    def discount_factor(self, t: Decimal) -> Decimal:
        """Return DF(t) via log-linear interpolation (flat forward extrapolation beyond max tenor)."""
        if t < Decimal("0"):
            raise CurveError(f"Negative tenor {t} is invalid for discount factor lookup")
        if t == Decimal("0"):
            return Decimal("1")
        outer_ctx = getcontext()
        with localcontext() as lctx:
            lctx.prec = _CURVE_PREC
            df = _interp_df_raw(t, self.tenors, self.log_dfs)
        return outer_ctx.plus(df)

    def zero_rate(
        self,
        t: Decimal,
        compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS,
        freq: int = 2,
    ) -> Decimal:
        """Return zero rate at tenor `t` under `compounding`."""
        if t <= Decimal("0"):
            raise CurveError("Zero rate requires t > 0")
        outer_ctx = getcontext()
        with localcontext() as lctx:
            lctx.prec = _CURVE_PREC
            df = _interp_df_raw(t, self.tenors, self.log_dfs)
            if compounding == CompoundingConvention.CONTINUOUS:
                r = -df.ln() / t
            else:
                f_dec = Decimal("1") if compounding == CompoundingConvention.ANNUAL else Decimal(freq)
                r = f_dec * ((df ** (Decimal("-1") / (f_dec * t))) - Decimal("1"))
        return outer_ctx.plus(r)

    def par_yield(
        self,
        maturity_years: Decimal,
        compounding: CompoundingConvention = CompoundingConvention.STREET,
        freq: int = 2,
    ) -> Decimal:
        """Compute benchmark par yield at `maturity_years`, matching `compounding` and `freq`.

        If the curve input was `par` with matching frequency and STREET compounding,
        linearly interpolates the input par quotes. Otherwise derives exact par yield
        from the bootstrapped/zero discount curve.
        """
        if maturity_years <= Decimal("0"):
            raise CurveError("Par yield requires maturity_years > 0")

        outer_ctx = getcontext()
        with localcontext() as lctx:
            lctx.prec = _CURVE_PREC
            # Exact match to input par quotes when conventions align
            if (
                self.source_quote_type == "par"
                and compounding == CompoundingConvention.STREET
                and freq == self.source_par_frequency.periods_per_year
            ):
                pts = self.source_quotes
                if maturity_years <= pts[0][0]:
                    return outer_ctx.plus(pts[0][1])
                if maturity_years >= pts[-1][0]:
                    return outer_ctx.plus(pts[-1][1])
                for i in range(len(pts) - 1):
                    t0, r0 = pts[i]
                    t1, r1 = pts[i + 1]
                    if t0 <= maturity_years <= t1:
                        w = (maturity_years - t0) / (t1 - t0)
                        return outer_ctx.plus(r0 + w * (r1 - r0))

            # Derive par yield from discount factors at frequency f_eff
            f_eff = 1 if compounding == CompoundingConvention.ANNUAL else freq
            dt = Decimal("1") / Decimal(f_eff)

            pay_times: list[Decimal] = []
            cur = maturity_years
            while cur > Decimal("1e-12"):
                pay_times.append(cur)
                cur -= dt
            pay_times.reverse()

            annuity = Decimal("0")
            prev_t = Decimal("0")
            for pt in pay_times:
                annuity += (pt - prev_t) * _interp_df_raw(pt, self.tenors, self.log_dfs)
                prev_t = pt

            df_mat = _interp_df_raw(maturity_years, self.tenors, self.log_dfs)
            if annuity <= Decimal("0"):
                raise CurveError("Degenerate zero annuity while computing par yield")
            par_street = (Decimal("1") - df_mat) / annuity

            if compounding == CompoundingConvention.CONTINUOUS:
                # Convert effective frequency-f rate to continuously compounded equivalent
                f_dec = Decimal(f_eff)
                par_out = f_dec * (Decimal("1") + par_street / f_dec).ln()
            else:
                par_out = par_street

        return outer_ctx.plus(par_out)


def _interp_df_raw(
    t: Decimal,
    tenors: tuple[Decimal, ...] | list[Decimal],
    log_dfs: tuple[Decimal, ...] | list[Decimal],
) -> Decimal:
    """Internal high-precision log-linear DF lookup."""
    if t == Decimal("0"):
        return Decimal("1")
    if len(tenors) == 2:
        # Only (0, t1) exists
        return (log_dfs[1] * (t / tenors[1])).exp()
    if t >= tenors[-1]:
        return _df_at_segment(t, tenors[-2], log_dfs[-2], tenors[-1], log_dfs[-1])
    for i in range(len(tenors) - 1):
        if tenors[i] <= t <= tenors[i + 1]:
            return _df_at_segment(t, tenors[i], log_dfs[i], tenors[i + 1], log_dfs[i + 1])
    raise CurveError(f"Tenor {t} outside curve domain")


def price_from_curve(vctx: ValuationContext, curve: DiscountCurve) -> tuple[Decimal, Decimal]:
    """Return unrounded `(clean_price, dirty_price)` per 100 face by discounting cash flows on `curve`."""
    if vctx.is_at_maturity:
        p = vctx.at_maturity_redemption_per_100
        return p, p

    outer_ctx = getcontext()
    with localcontext() as lctx:
        lctx.prec = _CURVE_PREC
        dirty = Decimal("0")
        for flow in vctx.future_flows:
            df = _interp_df_raw(flow.time_years, curve.tenors, curve.log_dfs)
            dirty += flow.cash_flow_per_100 * df
        clean = dirty - vctx.accrued_per_100
    return outer_ctx.plus(clean), outer_ctx.plus(dirty)


def solve_z_spread(
    vctx: ValuationContext,
    curve: DiscountCurve,
    target_price: Decimal,
    *,
    price_type: Literal["clean", "dirty"] = "clean",
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 120,
) -> Decimal:
    """Solve continuously-compounded Z-spread `z` so PV(curve + z) == target_dirty."""
    if vctx.is_at_maturity:
        raise SolverError("Z-spread is undefined on maturity_date")

    target_dirty = (
        target_price + vctx.accrued_per_100 if price_type == "clean" else target_price
    )
    if target_dirty <= Decimal("0"):
        raise SolverError(f"Target dirty price ({target_dirty}) must be strictly positive")

    outer_ctx = getcontext()
    with localcontext() as lctx:
        lctx.prec = _CURVE_PREC
        base_pvs = [
            (flow.time_years, flow.cash_flow_per_100 * _interp_df_raw(flow.time_years, curve.tenors, curve.log_dfs))
            for flow in vctx.future_flows
        ]

        def eval_z(z: Decimal) -> tuple[Decimal, Decimal]:
            pv = Decimal("0")
            dpv = Decimal("0")
            for t, b_pv in base_pvs:
                e = (-z * t).exp()
                term = b_pv * e
                pv += term
                dpv -= t * term
            return pv - target_dirty, dpv

        # Bracket z in [-5, +5] (expand if needed up to [-50, +50])
        lo = Decimal("-0.5")
        hi = Decimal("0.5")
        for bound in (Decimal("1"), Decimal("5"), Decimal("20"), Decimal("50")):
            f_lo, _ = eval_z(lo)
            f_hi, _ = eval_z(hi)
            if f_lo >= Decimal("0") >= f_hi:
                break
            lo = -bound
            hi = bound
        else:
            f_lo, _ = eval_z(lo)
            f_hi, _ = eval_z(hi)
            if not (f_lo >= Decimal("0") >= f_hi):
                raise SolverError("Target price cannot be bracketed for Z-spread")

        z = Decimal("0") if lo < Decimal("0") < hi else (lo + hi) / Decimal("2")
        prev_step = hi - lo
        step = prev_step

        for _ in range(max_iter):
            fz, dfz = eval_z(z)
            if fz > Decimal("0"):
                lo = z
            else:
                hi = z
            if abs(fz) <= tol and (abs(step) <= tol or (hi - lo) <= tol or (dfz != 0 and abs(fz / dfz) <= tol)):
                return outer_ctx.plus(z)

            newton_ok = False
            if dfz != Decimal("0"):
                cand_step = fz / dfz
                z_new = z - cand_step
                if lo < z_new < hi and abs(Decimal("2") * fz) <= abs(prev_step * dfz):
                    prev_step = step
                    step = cand_step
                    z = z_new
                    newton_ok = True
            if not newton_ok:
                prev_step = step
                z_mid = (lo + hi) / Decimal("2")
                step = z_mid - z
                z = z_mid

        fz_fin, _ = eval_z(z)
        if abs(fz_fin) <= tol:
            return outer_ctx.plus(z)
        raise SolverError("Z-spread solver failed to converge within max_iter")


def compute_g_spread(
    vctx: ValuationContext,
    curve: DiscountCurve,
    bond_ytm: Decimal,
    compounding: CompoundingConvention = CompoundingConvention.STREET,
) -> Decimal:
    """Compute G-spread = bond_ytm - interpolated benchmark par yield at bond maturity."""
    if vctx.is_at_maturity or not vctx.future_flows:
        raise PricingError("G-spread is undefined on maturity_date")
    t_mat = vctx.future_flows[-1].time_years
    bench_par = curve.par_yield(
        t_mat,
        compounding=compounding,
        freq=vctx.compounding_freq,
    )
    return bond_ytm - bench_par
