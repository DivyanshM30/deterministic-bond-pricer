"""Vectorised NumPy batch bond pricing, curve pricing, risk, and yield solving."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from yubi_bonds.curve import DiscountCurve
from yubi_bonds.models import CompoundingConvention
from yubi_bonds.pricing_ref import ValuationContext

_COMP_TO_INT = {
    CompoundingConvention.STREET: 0,
    CompoundingConvention.ANNUAL: 1,
    CompoundingConvention.CONTINUOUS: 2,
}


@dataclass(frozen=True, slots=True)
class PreparedBatch:
    """Precomputed contiguous CSR-like NumPy representation of a bond batch."""

    n_bonds: int
    isins: tuple[str, ...]
    accrued: NDArray[np.float64]             # (N,)
    comp_freq: NDArray[np.float64]           # (N,)
    is_at_maturity: NDArray[np.bool_]        # (N,)
    maturity_redemption: NDArray[np.float64] # (N,)
    offsets: NDArray[np.int64]               # (N,) start indices into flow arrays
    flow_bond_idx: NDArray[np.int32]         # (M,)
    flow_cf: NDArray[np.float64]             # (M,)
    flow_p: NDArray[np.float64]              # (M,)
    flow_t: NDArray[np.float64]              # (M,)
    initial_guesses: NDArray[np.float64]     # (N,)

    @classmethod
    def from_contexts(cls, contexts: Sequence[ValuationContext]) -> PreparedBatch:
        """Compile a sequence of `ValuationContext`s into contiguous NumPy arrays."""
        n = len(contexts)
        isins = tuple(ctx.bond.isin for ctx in contexts)
        accrued = np.empty(n, dtype=np.float64)
        comp_freq = np.empty(n, dtype=np.float64)
        is_at_mat = np.empty(n, dtype=np.bool_)
        mat_red = np.zeros(n, dtype=np.float64)
        offsets = np.empty(n, dtype=np.int64)
        guesses = np.empty(n, dtype=np.float64)

        # Memoize per-context flow arrays by object identity for fast tiling/reuse
        ctx_cache: dict[
            int, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float, float, bool, float, float]
        ] = {}
        cf_chunks: list[NDArray[np.float64]] = []
        p_chunks: list[NDArray[np.float64]] = []
        t_chunks: list[NDArray[np.float64]] = []
        idx_chunks: list[NDArray[np.int32]] = []

        total_flows = 0
        for i, ctx in enumerate(contexts):
            offsets[i] = total_flows
            cid = id(ctx)
            cached = ctx_cache.get(cid)
            if cached is None:
                acc_v = float(ctx.accrued_per_100)
                cfreq_v = float(ctx.compounding_freq)
                at_mat_v = ctx.is_at_maturity
                mat_r_v = float(ctx.at_maturity_redemption_per_100) if at_mat_v else 0.0
                cr = float(ctx.bond.coupon_rate)
                guess_v = cr if cr > 0.0 else 0.05
                if at_mat_v:
                    cf_a = np.zeros(1, dtype=np.float64)
                    p_a = np.zeros(1, dtype=np.float64)
                    t_a = np.zeros(1, dtype=np.float64)
                else:
                    fls = ctx.future_flows
                    cf_a = np.array([float(f.cash_flow_per_100) for f in fls], dtype=np.float64)
                    p_a = np.array([float(f.period_time) for f in fls], dtype=np.float64)
                    t_a = np.array([float(f.time_years) for f in fls], dtype=np.float64)
                cached = (cf_a, p_a, t_a, acc_v, cfreq_v, at_mat_v, mat_r_v, guess_v)
                ctx_cache[cid] = cached

            cf_a, p_a, t_a, acc_v, cfreq_v, at_mat_v, mat_r_v, guess_v = cached
            accrued[i] = acc_v
            comp_freq[i] = cfreq_v
            is_at_mat[i] = at_mat_v
            mat_red[i] = mat_r_v
            guesses[i] = guess_v

            m = cf_a.shape[0]
            cf_chunks.append(cf_a)
            p_chunks.append(p_a)
            t_chunks.append(t_a)
            idx_chunks.append(np.full(m, i, dtype=np.int32))
            total_flows += m

        if total_flows == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int32)
            flow_bond_idx, flow_cf, flow_p, flow_t = empty_i, empty_f, empty_f, empty_f
        else:
            flow_bond_idx = np.concatenate(idx_chunks)
            flow_cf = np.concatenate(cf_chunks)
            flow_p = np.concatenate(p_chunks)
            flow_t = np.concatenate(t_chunks)

        return cls(
            n_bonds=n,
            isins=isins,
            accrued=accrued,
            comp_freq=comp_freq,
            is_at_maturity=is_at_mat,
            maturity_redemption=mat_red,
            offsets=offsets,
            flow_bond_idx=flow_bond_idx,
            flow_cf=flow_cf,
            flow_p=flow_p,
            flow_t=flow_t,
            initial_guesses=guesses,
        )


@dataclass(frozen=True, slots=True)
class FastBatchPriceResult:
    """Vectorised pricing and risk output arrays (length N)."""

    clean_price: NDArray[np.float64]
    dirty_price: NDArray[np.float64]
    accrued_interest: NDArray[np.float64]
    macaulay_duration: NDArray[np.float64]
    modified_duration: NDArray[np.float64]
    convexity: NDArray[np.float64]
    dv01: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FastBatchYieldResult:
    """Vectorised yield-from-price output arrays (length N)."""

    yield_rate: NDArray[np.float64]
    iterations: NDArray[np.int32]
    converged: NDArray[np.bool_]


def _validate_yield_domain(
    yields: NDArray[np.float64],
    batch: PreparedBatch,
    compounding: CompoundingConvention,
) -> None:
    if compounding == CompoundingConvention.CONTINUOUS:
        return
    f_eff = np.ones(batch.n_bonds, dtype=np.float64) if compounding == CompoundingConvention.ANNUAL else batch.comp_freq
    bad = (~batch.is_at_maturity) & ((1.0 + yields / f_eff) <= 0.0)
    if np.any(bad):
        idx = int(np.argmax(bad))
        raise ValueError(
            f"Yield {yields[idx]} causes non-positive compounding base for bond {batch.isins[idx]}"
        )


def price_batch_fast(
    batch: PreparedBatch,
    yields: NDArray[np.float64],
    compounding: CompoundingConvention = CompoundingConvention.STREET,
    *,
    compute_risk: bool = True,
) -> FastBatchPriceResult:
    """Price all bonds in `batch` vectorised in float64 using precomputed cash flows."""
    n = batch.n_bonds
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return FastBatchPriceResult(empty, empty, empty, empty, empty, empty, empty)

    y_arr = np.asarray(yields, dtype=np.float64)
    if y_arr.shape != (n,):
        raise ValueError(f"Expected yields shape ({n},), got {y_arr.shape}")
    _validate_yield_domain(y_arr, batch, compounding)

    y_flow = y_arr[batch.flow_bond_idx]

    if compounding == CompoundingConvention.CONTINUOUS:
        df_flow = np.exp(-y_flow * batch.flow_t)
        pv_flow = batch.flow_cf * df_flow
        dirty = np.add.reduceat(pv_flow, batch.offsets)
        if compute_risk:
            t_pv = batch.flow_t * pv_flow
            t2_pv = batch.flow_t * t_pv
            weighted_t = np.add.reduceat(t_pv, batch.offsets)
            dp = -weighted_t
            d2p = np.add.reduceat(t2_pv, batch.offsets)
    else:
        if compounding == CompoundingConvention.ANNUAL:
            f_flow = np.ones_like(y_flow)
            exp_flow = batch.flow_t
        else:
            f_flow = batch.comp_freq[batch.flow_bond_idx]
            exp_flow = batch.flow_p

        base_flow = 1.0 + y_flow / f_flow
        df_flow = np.exp(-exp_flow * np.log1p(y_flow / f_flow))
        pv_flow = batch.flow_cf * df_flow
        dirty = np.add.reduceat(pv_flow, batch.offsets)

        if compute_risk:
            t_pv = batch.flow_t * pv_flow
            weighted_t = np.add.reduceat(t_pv, batch.offsets)
            inv_base = 1.0 / base_flow
            dp_flow = -t_pv * inv_base
            d2p_flow = t_pv * (batch.flow_t + 1.0 / f_flow) * (inv_base * inv_base)
            dp = np.add.reduceat(dp_flow, batch.offsets)
            d2p = np.add.reduceat(d2p_flow, batch.offsets)

    if np.any(batch.is_at_maturity):
        mat_mask = batch.is_at_maturity
        dirty[mat_mask] = batch.maturity_redemption[mat_mask]

    acc = batch.accrued.copy()
    clean = dirty - acc

    if compute_risk:
        safe_dirty = np.where(dirty > 0.0, dirty, 1.0)
        mac_dur = np.where(batch.is_at_maturity, 0.0, weighted_t / safe_dirty)
        mod_dur = np.where(batch.is_at_maturity, 0.0, -dp / safe_dirty)
        conv = np.where(batch.is_at_maturity, 0.0, d2p / safe_dirty)
        dv01 = np.where(batch.is_at_maturity, 0.0, -dp * 1e-4)
    else:
        zeros = np.zeros(n, dtype=np.float64)
        mac_dur = zeros
        mod_dur = zeros
        conv = zeros
        dv01 = zeros

    return FastBatchPriceResult(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=acc,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=conv,
        dv01=dv01,
    )


def price_batch_curve_fast(
    batch: PreparedBatch,
    curve: DiscountCurve,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorised curve discounting returning `(clean_prices, dirty_prices)`."""
    n = batch.n_bonds
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty

    c_t = np.array([float(x) for x in curve.tenors], dtype=np.float64)
    c_ln = np.array([float(x) for x in curve.log_dfs], dtype=np.float64)
    t_vals = batch.flow_t

    if len(c_t) == 2:
        ln_df = c_ln[1] * (t_vals / c_t[1])
    else:
        idx = np.searchsorted(c_t, t_vals, side="right") - 1
        idx = np.clip(idx, 0, len(c_t) - 2)
        t0 = c_t[idx]
        t1 = c_t[idx + 1]
        w = (t_vals - t0) / (t1 - t0)
        ln_df = c_ln[idx] + w * (c_ln[idx + 1] - c_ln[idx])

    df_flow = np.exp(ln_df)
    pv_flow = batch.flow_cf * df_flow
    dirty = np.add.reduceat(pv_flow, batch.offsets)
    if np.any(batch.is_at_maturity):
        dirty[batch.is_at_maturity] = batch.maturity_redemption[batch.is_at_maturity]
    clean = dirty - batch.accrued
    return clean, dirty


def solve_yield_batch_fast(
    batch: PreparedBatch,
    target_prices: NDArray[np.float64],
    *,
    is_clean: bool = True,
    compounding: CompoundingConvention = CompoundingConvention.STREET,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> FastBatchYieldResult:
    """Vectorised safeguarded Newton-bisection yield solver across a full bond batch."""
    n = batch.n_bonds
    if n == 0:
        return FastBatchYieldResult(
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.bool_),
        )

    targets = np.asarray(target_prices, dtype=np.float64)
    target_dirty = targets + batch.accrued if is_clean else targets

    f_eff = (
        np.ones(n, dtype=np.float64)
        if compounding == CompoundingConvention.ANNUAL
        else batch.comp_freq
    )
    if compounding == CompoundingConvention.CONTINUOUS:
        y_min = np.full(n, -50.0, dtype=np.float64)
    else:
        y_min = -f_eff + 1e-6

    lo = np.maximum(y_min, -0.95)
    hi = np.full(n, 2.0, dtype=np.float64)

    def eval_p_dp(y_vec: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        y_flow = y_vec[batch.flow_bond_idx]
        if compounding == CompoundingConvention.CONTINUOUS:
            df_flow = np.exp(-y_flow * batch.flow_t)
            pv_flow = batch.flow_cf * df_flow
            p_val = np.add.reduceat(pv_flow, batch.offsets)
            dp_val = -np.add.reduceat(batch.flow_t * pv_flow, batch.offsets)
        else:
            f_flow = (
                np.ones_like(y_flow)
                if compounding == CompoundingConvention.ANNUAL
                else f_eff[batch.flow_bond_idx]
            )
            exp_flow = batch.flow_t if compounding == CompoundingConvention.ANNUAL else batch.flow_p
            df_flow = np.exp(-exp_flow * np.log1p(y_flow / f_flow))
            pv_flow = batch.flow_cf * df_flow
            p_val = np.add.reduceat(pv_flow, batch.offsets)
            dp_val = -np.add.reduceat((batch.flow_t * pv_flow) / (1.0 + y_flow / f_flow), batch.offsets)
        return p_val, dp_val

    # Expand brackets outward where needed
    for cand_hi in (2.0, 10.0, 50.0):
        p_hi, _ = eval_p_dp(hi)
        need_hi = (p_hi > target_dirty) & (~batch.is_at_maturity) & (target_dirty > 0.0)
        if not np.any(need_hi):
            break
        hi[need_hi] = cand_hi * 2.5

    p_lo, _ = eval_p_dp(lo)
    need_lo = (p_lo < target_dirty) & (~batch.is_at_maturity) & (target_dirty > 0.0)
    if np.any(need_lo):
        lo[need_lo] = y_min[need_lo]

    p_lo, _ = eval_p_dp(lo)
    p_hi, _ = eval_p_dp(hi)
    valid = (~batch.is_at_maturity) & (target_dirty > 0.0) & (p_lo >= target_dirty) & (p_hi <= target_dirty)

    y = np.clip(batch.initial_guesses, lo + 1e-9, hi - 1e-9)
    iters = np.zeros(n, dtype=np.int32)
    done = ~valid
    prev_step = hi - lo

    for it in range(1, max_iter + 1):
        if np.all(done):
            break
        p_cur, dp_cur = eval_p_dp(y)
        res = p_cur - target_dirty

        active = ~done
        pos_mask = active & (res > 0.0)
        neg_mask = active & (res <= 0.0)
        lo[pos_mask] = y[pos_mask]
        hi[neg_mask] = y[neg_mask]

        conv_now = active & (np.abs(res) <= tol)
        iters[conv_now] = it
        done[conv_now] = True

        rem = ~done
        if not np.any(rem):
            break

        safe_dp = np.where(np.abs(dp_cur) > 1e-30, dp_cur, -1.0)
        cand_step = res / safe_dp
        y_newton = y - cand_step
        in_bracket = (
            (y_newton > lo)
            & (y_newton < hi)
            & (np.abs(dp_cur) > 1e-30)
            & (np.abs(2.0 * res) <= np.abs(prev_step * safe_dp))
        )
        y_next = np.where(in_bracket, y_newton, 0.5 * (lo + hi))
        prev_step[rem] = np.where(in_bracket[rem], np.abs(cand_step[rem]), 0.5 * (hi[rem] - lo[rem]))

        step_small = rem & (np.abs(y_next - y) <= tol) & (np.abs(res) <= 1e-10)
        iters[step_small] = it
        done[step_small] = True
        y[rem] = y_next[rem]

    p_fin, _ = eval_p_dp(y)
    converged = valid & (np.abs(p_fin - target_dirty) <= 1e-9)
    y_out = np.where(converged, y, 0.0)
    return FastBatchYieldResult(yield_rate=y_out, iterations=iters, converged=converged)
