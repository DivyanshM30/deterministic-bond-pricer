"""Decoupled price elasticity of demand analytics (analytic price-yield + RFQ demand models).

Kept strictly outside the core pricing path so bond valuation remains deterministic and
independent of order/RFQ demand estimation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

import numpy as np

from yubi_bonds.errors import DegenerateDemandError

# Exact two-sided 95% Student-t critical values (97.5th percentile) for df = 1..30
_T_975_TABLE: tuple[float, ...] = (
    12.7062047,
    4.3026527,
    3.1824463,
    2.7764451,
    2.5705818,
    2.4469119,
    2.3646243,
    2.3060041,
    2.2621572,
    2.2281389,
    2.2009852,
    2.1788128,
    2.1603687,
    2.1447867,
    2.1314495,
    2.1199053,
    2.1098156,
    2.1009220,
    2.0930241,
    2.0859634,
    2.0796138,
    2.0738731,
    2.0686576,
    2.0638986,
    2.0595386,
    2.0555294,
    2.0518305,
    2.0484071,
    2.0452296,
    2.0422725,
)


def _t_critical_95(df: int) -> float:
    """Return two-sided 95% Student-t critical value for `df >= 1`."""
    if df <= 0:
        raise DegenerateDemandError(f"Degrees of freedom must be >= 1, got {df}")
    if df <= len(_T_975_TABLE):
        return _T_975_TABLE[df - 1]
    # Cornish-Fisher expansion around z = Phi^-1(0.975) for df > 30
    z = 1.959963984540054
    z2 = z * z
    z3 = z2 * z
    z5 = z3 * z2
    return z + (z3 + z) / (4.0 * df) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)


@dataclass(frozen=True, slots=True)
class ConstantElasticityResult:
    """OLS fit of log Q = a + epsilon * log P."""

    n_obs: int
    intercept_a: float
    elasticity: float
    standard_error: float
    ci_95_low: float
    ci_95_high: float
    r_squared: float


@dataclass(frozen=True, slots=True)
class LinearDemandResult:
    """OLS fit of Q = a - b * P with point elasticity and clipped revenue-maximising price."""

    n_obs: int
    intercept_a: float
    slope_b: float
    eval_price: float
    point_elasticity: float
    unconstrained_p_star: float
    clipped_p_star: float
    band_low: float
    band_high: float
    was_clipped: bool
    r_squared: float


def price_yield_elasticity(
    modified_duration: Decimal | float,
    yield_rate: Decimal | float,
) -> float:
    """Analytic price-yield elasticity: epsilon_{P,y} = (dP/P)/(dy/y) = -ModDur * y."""
    mod_d = float(modified_duration)
    y = float(yield_rate)
    if not (math.isfinite(mod_d) and math.isfinite(y)):
        raise DegenerateDemandError("modified_duration and yield_rate must be finite")
    return -mod_d * y


def _validate_pq_observations(
    observations: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    if len(observations) < 3:
        raise DegenerateDemandError(
            f"At least 3 (price, quantity) observations are required, got {len(observations)}"
        )
    prices = np.array([float(p) for p, _ in observations], dtype=np.float64)
    quantities = np.array([float(q) for _, q in observations], dtype=np.float64)

    if not (np.all(np.isfinite(prices)) and np.all(np.isfinite(quantities))):
        raise DegenerateDemandError("Observations contain non-finite price or quantity values")
    if np.any(prices <= 0.0):
        raise DegenerateDemandError("All observed prices must be strictly positive")
    if np.any(quantities <= 0.0):
        raise DegenerateDemandError("All observed quantities must be strictly positive")
    if float(np.var(prices)) <= 1e-15:
        raise DegenerateDemandError("Zero variance in observed prices")
    return prices, quantities


def fit_constant_elasticity_demand(
    observations: Sequence[tuple[float, float]],
) -> ConstantElasticityResult:
    """Fit log Q = a + epsilon * log P via closed-form OLS."""
    prices, quantities = _validate_pq_observations(observations)
    x = np.log(prices)
    y = np.log(quantities)
    n = len(prices)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-15:
        raise DegenerateDemandError("Zero variance in log prices")

    eps = float(np.dot(dx, dy) / sxx)
    a = y_mean - eps * x_mean
    residuals = y - (a + eps * x)
    sse = float(np.dot(residuals, residuals))
    sst = float(np.dot(dy, dy))
    r2 = 1.0 - (sse / sst) if sst > 1e-15 else (1.0 if sse <= 1e-15 else 0.0)

    s2 = sse / (n - 2)
    se_eps = math.sqrt(max(s2, 0.0) / sxx)
    t_crit = _t_critical_95(n - 2)

    return ConstantElasticityResult(
        n_obs=n,
        intercept_a=a,
        elasticity=eps,
        standard_error=se_eps,
        ci_95_low=eps - t_crit * se_eps,
        ci_95_high=eps + t_crit * se_eps,
        r_squared=r2,
    )


def fit_linear_demand(
    observations: Sequence[tuple[float, float]],
    *,
    model_price: float,
    eval_price: float | None = None,
    no_arb_band_pct: float = 0.05,
    band_bounds: tuple[float, float] | None = None,
) -> LinearDemandResult:
    """Fit Q = a - b * P via OLS, compute point elasticity and clipped revenue-maximising P*."""
    if not math.isfinite(model_price) or model_price <= 0.0:
        raise DegenerateDemandError(f"model_price must be positive and finite, got {model_price}")
    if no_arb_band_pct < 0.0:
        raise DegenerateDemandError("no_arb_band_pct must be non-negative")

    prices, quantities = _validate_pq_observations(observations)
    n = len(prices)
    p_mean = float(np.mean(prices))
    q_mean = float(np.mean(quantities))
    dp = prices - p_mean
    dq = quantities - q_mean
    sxx = float(np.dot(dp, dp))
    if sxx <= 1e-15:
        raise DegenerateDemandError("Zero variance in observed prices")

    slope = float(np.dot(dp, dq) / sxx)
    b = -slope
    a = q_mean - slope * p_mean

    if b <= 1e-15:
        raise DegenerateDemandError(
            f"Estimated demand slope b={b:.6g} <= 0 (demand is not downward-sloping)"
        )
    if a <= 0.0:
        raise DegenerateDemandError(
            f"Estimated demand intercept a={a:.6g} <= 0; revenue-maximising price is non-positive"
        )

    p_eval = float(eval_price if eval_price is not None else model_price)
    q_hat_eval = a - b * p_eval
    if q_hat_eval <= 0.0:
        raise DegenerateDemandError(
            f"Predicted quantity at eval_price {p_eval} is non-positive ({q_hat_eval})"
        )
    pt_elast = -b * p_eval / q_hat_eval

    p_star = a / (2.0 * b)
    if band_bounds is not None:
        b_low, b_high = float(band_bounds[0]), float(band_bounds[1])
    else:
        b_low = model_price * (1.0 - no_arb_band_pct)
        b_high = model_price * (1.0 + no_arb_band_pct)
    if b_low > b_high or b_low <= 0.0:
        raise DegenerateDemandError(f"Invalid no-arbitrage band ({b_low}, {b_high})")

    clipped_p = min(max(p_star, b_low), b_high)
    was_clipped = clipped_p != p_star

    residuals = quantities - (a - b * prices)
    sse = float(np.dot(residuals, residuals))
    sst = float(np.dot(dq, dq))
    r2 = 1.0 - (sse / sst) if sst > 1e-15 else (1.0 if sse <= 1e-15 else 0.0)

    return LinearDemandResult(
        n_obs=n,
        intercept_a=a,
        slope_b=b,
        eval_price=p_eval,
        point_elasticity=pt_elast,
        unconstrained_p_star=p_star,
        clipped_p_star=clipped_p,
        band_low=b_low,
        band_high=b_high,
        was_clipped=was_clipped,
        r_squared=r2,
    )


def arc_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Compute midpoint arc elasticity between `(p1, q1)` and `(p2, q2)`."""
    if not (math.isfinite(p1) and math.isfinite(q1) and math.isfinite(p2) and math.isfinite(q2)):
        raise DegenerateDemandError("Arc elasticity inputs must be finite")
    if p1 <= 0.0 or p2 <= 0.0 or q1 <= 0.0 or q2 <= 0.0:
        raise DegenerateDemandError("Prices and quantities for arc elasticity must be > 0")
    if abs(p2 - p1) <= 1e-15:
        raise DegenerateDemandError("Prices p1 and p2 cannot be equal (zero price change)")
    return ((q2 - q1) / (p2 - p1)) * ((p1 + p2) / (q1 + q2))
