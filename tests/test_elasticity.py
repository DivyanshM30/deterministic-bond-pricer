"""Tests for analytic price-yield elasticity and RFQ demand elasticity models (Invariant 13)."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from yubi_bonds.elasticity import (
    arc_elasticity,
    fit_constant_elasticity_demand,
    fit_linear_demand,
    price_yield_elasticity,
)
from yubi_bonds.errors import DegenerateDemandError


def test_price_yield_elasticity_analytic() -> None:
    eps = price_yield_elasticity(Decimal("4.5"), Decimal("0.06"))
    assert abs(eps - (-0.27)) < 1e-12


def test_invariant_13_constant_elasticity_recovers_known_epsilon() -> None:
    rng = np.random.default_rng(12345)
    true_eps = -2.4
    true_a = 15.0
    prices = np.linspace(95.0, 105.0, 40)
    noise = rng.normal(0.0, 0.015, size=len(prices))
    quantities = np.exp(true_a + true_eps * np.log(prices) + noise)
    obs = list(zip(prices.tolist(), quantities.tolist()))

    res = fit_constant_elasticity_demand(obs)
    assert res.n_obs == 40
    assert res.ci_95_low <= true_eps <= res.ci_95_high
    assert abs(res.elasticity - true_eps) < 0.05
    assert res.r_squared > 0.90
    assert res.standard_error > 0.0


def test_linear_demand_point_elasticity_and_clipped_p_star() -> None:
    # Q = 1000 - 8 * P -> P* unconstrained = 1000 / 16 = 62.5
    prices = [98.0, 99.0, 100.0, 101.0, 102.0]
    obs = [(p, 1000.0 - 8.0 * p) for p in prices]

    res = fit_linear_demand(obs, model_price=100.0, no_arb_band_pct=0.03)
    assert abs(res.intercept_a - 1000.0) < 1e-9
    assert abs(res.slope_b - 8.0) < 1e-9
    assert abs(res.unconstrained_p_star - 62.5) < 1e-9
    # Clipped to [97.0, 103.0]
    assert res.was_clipped is True
    assert abs(res.clipped_p_star - 97.0) < 1e-9
    # Point elasticity at P=100: -8 * 100 / 200 = -4.0
    assert abs(res.point_elasticity - (-4.0)) < 1e-9
    assert abs(res.r_squared - 1.0) < 1e-12


def test_arc_elasticity_exact() -> None:
    # P: 100 -> 102, Q: 200 -> 184 => (-16/2) * (202/384) = -8 * 0.5260416667 = -4.2083333333
    val = arc_elasticity(100.0, 200.0, 102.0, 184.0)
    assert abs(val - (-8.0 * 202.0 / 384.0)) < 1e-12


@pytest.mark.parametrize(
    "bad_obs",
    [
        [(100.0, 50.0), (101.0, 40.0)],                          # < 3 points
        [(100.0, 50.0), (100.0, 40.0), (100.0, 30.0)],           # zero price variance
        [(100.0, 50.0), (101.0, 0.0), (102.0, 30.0)],            # zero quantity
        [(100.0, 50.0), (101.0, -5.0), (102.0, 30.0)],           # negative quantity
        [(-100.0, 50.0), (101.0, 40.0), (102.0, 30.0)],          # negative price
    ],
)
def test_degenerate_demand_inputs_raise(bad_obs: list[tuple[float, float]]) -> None:
    with pytest.raises(DegenerateDemandError):
        fit_constant_elasticity_demand(bad_obs)
    with pytest.raises(DegenerateDemandError):
        fit_linear_demand(bad_obs, model_price=100.0)


def test_linear_demand_upward_sloping_raises() -> None:
    obs = [(99.0, 100.0), (100.0, 110.0), (101.0, 120.0)]
    with pytest.raises(DegenerateDemandError):
        fit_linear_demand(obs, model_price=100.0)
    with pytest.raises(DegenerateDemandError):
        arc_elasticity(100.0, 50.0, 100.0, 40.0)
