"""Deterministic, high-throughput fixed-income bond pricing engine."""

from yubi_bonds.calendars import BusinessDayConvention, CalendarRegistry, HolidayCalendar
from yubi_bonds.curve import DiscountCurve, compute_g_spread, price_from_curve, solve_z_spread
from yubi_bonds.daycount import day_count, year_fraction
from yubi_bonds.elasticity import (
    arc_elasticity,
    fit_constant_elasticity_demand,
    fit_linear_demand,
    price_yield_elasticity,
)
from yubi_bonds.io import canonical_sha256, price_portfolio, to_canonical_json, to_csv_string
from yubi_bonds.models import (
    AmortisationEntry,
    BondTermSheet,
    CompoundingConvention,
    CouponFrequency,
    CurvePointInput,
    DayCountConvention,
    OptionEntry,
    PortfolioBondItem,
    PortfolioRequest,
    RoundingConfig,
    StepUpEntry,
    StubRule,
    YieldCurveInput,
)
from yubi_bonds.pricing_fast import (
    PreparedBatch,
    price_batch_curve_fast,
    price_batch_fast,
    solve_yield_batch_fast,
)
from yubi_bonds.pricing_ref import build_valuation_context, price_from_yield_ref
from yubi_bonds.risk import compute_risk
from yubi_bonds.schedule import generate_schedule
from yubi_bonds.solvers import solve_call_put_worst, solve_yield_from_price

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AmortisationEntry",
    "BondTermSheet",
    "BusinessDayConvention",
    "CalendarRegistry",
    "CompoundingConvention",
    "CouponFrequency",
    "CurvePointInput",
    "DayCountConvention",
    "DiscountCurve",
    "HolidayCalendar",
    "OptionEntry",
    "PortfolioBondItem",
    "PortfolioRequest",
    "PreparedBatch",
    "RoundingConfig",
    "StepUpEntry",
    "StubRule",
    "YieldCurveInput",
    "arc_elasticity",
    "build_valuation_context",
    "canonical_sha256",
    "compute_g_spread",
    "compute_risk",
    "day_count",
    "fit_constant_elasticity_demand",
    "fit_linear_demand",
    "generate_schedule",
    "price_batch_curve_fast",
    "price_batch_fast",
    "price_from_curve",
    "price_from_yield_ref",
    "price_portfolio",
    "price_yield_elasticity",
    "solve_call_put_worst",
    "solve_yield_batch_fast",
    "solve_yield_from_price",
    "solve_z_spread",
    "to_canonical_json",
    "to_csv_string",
    "year_fraction",
]
