"""Seeded, fully deterministic synthetic bond portfolio and market data generator."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from yubi_bonds.calendars import BusinessDayConvention, CalendarRegistry, HolidayCalendar
from yubi_bonds.models import (
    AmortisationEntry,
    BondTermSheet,
    CouponFrequency,
    CurvePointInput,
    DayCountConvention,
    OptionEntry,
    StepUpEntry,
    StubRule,
    YieldCurveInput,
)
from yubi_bonds.pricing_ref import ValuationContext, build_valuation_context

DEFAULT_VALUATION_DATE = date(2025, 6, 15)


def default_sample_curves() -> list[YieldCurveInput]:
    """Return deterministic sample zero and par curves."""
    return [
        YieldCurveInput(
            name="USD_TREASURY_PAR",
            quote_type="par",
            par_frequency=CouponFrequency.SEMI_ANNUAL,
            points=(
                CurvePointInput(tenor_years=Decimal("0.5"), rate=Decimal("0.0410")),
                CurvePointInput(tenor_years=Decimal("1.0"), rate=Decimal("0.0425")),
                CurvePointInput(tenor_years=Decimal("2.0"), rate=Decimal("0.0440")),
                CurvePointInput(tenor_years=Decimal("5.0"), rate=Decimal("0.0465")),
                CurvePointInput(tenor_years=Decimal("10.0"), rate=Decimal("0.0490")),
                CurvePointInput(tenor_years=Decimal("30.0"), rate=Decimal("0.0515")),
            ),
        ),
        YieldCurveInput(
            name="USD_OIS_ZERO",
            quote_type="zero",
            points=(
                CurvePointInput(tenor_years=Decimal("0.5"), rate=Decimal("0.0395")),
                CurvePointInput(tenor_years=Decimal("1.0"), rate=Decimal("0.0410")),
                CurvePointInput(tenor_years=Decimal("2.0"), rate=Decimal("0.0428")),
                CurvePointInput(tenor_years=Decimal("5.0"), rate=Decimal("0.0452")),
                CurvePointInput(tenor_years=Decimal("10.0"), rate=Decimal("0.0478")),
                CurvePointInput(tenor_years=Decimal("30.0"), rate=Decimal("0.0502")),
            ),
        ),
    ]


def generate_random_bonds(
    n_bonds: int,
    *,
    seed: int = 42,
    valuation_date: date = DEFAULT_VALUATION_DATE,
    include_exotics: bool = True,
) -> tuple[list[BondTermSheet], list[Decimal]]:
    """Generate `n_bonds` deterministic, diverse term sheets and market yields."""
    rng = random.Random(seed)
    freqs = [
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMI_ANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
        CouponFrequency.ZERO,
    ]
    freq_weights = [0.25, 0.35, 0.20, 0.10, 0.10]
    day_counts = list(DayCountConvention)
    bdcs = list(BusinessDayConvention)
    stubs = [
        StubRule.SHORT_FIRST,
        StubRule.LONG_FIRST,
        StubRule.SHORT_LAST,
        StubRule.LONG_LAST,
    ]
    currencies = ("USD", "EUR", "GBP", "INR")

    bonds: list[BondTermSheet] = []
    yields: list[Decimal] = []

    for i in range(n_bonds):
        freq = rng.choices(freqs, weights=freq_weights, k=1)[0]
        dc = rng.choice(day_counts)
        bdc = rng.choice(bdcs)
        stub = rng.choice(stubs)
        ccy = rng.choice(currencies)
        eom = rng.choice((True, False))

        # Issue between 2015 and 2025-05-01; maturity strictly after valuation_date + 60d
        issue_offset = rng.randint(0, 365 * 9)
        issue_d = date(2015, 1, 1) + timedelta(days=issue_offset)
        if issue_d >= valuation_date - timedelta(days=10):
            issue_d = valuation_date - timedelta(days=rng.randint(30, 730))
        min_mat = max(valuation_date + timedelta(days=60), issue_d + timedelta(days=180))
        extra_days = rng.randint(0, 365 * 20)
        mat_d = min_mat + timedelta(days=extra_days)

        if freq == CouponFrequency.ZERO:
            cpn = Decimal("0")
        else:
            cpn = Decimal(rng.randint(50, 950)) / Decimal("10000")  # 0.50% - 9.50%

        redemption = Decimal("100")
        if include_exotics and i % 25 == 0:
            redemption = Decimal(rng.choice(("100", "101", "102.5", "99.5")))

        amort_sched: tuple[AmortisationEntry, ...] = ()
        step_sched: tuple[StepUpEntry, ...] = ()
        call_sched: tuple[OptionEntry, ...] = ()

        if include_exotics and freq != CouponFrequency.ZERO and (mat_d - issue_d).days > 1100:
            if i % 30 == 1:
                mid_d = issue_d + timedelta(days=(mat_d - issue_d).days // 2)
                amort_sched = (AmortisationEntry(date=mid_d, amount=Decimal("25")),)
            if i % 40 == 2:
                step_d = issue_d + timedelta(days=(mat_d - issue_d).days // 2)
                step_sched = (StepUpEntry(effective_date=step_d, coupon_rate=cpn + Decimal("0.015")),)
            if i % 50 == 3:
                call_d = valuation_date + timedelta(days=max(90, (mat_d - valuation_date).days // 2))
                if issue_d < call_d < mat_d:
                    call_sched = (OptionEntry(date=call_d, price=Decimal("101")),)

        bond = BondTermSheet(
            isin=f"YUBI{i:07d}",
            currency=ccy,
            face_value=Decimal("100"),
            issue_date=issue_d,
            maturity_date=mat_d,
            coupon_rate=cpn,
            coupon_frequency=freq,
            day_count=dc,
            business_day_convention=bdc,
            calendar_name="WEEKENDS_ONLY",
            settlement_lag=1,
            redemption_price=redemption,
            stub_rule=stub,
            eom_rule=eom,
            amortisation_schedule=amort_sched,
            call_schedule=call_sched,
            step_up_schedule=step_sched,
        )
        y_bps = rng.randint(-50, 1400)  # -0.50% to 14.00%
        bonds.append(bond)
        yields.append(Decimal(y_bps) / Decimal("10000"))

    return bonds, yields


def build_diverse_contexts(
    n_bonds: int,
    *,
    seed: int = 42,
    valuation_date: date = DEFAULT_VALUATION_DATE,
    unique_templates: int | None = None,
) -> tuple[list[ValuationContext], np.ndarray]:
    """Generate `n_bonds` diverse ValuationContexts + float64 yields.

    If `unique_templates` is set (e.g., 2000 for 100k benchmark), builds `unique_templates`
    distinct schedules/contexts and expands deterministically to `n_bonds` with distinct
    yields — modeling realistic portfolio cache reuse while preserving N diverse valuations.
    """
    cal: HolidayCalendar = CalendarRegistry.default().get("WEEKENDS_ONLY")
    if unique_templates is None or unique_templates >= n_bonds:
        bonds, yields = generate_random_bonds(int(n_bonds * 1.05) + 20, seed=seed, valuation_date=valuation_date)
        ctxs: list[ValuationContext] = []
        valid_y: list[float] = []
        for b, y in zip(bonds, yields):
            try:
                ctxs.append(build_valuation_context(b, cal, valuation_date))
                valid_y.append(float(y))
            except Exception:
                continue
            if len(ctxs) == n_bonds:
                break
        return ctxs, np.array(valid_y, dtype=np.float64)

    tmpl_bonds, _ = generate_random_bonds(
        int(unique_templates * 1.05) + 20, seed=seed, valuation_date=valuation_date
    )
    tmpl_ctxs: list[ValuationContext] = []
    for b in tmpl_bonds:
        try:
            tmpl_ctxs.append(build_valuation_context(b, cal, valuation_date))
        except Exception:
            continue
        if len(tmpl_ctxs) == unique_templates:
            break
    rng = np.random.default_rng(seed)
    idx = np.arange(n_bonds) % len(tmpl_ctxs)
    ctxs = [tmpl_ctxs[int(j)] for j in idx]
    yields = rng.uniform(-0.005, 0.14, size=n_bonds).astype(np.float64)
    return ctxs, yields


def generate_sample_portfolio_dict(n_bonds: int = 12, seed: int = 42) -> dict:
    """Create a rich JSON-serializable sample portfolio dict for CLI `--sample`."""
    bonds, yields = generate_random_bonds(n_bonds, seed=seed, include_exotics=True)
    curves = default_sample_curves()
    return {
        "valuation_date": DEFAULT_VALUATION_DATE.isoformat(),
        "calendars": {
            "US_NYSE": ["2025-01-01", "2025-06-19", "2025-07-04", "2025-12-25"],
        },
        "curves": [c.model_dump(mode="json") for c in curves],
        "rounding": {"price_decimals": 6, "rounding_mode": "ROUND_HALF_UP"},
        "bonds": [
            {
                "term_sheet": b.model_dump(mode="json"),
                "yield_rate": str(y),
                "curve_name": "USD_OIS_ZERO",
                "compounding": "street",
            }
            for b, y in zip(bonds, yields)
        ],
    }
