"""Tests for Pydantic v2 term-sheet validation and error handling."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError as PydanticValidationError

from yubi_bonds.calendars import BusinessDayConvention
from yubi_bonds.models import (
    AmortisationEntry,
    BondTermSheet,
    CouponFrequency,
    DayCountConvention,
    OptionEntry,
    StepUpEntry,
    StubRule,
)


def _base_kwargs() -> dict:
    return {
        "isin": "US0000000001",
        "currency": "usd",
        "face_value": Decimal("1000"),
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "coupon_rate": Decimal("0.05"),
        "coupon_frequency": CouponFrequency.SEMI_ANNUAL,
        "day_count": DayCountConvention.THIRTY_360_US,
    }


def test_valid_term_sheet_and_id_alias() -> None:
    kw = _base_kwargs()
    del kw["isin"]
    kw["id"] = "BOND-42"
    bond = BondTermSheet(**kw)
    assert bond.isin == "BOND-42"
    assert bond.currency == "USD"
    assert bond.settlement_lag == 1
    assert bond.redemption_price == Decimal("100")
    assert bond.business_day_convention == BusinessDayConvention.MODIFIED_FOLLOWING
    assert bond.stub_rule == StubRule.SHORT_FIRST


@pytest.mark.parametrize(
    "override",
    [
        {"maturity_date": date(2024, 1, 15)},
        {"maturity_date": date(2023, 1, 15)},
        {"first_coupon_date": date(2024, 1, 15)},
        {"first_coupon_date": date(2030, 1, 15)},
        {"last_coupon_date": date(2029, 1, 15)},
        {"first_coupon_date": date(2026, 1, 15), "last_coupon_date": date(2025, 1, 15)},
        {"coupon_frequency": CouponFrequency.ZERO, "coupon_rate": Decimal("0.05")},
        {
            "coupon_frequency": CouponFrequency.ZERO,
            "coupon_rate": Decimal("0"),
            "first_coupon_date": date(2025, 1, 15),
        },
        {"currency": "US1"},
        {"face_value": Decimal("0")},
        {"redemption_price": Decimal("-10")},
        {
            "amortisation_schedule": (
                AmortisationEntry(date=date(2026, 1, 15), amount=Decimal("600")),
                AmortisationEntry(date=date(2027, 1, 15), amount=Decimal("500")),
            )
        },
        {
            "amortisation_schedule": (
                AmortisationEntry(date=date(2027, 1, 15), amount=Decimal("200")),
                AmortisationEntry(date=date(2026, 1, 15), amount=Decimal("200")),
            )
        },
        {
            "call_schedule": (
                OptionEntry(date=date(2026, 1, 15), price=Decimal("101")),
                OptionEntry(date=date(2026, 1, 15), price=Decimal("100")),
            )
        },
        {
            "step_up_schedule": (
                StepUpEntry(effective_date=date(2029, 1, 15), coupon_rate=Decimal("0.06")),
            )
        },
        {"unknown_field": 123},
    ],
)
def test_contradictory_or_malformed_term_sheets_fail(override: dict) -> None:
    kw = _base_kwargs()
    kw.update(override)
    with pytest.raises(PydanticValidationError):
        BondTermSheet(**kw)
