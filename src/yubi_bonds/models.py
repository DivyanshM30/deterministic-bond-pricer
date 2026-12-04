"""Pydantic v2 term-sheet, market-data, and configuration models."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from yubi_bonds.calendars import BusinessDayConvention


class CouponFrequency(str, Enum):
    """Coupon payment frequency."""

    ANNUAL = "annual"
    SEMI_ANNUAL = "semi"
    QUARTERLY = "quarterly"
    MONTHLY = "monthly"
    ZERO = "zero"

    @property
    def periods_per_year(self) -> int:
        """Number of coupon periods per year (0 for zero-coupon)."""
        return {
            CouponFrequency.ANNUAL: 1,
            CouponFrequency.SEMI_ANNUAL: 2,
            CouponFrequency.QUARTERLY: 4,
            CouponFrequency.MONTHLY: 12,
            CouponFrequency.ZERO: 0,
        }[self]

    @property
    def months_per_period(self) -> int:
        """Number of calendar months per coupon period (0 for zero-coupon)."""
        return {
            CouponFrequency.ANNUAL: 12,
            CouponFrequency.SEMI_ANNUAL: 6,
            CouponFrequency.QUARTERLY: 3,
            CouponFrequency.MONTHLY: 1,
            CouponFrequency.ZERO: 0,
        }[self]


class DayCountConvention(str, Enum):
    """Supported ISDA / ICMA day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360 ISDA"
    ACT_360 = "Act/360"
    ACT_365F = "Act/365F"
    ACT_ACT_ISDA = "Act/Act ISDA"
    ACT_ACT_ICMA = "Act/Act ICMA"


class StubRule(str, Enum):
    """Coupon schedule stub placement and sizing rule."""

    SHORT_FIRST = "short_first"
    LONG_FIRST = "long_first"
    SHORT_LAST = "short_last"
    LONG_LAST = "long_last"
    NONE = "none"


class CompoundingConvention(str, Enum):
    """Yield compounding convention."""

    STREET = "street"
    ANNUAL = "annual"
    CONTINUOUS = "continuous"


class RoundingConfig(BaseModel):
    """Configurable output rounding for clean/dirty prices and accrued interest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    price_decimals: int = Field(default=6, ge=0, le=12)
    rounding_mode: Literal["ROUND_HALF_UP", "ROUND_HALF_EVEN"] = "ROUND_HALF_UP"


class AmortisationEntry(BaseModel):
    """Scheduled principal repayment prior to or at maturity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date: date
    amount: Decimal = Field(gt=Decimal("0"))


class OptionEntry(BaseModel):
    """Call or put exercise date and clean exercise price per 100 remaining face."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date: date
    price: Decimal = Field(gt=Decimal("0"))


class StepUpEntry(BaseModel):
    """Coupon rate step-up effective from `effective_date` onward."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_date: date
    coupon_rate: Decimal = Field(ge=Decimal("0"))


class BondTermSheet(BaseModel):
    """Validated, immutable fixed-income bond contractual term sheet."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    isin: str = Field(
        min_length=1,
        max_length=64,
        validation_alias=AliasChoices("isin", "id"),
    )
    currency: str = Field(default="USD", min_length=3, max_length=3)
    face_value: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    issue_date: date
    first_coupon_date: date | None = None
    last_coupon_date: date | None = None
    maturity_date: date
    coupon_rate: Decimal = Field(ge=Decimal("0"))
    coupon_frequency: CouponFrequency
    day_count: DayCountConvention
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_name: str = Field(default="WEEKENDS_ONLY", min_length=1)
    settlement_lag: int = Field(default=1, ge=0, le=30)
    redemption_price: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    stub_rule: StubRule = StubRule.SHORT_FIRST
    eom_rule: bool = True
    adjusted_accrual: bool = False
    amortisation_schedule: tuple[AmortisationEntry, ...] = ()
    call_schedule: tuple[OptionEntry, ...] = ()
    put_schedule: tuple[OptionEntry, ...] = ()
    step_up_schedule: tuple[StepUpEntry, ...] = ()

    @field_validator("currency")
    @classmethod
    def _upper_currency(cls, v: str) -> str:
        if not v.isalpha():
            raise ValueError("currency must be a 3-letter alphabetic ISO code")
        return v.upper()

    @model_validator(mode="after")
    def _validate_contract(self) -> BondTermSheet:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")

        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValueError(
                    "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date"
                )

        if self.last_coupon_date is not None:
            if not (self.issue_date < self.last_coupon_date < self.maturity_date):
                raise ValueError(
                    "last_coupon_date must satisfy issue_date < last_coupon_date < maturity_date"
                )
            if self.first_coupon_date is not None and self.first_coupon_date > self.last_coupon_date:
                raise ValueError("first_coupon_date cannot be after last_coupon_date")

        if self.coupon_frequency == CouponFrequency.ZERO:
            if self.coupon_rate != Decimal("0"):
                raise ValueError("zero-coupon bond must have coupon_rate == 0")
            if self.first_coupon_date is not None or self.last_coupon_date is not None:
                raise ValueError("zero-coupon bond cannot specify first_coupon_date or last_coupon_date")
            if self.step_up_schedule:
                raise ValueError("zero-coupon bond cannot specify step_up_schedule")

        # Validate amortisation schedule ordering and total principal
        if self.amortisation_schedule:
            prev_d: date | None = None
            total_amort = Decimal("0")
            has_maturity_entry = False
            for entry in self.amortisation_schedule:
                if not (self.issue_date < entry.date <= self.maturity_date):
                    raise ValueError(
                        f"amortisation date {entry.date} must satisfy issue_date < date <= maturity_date"
                    )
                if prev_d is not None and entry.date <= prev_d:
                    raise ValueError("amortisation_schedule dates must be strictly increasing")
                prev_d = entry.date
                total_amort += entry.amount
                if entry.date == self.maturity_date:
                    has_maturity_entry = True
            if total_amort > self.face_value + Decimal("1e-9"):
                raise ValueError(
                    f"amortisation total ({total_amort}) exceeds face_value ({self.face_value})"
                )
            if has_maturity_entry and abs(total_amort - self.face_value) > Decimal("1e-9"):
                raise ValueError(
                    "when amortisation_schedule includes maturity_date, total amortisation must equal face_value"
                )

        # Validate call & put schedules
        for label, sched in (("call_schedule", self.call_schedule), ("put_schedule", self.put_schedule)):
            prev_d = None
            for opt in sched:
                if not (self.issue_date < opt.date < self.maturity_date):
                    raise ValueError(
                        f"{label} date {opt.date} must satisfy issue_date < date < maturity_date"
                    )
                if prev_d is not None and opt.date <= prev_d:
                    raise ValueError(f"{label} dates must be strictly increasing")
                prev_d = opt.date

        # Validate step-up schedule
        if self.step_up_schedule:
            prev_d = None
            for su in self.step_up_schedule:
                if not (self.issue_date <= su.effective_date < self.maturity_date):
                    raise ValueError(
                        f"step_up effective_date {su.effective_date} must satisfy issue_date <= date < maturity_date"
                    )
                if prev_d is not None and su.effective_date <= prev_d:
                    raise ValueError("step_up_schedule dates must be strictly increasing")
                prev_d = su.effective_date

        return self


class CurvePointInput(BaseModel):
    """Single tenor/rate quote for a yield curve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenor_years: Decimal = Field(gt=Decimal("0"))
    rate: Decimal


class YieldCurveInput(BaseModel):
    """Input specification for a zero-rate or par-yield curve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    quote_type: Literal["zero", "par"] = "zero"
    compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS
    par_frequency: CouponFrequency = CouponFrequency.SEMI_ANNUAL
    points: Annotated[tuple[CurvePointInput, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _validate_tenors(self) -> YieldCurveInput:
        prev_t: Decimal | None = None
        for pt in self.points:
            if prev_t is not None and pt.tenor_years <= prev_t:
                raise ValueError("curve points must have strictly increasing tenor_years")
            prev_t = pt.tenor_years
        if self.quote_type == "par" and self.par_frequency == CouponFrequency.ZERO:
            raise ValueError("par curve cannot use zero coupon frequency")
        return self


class PortfolioBondItem(BaseModel):
    """A single bond pricing task within a portfolio request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    term_sheet: BondTermSheet
    yield_rate: Decimal | None = None
    market_price: Decimal | None = None
    price_type: Literal["clean", "dirty"] = "clean"
    curve_name: str | None = None
    compounding: CompoundingConvention = CompoundingConvention.STREET


class PortfolioRequest(BaseModel):
    """Top-level portfolio JSON input schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valuation_date: date
    calendars: dict[str, list[date]] = Field(default_factory=dict)
    curves: list[YieldCurveInput] = Field(default_factory=list)
    rounding: RoundingConfig = Field(default_factory=RoundingConfig)
    bonds: list[dict]
