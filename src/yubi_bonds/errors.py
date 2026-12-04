"""Typed domain exceptions for the Yubi bond pricing engine."""

from __future__ import annotations


class YubiBondError(Exception):
    """Base exception for all bond pricing engine errors."""

    error_code: str = "YUBI_BOND_ERROR"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        """Return a structured, deterministic error payload."""
        return {
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details,
        }


class ValidationError(YubiBondError):
    """Raised when term sheet or portfolio input fails validation."""

    error_code = "VALIDATION_ERROR"


class CalendarError(YubiBondError):
    """Raised when a requested holiday calendar is missing or invalid."""

    error_code = "CALENDAR_ERROR"


class DayCountError(YubiBondError):
    """Raised on invalid day-count arguments or ordering."""

    error_code = "DAYCOUNT_ERROR"


class ScheduleError(YubiBondError):
    """Raised when a consistent cash-flow schedule cannot be constructed."""

    error_code = "SCHEDULE_ERROR"


class PricingError(YubiBondError):
    """Raised when pricing inputs are invalid (e.g., settlement after maturity)."""

    error_code = "PRICING_ERROR"


class SolverError(YubiBondError):
    """Raised when a numerical solver fails to bracket or converge."""

    error_code = "SOLVER_ERROR"


class CurveError(YubiBondError):
    """Raised when yield curve construction, bootstrapping, or lookup fails."""

    error_code = "CURVE_ERROR"


class DegenerateDemandError(YubiBondError):
    """Raised when demand elasticity inputs are degenerate or underdetermined."""

    error_code = "DEGENERATE_DEMAND_ERROR"
