"""Pluggable holiday calendars and ISDA business-day adjustments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum

from yubi_bonds.errors import CalendarError


class BusinessDayConvention(str, Enum):
    """ISDA business-day adjustment conventions."""

    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"
    UNADJUSTED = "Unadjusted"


DEFAULT_WEEKEND_DAYS: frozenset[int] = frozenset({5, 6})  # Saturday=5, Sunday=6


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Immutable holiday calendar with deterministic weekend and holiday checks."""

    name: str
    holidays: frozenset[date] = frozenset()
    weekend_days: frozenset[int] = DEFAULT_WEEKEND_DAYS

    def is_business_day(self, d: date) -> bool:
        """Return True iff `d` is neither a weekend nor a registered holiday."""
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust `d` according to the given ISDA business-day convention."""
        if convention == BusinessDayConvention.UNADJUSTED:
            return d
        if self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d + timedelta(days=1)
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d - timedelta(days=1)
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            # Following unless it crosses into a new calendar month, then Preceding.
            cur = d + timedelta(days=1)
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d - timedelta(days=1)
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise CalendarError(f"Unsupported business day convention: {convention}")

    def add_business_days(self, d: date, n: int) -> date:
        """Move `n` business days forward (n > 0) or backward (n < 0) from `d`."""
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur


WEEKENDS_ONLY_CALENDAR = HolidayCalendar(name="WEEKENDS_ONLY")


@dataclass(frozen=True, slots=True)
class CalendarRegistry:
    """Immutable registry of named holiday calendars (no global mutable state)."""

    calendars: dict[str, HolidayCalendar]

    @classmethod
    def default(cls) -> CalendarRegistry:
        """Return a registry containing only the weekends-only default calendar."""
        return cls(
            calendars={
                "WEEKENDS_ONLY": WEEKENDS_ONLY_CALENDAR,
                "WEEKEND": WEEKENDS_ONLY_CALENDAR,
            }
        )

    @classmethod
    def from_dict(cls, raw_calendars: dict[str, list[str | date]] | None) -> CalendarRegistry:
        """Build an immutable CalendarRegistry from JSON-style `{name: [YYYY-MM-DD, ...]}`."""
        mapping: dict[str, HolidayCalendar] = {
            "WEEKENDS_ONLY": WEEKENDS_ONLY_CALENDAR,
            "WEEKEND": WEEKENDS_ONLY_CALENDAR,
        }
        if not raw_calendars:
            return cls(calendars=mapping)

        for name, dates_list in sorted(raw_calendars.items()):
            parsed: set[date] = set()
            for item in dates_list:
                if isinstance(item, date):
                    parsed.add(item)
                elif isinstance(item, str):
                    try:
                        parsed.add(date.fromisoformat(item))
                    except ValueError as exc:
                        raise CalendarError(
                            f"Invalid holiday date '{item}' in calendar '{name}'"
                        ) from exc
                else:
                    raise CalendarError(
                        f"Invalid holiday entry {item!r} in calendar '{name}'"
                    )
            mapping[name] = HolidayCalendar(name=name, holidays=frozenset(parsed))
        return cls(calendars=mapping)

    def get(self, name: str) -> HolidayCalendar:
        """Retrieve a calendar by name or raise CalendarError."""
        cal = self.calendars.get(name)
        if cal is None:
            raise CalendarError(
                f"Unknown calendar '{name}'",
                details={"calendar_name": name, "available": sorted(self.calendars.keys())},
            )
        return cal
