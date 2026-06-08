from __future__ import annotations

from datetime import date


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def classify_period(start: date | None, end: date | None, instant: date | None, fiscal_period: str | None) -> str:
    if instant and not start:
        return "instant"
    if not start or not end:
        return "unknown"
    days = (end - start).days + 1
    if fiscal_period == "FY" or 330 <= days <= 390:
        return "annual"
    if fiscal_period and fiscal_period.startswith("Q") and 70 <= days <= 110:
        return "quarterly"
    if fiscal_period and fiscal_period.startswith("Q") and days > 110:
        return "year_to_date"
    if 350 <= days <= 380:
        return "trailing_twelve_months"
    if days < 70 or days > 390:
        return "stub"
    return "unknown"
