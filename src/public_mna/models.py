from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any


@dataclass(frozen=True)
class CompanyIdentity:
    cik: str
    legal_name: str
    display_name: str | None = None
    tickers: tuple[str, ...] = ()
    exchanges: tuple[str, ...] = ()
    sic_code: str | None = None
    sic_description: str | None = None
    fiscal_year_end: str | None = None
    entity_type: str | None = None
    state_of_incorporation: str | None = None
    business_address: dict[str, Any] | None = None
    mailing_address: dict[str, Any] | None = None
    former_names: tuple[dict[str, Any], ...] = ()
    source_url: str | None = None


@dataclass(frozen=True)
class RawFact:
    company_id: int
    taxonomy: str
    concept: str
    label: str | None
    description: str | None
    unit: str
    value: float
    period_start: date | None
    period_end: date | None
    instant_date: date | None
    fiscal_year: int | None
    fiscal_period: str | None
    form: str | None
    filing_date: date | None
    accession_number: str | None
    frame: str | None
    raw_json: dict[str, Any]
    retrieved_at: datetime


@dataclass(frozen=True)
class CanonicalFact:
    company_id: int
    canonical_metric: str
    raw_fact_id: int
    value: float
    currency: str | None
    scale: int
    period_start: date | None
    period_end: date | None
    period_type: str
    fiscal_year: int | None
    fiscal_period: str | None
    statement_type: str
    source_type: str
    normalization_method: str
    normalization_version: str
    confidence: float
    is_restated: bool
    is_selected: bool
    selection_reason: str
