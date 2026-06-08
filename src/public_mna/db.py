from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


PARSER_VERSION = "sec-mvp-0.1"


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS companies (
  company_id INTEGER PRIMARY KEY,
  cik TEXT NOT NULL UNIQUE,
  legal_name TEXT NOT NULL,
  display_name TEXT,
  ticker TEXT,
  exchange TEXT,
  sic_code TEXT,
  sic_description TEXT,
  fiscal_year_end TEXT,
  entity_type TEXT,
  state_of_incorporation TEXT,
  business_address TEXT,
  mailing_address TEXT,
  former_names TEXT,
  source_url TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS securities (
  security_id INTEGER PRIMARY KEY,
  company_id INTEGER NOT NULL REFERENCES companies(company_id),
  ticker TEXT NOT NULL,
  exchange TEXT,
  security_type TEXT,
  share_class TEXT,
  currency TEXT,
  is_primary INTEGER NOT NULL DEFAULT 0,
  effective_from TEXT,
  effective_to TEXT,
  UNIQUE(company_id, ticker, exchange)
);

CREATE TABLE IF NOT EXISTS filings (
  filing_id INTEGER PRIMARY KEY,
  company_id INTEGER NOT NULL REFERENCES companies(company_id),
  accession_number TEXT NOT NULL,
  form TEXT,
  filing_date TEXT,
  report_date TEXT,
  acceptance_datetime TEXT,
  primary_document TEXT,
  filing_index_url TEXT,
  primary_document_url TEXT,
  plain_text_url TEXT,
  is_amendment INTEGER NOT NULL DEFAULT 0,
  amends_filing_id INTEGER REFERENCES filings(filing_id),
  retrieval_status TEXT,
  content_hash TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(company_id, accession_number)
);

CREATE TABLE IF NOT EXISTS filing_documents (
  document_id INTEGER PRIMARY KEY,
  filing_id INTEGER NOT NULL REFERENCES filings(filing_id),
  sequence_number INTEGER,
  document_name TEXT,
  document_type TEXT,
  description TEXT,
  source_url TEXT,
  local_storage_path TEXT,
  mime_type TEXT,
  content_hash TEXT,
  is_primary_document INTEGER NOT NULL DEFAULT 0,
  is_exhibit INTEGER NOT NULL DEFAULT 0,
  exhibit_type TEXT,
  parsed_text_status TEXT
);

CREATE TABLE IF NOT EXISTS raw_financial_facts (
  raw_fact_id INTEGER PRIMARY KEY,
  company_id INTEGER NOT NULL REFERENCES companies(company_id),
  taxonomy TEXT NOT NULL,
  concept TEXT NOT NULL,
  label TEXT,
  description TEXT,
  unit TEXT NOT NULL,
  value REAL NOT NULL,
  period_start TEXT,
  period_end TEXT,
  instant_date TEXT,
  fiscal_year INTEGER,
  fiscal_period TEXT,
  form TEXT,
  filing_date TEXT,
  accession_number TEXT,
  frame TEXT,
  raw_json TEXT NOT NULL,
  retrieved_at TEXT NOT NULL,
  UNIQUE(company_id, taxonomy, concept, unit, period_start, period_end, instant_date, fiscal_year, fiscal_period, form, filing_date, accession_number, value)
);

CREATE TABLE IF NOT EXISTS canonical_financial_facts (
  canonical_fact_id INTEGER PRIMARY KEY,
  company_id INTEGER NOT NULL REFERENCES companies(company_id),
  canonical_metric TEXT NOT NULL,
  raw_fact_id INTEGER NOT NULL REFERENCES raw_financial_facts(raw_fact_id),
  value REAL NOT NULL,
  currency TEXT,
  scale INTEGER NOT NULL DEFAULT 1,
  period_start TEXT,
  period_end TEXT,
  period_type TEXT NOT NULL,
  fiscal_year INTEGER,
  fiscal_period TEXT,
  statement_type TEXT NOT NULL,
  source_type TEXT NOT NULL,
  normalization_method TEXT NOT NULL,
  normalization_version TEXT NOT NULL,
  confidence REAL NOT NULL,
  is_restated INTEGER NOT NULL DEFAULT 0,
  is_selected INTEGER NOT NULL DEFAULT 0,
  selection_reason TEXT,
  UNIQUE(company_id, canonical_metric, raw_fact_id, normalization_version)
);

CREATE TABLE IF NOT EXISTS calculated_metrics (
  metric_result_id INTEGER PRIMARY KEY,
  company_id INTEGER NOT NULL REFERENCES companies(company_id),
  metric_name TEXT NOT NULL,
  metric_version TEXT NOT NULL,
  value REAL,
  unit TEXT,
  as_of_date TEXT,
  period_start TEXT,
  period_end TEXT,
  period_type TEXT,
  calculation_status TEXT NOT NULL,
  calculation_warning TEXT,
  data_confidence REAL,
  definition_confidence REAL,
  temporal_confidence REAL,
  formula TEXT,
  explanation TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metric_lineage (
  metric_result_id INTEGER NOT NULL REFERENCES calculated_metrics(metric_result_id),
  input_type TEXT NOT NULL,
  input_id INTEGER,
  input_metric TEXT,
  input_value REAL,
  operation TEXT,
  source_accession_number TEXT,
  source_url TEXT
);

CREATE TABLE IF NOT EXISTS extracted_claims (
  claim_id INTEGER PRIMARY KEY,
  company_id INTEGER REFERENCES companies(company_id),
  filing_id INTEGER REFERENCES filings(filing_id),
  document_id INTEGER REFERENCES filing_documents(document_id),
  claim_type TEXT,
  claim_text TEXT,
  structured_value TEXT,
  unit TEXT,
  effective_date TEXT,
  source_section TEXT,
  source_excerpt TEXT,
  source_start_offset INTEGER,
  source_end_offset INTEGER,
  extraction_method TEXT,
  model_version TEXT,
  confidence REAL,
  review_status TEXT
);

CREATE TABLE IF NOT EXISTS events (
  event_id INTEGER PRIMARY KEY,
  company_id INTEGER REFERENCES companies(company_id),
  event_type TEXT,
  event_date TEXT,
  announcement_date TEXT,
  summary TEXT,
  materiality TEXT,
  filing_id INTEGER REFERENCES filings(filing_id),
  claim_id INTEGER REFERENCES extracted_claims(claim_id),
  source_url TEXT,
  confidence REAL
);

CREATE TABLE IF NOT EXISTS transactions (
  transaction_id INTEGER PRIMARY KEY,
  buyer_company_id INTEGER REFERENCES companies(company_id),
  target_company_id INTEGER REFERENCES companies(company_id),
  buyer_name_raw TEXT,
  target_name_raw TEXT,
  announcement_date TEXT,
  agreement_date TEXT,
  expected_close_date TEXT,
  actual_close_date TEXT,
  transaction_status TEXT,
  transaction_structure TEXT,
  consideration_type TEXT,
  offer_price_per_share REAL,
  exchange_ratio REAL,
  stated_equity_value REAL,
  stated_enterprise_value REAL,
  currency TEXT,
  source_filing_id INTEGER REFERENCES filings(filing_id),
  confidence REAL
);

CREATE TABLE IF NOT EXISTS ingestion_manifest (
  manifest_id INTEGER PRIMARY KEY,
  source_url TEXT NOT NULL,
  retrieval_timestamp TEXT NOT NULL,
  http_status INTEGER,
  content_type TEXT,
  content_length INTEGER,
  etag TEXT,
  last_modified TEXT,
  sha256 TEXT,
  parser_version TEXT NOT NULL,
  processing_status TEXT NOT NULL,
  failure_message TEXT,
  UNIQUE(source_url, sha256, parser_version)
);
"""


class Database:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def insert_manifest(
    conn: sqlite3.Connection,
    *,
    source_url: str,
    http_status: int | None,
    content_type: str | None,
    content_length: int | None,
    etag: str | None,
    last_modified: str | None,
    sha256: str | None,
    processing_status: str,
    failure_message: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO ingestion_manifest (
          source_url, retrieval_timestamp, http_status, content_type, content_length,
          etag, last_modified, sha256, parser_version, processing_status, failure_message
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_url,
            now_iso(),
            http_status,
            content_type,
            content_length,
            etag,
            last_modified,
            sha256,
            PARSER_VERSION,
            processing_status,
            failure_message,
        ),
    )
