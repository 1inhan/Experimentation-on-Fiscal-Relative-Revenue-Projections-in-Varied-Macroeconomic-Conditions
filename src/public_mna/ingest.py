from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .db import Database, insert_manifest, json_dumps, now_iso
from .metrics import calculate_company_metrics, calculate_revenue_growth
from .normalization import map_fact
from .periods import parse_date
from .sec_client import SEC_TICKERS_URL, SecClient, format_cik


def resolve_cik(client: SecClient, query: str) -> tuple[str, dict[str, Any] | None]:
    cleaned = query.strip()
    if cleaned.isdigit():
        return format_cik(cleaned), None
    tickers, response = client.get_json(SEC_TICKERS_URL)
    rows = tickers.get("data", [])
    fields = tickers.get("fields", [])
    for row in rows:
        item = dict(zip(fields, row, strict=False))
        if str(item.get("ticker", "")).upper() == cleaned.upper():
            return format_cik(item["cik"]), item
    raise LookupError(f"No SEC ticker match for {query!r}")


def ingest_company(db: Database, client: SecClient, query: str) -> int:
    cik, _ = resolve_cik(client, query)
    submissions_url = client.submissions_url(cik)
    facts_url = client.company_facts_url(cik)
    submissions, submissions_response = client.get_json(submissions_url)
    facts, facts_response = client.get_json(facts_url)

    with db.connect() as conn:
        insert_manifest_from_response(conn, submissions_response, "success")
        insert_manifest_from_response(conn, facts_response, "success")
        company_id = upsert_company(conn, submissions, submissions_url)
        upsert_filings(conn, company_id, cik, submissions)
        ingest_raw_facts(conn, company_id, facts)
        normalize_company_facts(conn, company_id)
        calculate_company_metrics(conn, company_id)
        calculate_revenue_growth(conn, company_id)
        return company_id


def import_company_from_files(db: Database, submissions_path: Path, company_facts_path: Path) -> int:
    """Import SEC JSON files from disk without making any network requests."""
    submissions = json.loads(submissions_path.read_text())
    facts = json.loads(company_facts_path.read_text())
    cik = format_cik(submissions["cik"])

    with db.connect() as conn:
        insert_manifest_from_file(conn, submissions_path, "application/json", "success")
        insert_manifest_from_file(conn, company_facts_path, "application/json", "success")
        company_id = upsert_company(conn, submissions, submissions_path.resolve().as_uri())
        upsert_filings(conn, company_id, cik, submissions)
        ingest_raw_facts(conn, company_id, facts)
        normalize_company_facts(conn, company_id)
        calculate_company_metrics(conn, company_id)
        calculate_revenue_growth(conn, company_id)
        return company_id


def insert_manifest_from_response(conn: sqlite3.Connection, response, status: str) -> None:
    insert_manifest(
        conn,
        source_url=response.url,
        http_status=response.status_code,
        content_type=response.content_type,
        content_length=response.content_length,
        etag=response.etag,
        last_modified=response.last_modified,
        sha256=response.sha256,
        processing_status=status,
    )


def insert_manifest_from_file(conn: sqlite3.Connection, path: Path, content_type: str, status: str) -> None:
    body = path.read_bytes()
    stat = path.stat()
    insert_manifest(
        conn,
        source_url=path.resolve().as_uri(),
        http_status=None,
        content_type=content_type,
        content_length=len(body),
        etag=None,
        last_modified=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
        sha256=hashlib.sha256(body).hexdigest(),
        processing_status=status,
    )


def upsert_company(conn: sqlite3.Connection, submissions: dict[str, Any], source_url: str) -> int:
    now = now_iso()
    cik = format_cik(submissions["cik"])
    tickers = tuple(submissions.get("tickers") or ())
    exchanges = tuple(submissions.get("exchanges") or ())
    conn.execute(
        """
        INSERT INTO companies (
          cik, legal_name, display_name, ticker, exchange, sic_code, sic_description,
          fiscal_year_end, entity_type, state_of_incorporation, business_address,
          mailing_address, former_names, source_url, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(cik) DO UPDATE SET
          legal_name=excluded.legal_name,
          display_name=excluded.display_name,
          ticker=excluded.ticker,
          exchange=excluded.exchange,
          sic_code=excluded.sic_code,
          sic_description=excluded.sic_description,
          fiscal_year_end=excluded.fiscal_year_end,
          entity_type=excluded.entity_type,
          state_of_incorporation=excluded.state_of_incorporation,
          business_address=excluded.business_address,
          mailing_address=excluded.mailing_address,
          former_names=excluded.former_names,
          source_url=excluded.source_url,
          updated_at=excluded.updated_at
        """,
        (
            cik,
            submissions.get("name") or submissions.get("entityName") or "Unknown",
            submissions.get("name") or submissions.get("entityName"),
            tickers[0] if tickers else None,
            exchanges[0] if exchanges else None,
            str(submissions.get("sic")) if submissions.get("sic") else None,
            submissions.get("sicDescription"),
            submissions.get("fiscalYearEnd"),
            submissions.get("entityType"),
            submissions.get("stateOfIncorporation"),
            json_dumps(submissions.get("addresses", {}).get("business", {})),
            json_dumps(submissions.get("addresses", {}).get("mailing", {})),
            json_dumps(submissions.get("formerNames", [])),
            source_url,
            now,
            now,
        ),
    )
    company_id = conn.execute("SELECT company_id FROM companies WHERE cik = ?", (cik,)).fetchone()["company_id"]
    for index, ticker in enumerate(tickers):
        exchange = exchanges[index] if index < len(exchanges) else None
        conn.execute(
            """
            INSERT INTO securities (company_id, ticker, exchange, security_type, is_primary)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(company_id, ticker, exchange) DO UPDATE SET
              is_primary=excluded.is_primary
            """,
            (company_id, ticker, exchange, "common_stock", 1 if index == 0 else 0),
        )
    return company_id


def upsert_filings(conn: sqlite3.Connection, company_id: int, cik: str, submissions: dict[str, Any]) -> None:
    recent = submissions.get("filings", {}).get("recent", {})
    accession_numbers = recent.get("accessionNumber", [])
    forms = recent.get("form", [])
    filing_dates = recent.get("filingDate", [])
    report_dates = recent.get("reportDate", [])
    acceptance_datetimes = recent.get("acceptanceDateTime", [])
    primary_docs = recent.get("primaryDocument", [])
    now = now_iso()
    for i, accession in enumerate(accession_numbers):
        primary_doc = primary_docs[i] if i < len(primary_docs) else None
        form = forms[i] if i < len(forms) else None
        filing_index_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/"
        primary_url = filing_index_url + primary_doc if primary_doc else None
        plain_text_url = filing_index_url + f"{accession}.txt"
        conn.execute(
            """
            INSERT INTO filings (
              company_id, accession_number, form, filing_date, report_date, acceptance_datetime,
              primary_document, filing_index_url, primary_document_url, plain_text_url,
              is_amendment, retrieval_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(company_id, accession_number) DO UPDATE SET
              form=excluded.form,
              filing_date=excluded.filing_date,
              report_date=excluded.report_date,
              acceptance_datetime=excluded.acceptance_datetime,
              primary_document=excluded.primary_document,
              filing_index_url=excluded.filing_index_url,
              primary_document_url=excluded.primary_document_url,
              plain_text_url=excluded.plain_text_url,
              is_amendment=excluded.is_amendment,
              retrieval_status=excluded.retrieval_status,
              updated_at=excluded.updated_at
            """,
            (
                company_id,
                accession,
                form,
                filing_dates[i] if i < len(filing_dates) else None,
                report_dates[i] if i < len(report_dates) else None,
                acceptance_datetimes[i] if i < len(acceptance_datetimes) else None,
                primary_doc,
                filing_index_url,
                primary_url,
                plain_text_url,
                1 if form and form.endswith("/A") else 0,
                "listed",
                now,
                now,
            ),
        )


def ingest_raw_facts(conn: sqlite3.Connection, company_id: int, facts: dict[str, Any]) -> int:
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    inserted = 0
    for taxonomy, concepts in facts.get("facts", {}).items():
        for concept, metadata in concepts.items():
            label = metadata.get("label")
            description = metadata.get("description")
            for unit, rows in metadata.get("units", {}).items():
                for row in rows:
                    value = row.get("val")
                    if value is None:
                        continue
                    period_start = row.get("start")
                    period_end = row.get("end")
                    instant_date = row.get("end") if not row.get("start") else None
                    existing = conn.execute(
                        """
                        SELECT raw_fact_id
                        FROM raw_financial_facts
                        WHERE company_id = ?
                          AND taxonomy = ?
                          AND concept = ?
                          AND unit = ?
                          AND value = ?
                          AND COALESCE(period_start, '') = COALESCE(?, '')
                          AND COALESCE(period_end, '') = COALESCE(?, '')
                          AND COALESCE(instant_date, '') = COALESCE(?, '')
                          AND COALESCE(fiscal_year, -1) = COALESCE(?, -1)
                          AND COALESCE(fiscal_period, '') = COALESCE(?, '')
                          AND COALESCE(form, '') = COALESCE(?, '')
                          AND COALESCE(filing_date, '') = COALESCE(?, '')
                          AND COALESCE(accession_number, '') = COALESCE(?, '')
                        """,
                        (
                            company_id,
                            taxonomy,
                            concept,
                            unit,
                            float(value),
                            period_start,
                            period_end,
                            instant_date,
                            row.get("fy"),
                            row.get("fp"),
                            row.get("form"),
                            row.get("filed"),
                            row.get("accn"),
                        ),
                    ).fetchone()
                    if existing:
                        continue
                    cursor = conn.execute(
                        """
                        INSERT INTO raw_financial_facts (
                          company_id, taxonomy, concept, label, description, unit, value,
                          period_start, period_end, instant_date, fiscal_year, fiscal_period,
                          form, filing_date, accession_number, frame, raw_json, retrieved_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            company_id,
                            taxonomy,
                            concept,
                            label,
                            description,
                            unit,
                            float(value),
                            period_start,
                            period_end,
                            instant_date,
                            row.get("fy"),
                            row.get("fp"),
                            row.get("form"),
                            row.get("filed"),
                            row.get("accn"),
                            row.get("frame"),
                            json_dumps(row),
                            retrieved_at,
                        ),
                    )
                    inserted += cursor.rowcount
    return inserted


def normalize_company_facts(conn: sqlite3.Connection, company_id: int) -> int:
    conn.execute("DELETE FROM canonical_financial_facts WHERE company_id = ?", (company_id,))
    rows = conn.execute(
        """
        SELECT * FROM raw_financial_facts
        WHERE company_id = ?
        ORDER BY filing_date DESC, raw_fact_id DESC
        """,
        (company_id,),
    ).fetchall()
    inserted = 0
    selected_keys: set[tuple[str, str | None, str | None, str | None, int | None, str | None]] = set()
    for row in rows:
        mapped = map_fact(
            row["concept"],
            row["unit"],
            row["value"],
            parse_date(row["period_start"]),
            parse_date(row["period_end"]),
            parse_date(row["instant_date"]),
            row["fiscal_period"],
        )
        if not mapped:
            continue
        selection_key = (
            mapped["canonical_metric"],
            row["period_start"],
            row["period_end"],
            row["instant_date"],
            row["fiscal_year"],
            row["fiscal_period"],
        )
        is_selected = selection_key not in selected_keys
        selected_keys.add(selection_key)
        conn.execute(
            """
            INSERT INTO canonical_financial_facts (
              company_id, canonical_metric, raw_fact_id, value, currency, scale,
              period_start, period_end, period_type, fiscal_year, fiscal_period,
              statement_type, source_type, normalization_method, normalization_version,
              confidence, is_restated, is_selected, selection_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                company_id,
                mapped["canonical_metric"],
                row["raw_fact_id"],
                mapped["value"],
                mapped["currency"],
                mapped["scale"],
                row["period_start"],
                row["period_end"],
                mapped["period_type"],
                row["fiscal_year"],
                row["fiscal_period"],
                mapped["statement_type"],
                mapped["source_type"],
                mapped["normalization_method"],
                mapped["normalization_version"],
                mapped["confidence"],
                0 if is_selected else 1,
                1 if is_selected else 0,
                "latest filing for matching metric and period" if is_selected else "preserved conflicting or older candidate",
            ),
        )
        inserted += 1
    return inserted
