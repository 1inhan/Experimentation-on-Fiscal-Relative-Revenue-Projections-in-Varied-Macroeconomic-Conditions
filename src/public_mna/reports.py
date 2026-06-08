from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Any


def company_profile(conn: sqlite3.Connection, query: str) -> dict[str, Any]:
    company = find_company(conn, query)
    if not company:
        raise LookupError(f"No company found for {query!r}")
    company_id = company["company_id"]
    filings = conn.execute(
        """
        SELECT form, filing_date, report_date, accession_number, primary_document_url
        FROM filings
        WHERE company_id = ?
        ORDER BY filing_date DESC
        LIMIT 20
        """,
        (company_id,),
    ).fetchall()
    metrics = conn.execute(
        """
        SELECT metric_name, value, unit, period_end, period_type, calculation_status,
               calculation_warning, formula
        FROM calculated_metrics
        WHERE company_id = ?
        ORDER BY period_end DESC, metric_name
        LIMIT 40
        """,
        (company_id,),
    ).fetchall()
    return {
        "company": dict(company),
        "recent_filings": [dict(row) for row in filings],
        "metrics": [dict(row) for row in metrics],
    }


def find_company(conn: sqlite3.Connection, query: str):
    cleaned = query.strip()
    if cleaned.isdigit():
        return conn.execute("SELECT * FROM companies WHERE cik = ? OR cik = ?", (cleaned, cleaned.zfill(10))).fetchone()
    return conn.execute(
        """
        SELECT c.*
        FROM companies c
        LEFT JOIN securities s ON s.company_id = c.company_id
        WHERE upper(c.ticker) = upper(?) OR upper(s.ticker) = upper(?) OR upper(c.legal_name) LIKE upper(?)
        LIMIT 1
        """,
        (cleaned, cleaned, f"%{cleaned}%"),
    ).fetchone()


def export_table(conn: sqlite3.Connection, query: str, table: str, out: Path) -> Path:
    company = find_company(conn, query)
    if not company:
        raise LookupError(f"No company found for {query!r}")
    if table == "financials":
        rows = conn.execute(
            """
            SELECT canonical_metric, value, currency, period_start, period_end, period_type,
                   fiscal_year, fiscal_period, normalization_method, confidence,
                   raw_fact_id, is_selected, selection_reason
            FROM canonical_financial_facts
            WHERE company_id = ?
            ORDER BY canonical_metric, period_end
            """,
            (company["company_id"],),
        ).fetchall()
    elif table == "metrics":
        rows = conn.execute(
            """
            SELECT metric_result_id, metric_name, value, unit, as_of_date, period_start,
                   period_end, period_type, calculation_status, calculation_warning,
                   formula, explanation
            FROM calculated_metrics
            WHERE company_id = ?
            ORDER BY metric_name, period_end
            """,
            (company["company_id"],),
        ).fetchall()
    else:
        raise ValueError(f"Unsupported export table: {table}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        if not rows:
            return out
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(dict(row) for row in rows)
    return out
