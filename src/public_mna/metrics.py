from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date
from typing import Callable

from .db import now_iso


METRIC_VERSION = "deterministic-metrics-0.1"


@dataclass(frozen=True)
class FactValue:
    canonical_fact_id: int
    metric: str
    value: float
    period_start: str | None
    period_end: str | None
    period_type: str
    fiscal_year: int | None
    fiscal_period: str | None
    accession_number: str | None
    source_url: str | None
    confidence: float


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    unit: str
    formula: str
    explanation: str
    compute: Callable[[dict[str, FactValue]], tuple[float | None, str | None]]
    required_inputs: tuple[str, ...]
    period_type: str


def divide(numerator: float, denominator: float, denominator_name: str) -> tuple[float | None, str | None]:
    if denominator == 0:
        return None, f"{denominator_name} is zero"
    return numerator / denominator, None


def positive_divide(numerator: float, denominator: float, denominator_name: str) -> tuple[float | None, str | None]:
    if denominator <= 0:
        return None, f"{denominator_name} is nonpositive"
    return numerator / denominator, None


METRICS: tuple[MetricDefinition, ...] = (
    MetricDefinition("gross_margin", "ratio", "Gross Profit / Revenue", "Gross profit divided by revenue.", lambda f: divide(f["gross_profit"].value, f["revenue"].value, "revenue"), ("gross_profit", "revenue"), "duration"),
    MetricDefinition("operating_margin", "ratio", "Operating Income / Revenue", "Operating income divided by revenue.", lambda f: divide(f["operating_income"].value, f["revenue"].value, "revenue"), ("operating_income", "revenue"), "duration"),
    MetricDefinition("net_margin", "ratio", "Net Income / Revenue", "Net income divided by revenue.", lambda f: divide(f["net_income"].value, f["revenue"].value, "revenue"), ("net_income", "revenue"), "duration"),
    MetricDefinition("free_cash_flow", "USD", "Operating Cash Flow - Capital Expenditures", "Operating cash flow less capital expenditures, with CapEx normalized as a positive outflow.", lambda f: (f["operating_cash_flow"].value - f["capital_expenditures"].value, None), ("operating_cash_flow", "capital_expenditures"), "duration"),
    MetricDefinition("free_cash_flow_margin", "ratio", "(Operating Cash Flow - Capital Expenditures) / Revenue", "Free cash flow divided by revenue.", lambda f: divide(f["operating_cash_flow"].value - f["capital_expenditures"].value, f["revenue"].value, "revenue"), ("operating_cash_flow", "capital_expenditures", "revenue"), "duration"),
    MetricDefinition("total_debt", "USD", "Short-Term Debt + Long-Term Debt", "Short-term debt plus long-term debt. Other liabilities are not treated as debt.", lambda f: (f["short_term_debt"].value + f["long_term_debt"].value, None), ("short_term_debt", "long_term_debt"), "instant"),
    MetricDefinition("net_debt", "USD", "Total Debt - Cash and Cash Equivalents", "Short-term plus long-term debt less cash and cash equivalents.", lambda f: (f["short_term_debt"].value + f["long_term_debt"].value - f["cash_and_cash_equivalents"].value, None), ("short_term_debt", "long_term_debt", "cash_and_cash_equivalents"), "instant"),
    MetricDefinition("current_ratio", "ratio", "Current Assets / Current Liabilities", "Current assets divided by current liabilities.", lambda f: divide(f["current_assets"].value, f["current_liabilities"].value, "current liabilities"), ("current_assets", "current_liabilities"), "instant"),
    MetricDefinition("debt_to_assets", "ratio", "Total Debt / Total Assets", "Short-term plus long-term debt divided by total assets.", lambda f: divide(f["short_term_debt"].value + f["long_term_debt"].value, f["total_assets"].value, "total assets"), ("short_term_debt", "long_term_debt", "total_assets"), "instant"),
    MetricDefinition("debt_to_equity", "ratio", "Total Debt / Stockholders' Equity", "Short-term plus long-term debt divided by stockholders' equity.", lambda f: positive_divide(f["short_term_debt"].value + f["long_term_debt"].value, f["stockholders_equity"].value, "stockholders' equity"), ("short_term_debt", "long_term_debt", "stockholders_equity"), "instant"),
    MetricDefinition("capex_intensity", "ratio", "Capital Expenditures / Revenue", "Capital expenditures as a percentage of revenue.", lambda f: divide(f["capital_expenditures"].value, f["revenue"].value, "revenue"), ("capital_expenditures", "revenue"), "duration"),
)


def calculate_company_metrics(conn: sqlite3.Connection, company_id: int) -> int:
    conn.execute("DELETE FROM metric_lineage WHERE metric_result_id IN (SELECT metric_result_id FROM calculated_metrics WHERE company_id = ?)", (company_id,))
    conn.execute("DELETE FROM calculated_metrics WHERE company_id = ?", (company_id,))
    facts = load_selected_facts(conn, company_id)
    inserted = 0
    for period_key, fact_map in facts.items():
        for definition in METRICS:
            if not period_matches(definition.period_type, fact_map):
                continue
            missing = [name for name in definition.required_inputs if name not in fact_map]
            if missing:
                insert_metric(conn, company_id, definition, period_key, None, "missing_input", f"Missing inputs: {', '.join(missing)}", fact_map)
                inserted += 1
                continue
            value, warning = definition.compute(fact_map)
            status = "warning" if warning else "success"
            if value is None:
                status = "not_meaningful"
            insert_metric(conn, company_id, definition, period_key, value, status, warning, fact_map)
            inserted += 1
    return inserted


def load_selected_facts(conn: sqlite3.Connection, company_id: int) -> dict[tuple[str | None, str | None, str], dict[str, FactValue]]:
    rows = conn.execute(
        """
        SELECT cf.*, rf.accession_number, f.primary_document_url
        FROM canonical_financial_facts cf
        JOIN raw_financial_facts rf ON rf.raw_fact_id = cf.raw_fact_id
        LEFT JOIN filings f ON f.company_id = cf.company_id AND f.accession_number = rf.accession_number
        WHERE cf.company_id = ? AND cf.is_selected = 1
        """,
        (company_id,),
    ).fetchall()
    grouped: dict[tuple[str | None, str | None, str], dict[str, FactValue]] = {}
    for row in rows:
        key = (row["period_start"], row["period_end"] or row["instant_date"], row["period_type"])
        grouped.setdefault(key, {})[row["canonical_metric"]] = FactValue(
            canonical_fact_id=row["canonical_fact_id"],
            metric=row["canonical_metric"],
            value=row["value"],
            period_start=row["period_start"],
            period_end=row["period_end"] or row["instant_date"],
            period_type=row["period_type"],
            fiscal_year=row["fiscal_year"],
            fiscal_period=row["fiscal_period"],
            accession_number=row["accession_number"],
            source_url=row["primary_document_url"],
            confidence=row["confidence"],
        )
    return grouped


def period_matches(expected: str, fact_map: dict[str, FactValue]) -> bool:
    sample = next(iter(fact_map.values()))
    if expected == "instant":
        return sample.period_type == "instant"
    return sample.period_type in {"annual", "quarterly", "year_to_date"}


def insert_metric(
    conn: sqlite3.Connection,
    company_id: int,
    definition: MetricDefinition,
    period_key: tuple[str | None, str | None, str],
    value: float | None,
    status: str,
    warning: str | None,
    fact_map: dict[str, FactValue],
) -> None:
    period_start, period_end, period_type = period_key
    confidence_values = [fact_map[name].confidence for name in definition.required_inputs if name in fact_map]
    data_confidence = min(confidence_values) if confidence_values else 0.0
    metric_id = conn.execute(
        """
        INSERT INTO calculated_metrics (
          company_id, metric_name, metric_version, value, unit, as_of_date,
          period_start, period_end, period_type, calculation_status,
          calculation_warning, data_confidence, definition_confidence,
          temporal_confidence, formula, explanation, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            company_id,
            definition.name,
            METRIC_VERSION,
            value,
            definition.unit,
            period_end,
            period_start,
            period_end,
            period_type,
            status,
            warning,
            data_confidence,
            0.99 if status == "success" else 0.75,
            0.99 if status == "success" else 0.7,
            definition.formula,
            definition.explanation,
            now_iso(),
        ),
    ).lastrowid
    for input_name in definition.required_inputs:
        fact = fact_map.get(input_name)
        conn.execute(
            """
            INSERT INTO metric_lineage (
              metric_result_id, input_type, input_id, input_metric, input_value,
              operation, source_accession_number, source_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metric_id,
                "canonical_financial_fact",
                fact.canonical_fact_id if fact else None,
                input_name,
                fact.value if fact else None,
                definition.formula,
                fact.accession_number if fact else None,
                fact.source_url if fact else None,
            ),
        )


def calculate_revenue_growth(conn: sqlite3.Connection, company_id: int) -> int:
    rows = conn.execute(
        """
        SELECT * FROM canonical_financial_facts
        WHERE company_id = ? AND canonical_metric = 'revenue' AND is_selected = 1
          AND period_type = 'annual'
        ORDER BY fiscal_year
        """,
        (company_id,),
    ).fetchall()
    inserted = 0
    previous = None
    for row in rows:
        if previous and previous["value"] != 0:
            value = row["value"] / previous["value"] - 1
            metric_id = conn.execute(
                """
                INSERT INTO calculated_metrics (
                  company_id, metric_name, metric_version, value, unit, as_of_date,
                  period_start, period_end, period_type, calculation_status,
                  data_confidence, definition_confidence, temporal_confidence,
                  formula, explanation, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    company_id,
                    "annual_revenue_growth",
                    METRIC_VERSION,
                    value,
                    "ratio",
                    row["period_end"],
                    row["period_start"],
                    row["period_end"],
                    row["period_type"],
                    "success",
                    min(row["confidence"], previous["confidence"]),
                    0.99,
                    0.99,
                    "(Current Revenue / Previous Comparable Revenue) - 1",
                    "Annual year-over-year revenue growth for comparable fiscal periods.",
                    now_iso(),
                ),
            ).lastrowid
            for source_row, input_name in ((row, "current_revenue"), (previous, "previous_revenue")):
                conn.execute(
                    """
                    INSERT INTO metric_lineage (
                      metric_result_id, input_type, input_id, input_metric, input_value, operation
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (metric_id, "canonical_financial_fact", source_row["canonical_fact_id"], input_name, source_row["value"], "(current / previous) - 1"),
                )
            inserted += 1
        previous = row
    return inserted
