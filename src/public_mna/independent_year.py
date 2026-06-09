from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


FIRM_FEATURE_COLUMNS = [
    "revenue",
    "cost_of_revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "income_before_tax",
    "income_tax_expense",
    "interest_expense",
    "assets",
    "current_assets",
    "liabilities",
    "current_liabilities",
    "stockholders_equity",
    "cash_and_equivalents",
    "short_term_debt",
    "long_term_debt",
    "operating_cash_flow",
    "capital_expenditures",
    "depreciation_and_amortization",
    "rd_expense",
    "sga_expense",
    "share_based_compensation",
    "basic_shares",
    "diluted_shares",
    "basic_eps",
    "diluted_eps",
    "gross_profit_constructed",
    "total_debt",
    "net_debt",
    "free_cash_flow",
    "log_revenue",
    "log_assets",
    "revenue_growth_t",
    "asset_growth",
    "diluted_share_growth",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "free_cash_flow_margin",
    "capex_intensity",
    "rd_intensity",
    "sga_intensity",
    "sbc_intensity",
    "current_ratio",
    "cash_to_assets",
    "liabilities_to_assets",
    "equity_to_assets",
    "debt_to_assets",
    "debt_to_equity",
    "net_debt_to_assets",
    "operating_cash_flow_to_assets",
    "free_cash_flow_to_assets",
    "asset_turnover",
    "company_minus_peer_revenue_growth_t",
    "financial_feature_count",
]


def build_independent_year_dataset(
    panel_path: Path,
    macro_path: Path,
    processed_dir: Path,
    output_dir: Path,
    *,
    start_prediction_year: int = 2011,
    end_prediction_year: int = 2024,
    min_peer_group: int = 20,
    min_revenue: float = 1_000_000.0,
    max_abs_growth: float = 5.0,
) -> dict:
    """Build X_(t-1) -> y_t dataset with industry-relative current-year target."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_rows = read_rows(panel_path)
    macro_by_year = read_macro_rows(macro_path)
    by_cik_year = {(row["cik"], row["fiscal_year"]): row for row in panel_rows}
    candidates = []

    for target_row in panel_rows:
        prediction_year = safe_int(target_row.get("fiscal_year"))
        if prediction_year is None or prediction_year < start_prediction_year or prediction_year > end_prediction_year:
            continue
        feature_year = prediction_year - 1
        feature_row = by_cik_year.get((target_row["cik"], str(feature_year)))
        if not feature_row:
            continue
        macro_row = macro_by_year.get(str(feature_year))
        if not macro_row:
            continue
        growth = revenue_growth(feature_row, target_row)
        if growth is None:
            continue
        industry_id = target_row.get("sic_2", "")
        if not industry_id:
            continue
        candidates.append({
            "target_row": target_row,
            "feature_row": feature_row,
            "macro_row": macro_row,
            "prediction_year": prediction_year,
            "feature_year": feature_year,
            "industry_id": industry_id,
            "growth": growth,
        })

    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for item in candidates:
        grouped[(item["prediction_year"], item["industry_id"])].append(item)

    rows = []
    exclusions = []
    for item in candidates:
        group = grouped[(item["prediction_year"], item["industry_id"])]
        if len(group) < min_peer_group:
            exclusions.append(exclusion_row(item, "industry_year_below_min_peer_group"))
            continue
        peer_growths = [peer["growth"] for peer in group if peer["target_row"]["cik"] != item["target_row"]["cik"]]
        if len(peer_growths) < min_peer_group - 1:
            exclusions.append(exclusion_row(item, "insufficient_ex_firm_peers"))
            continue
        industry_median = median(peer_growths)
        if industry_median is None:
            exclusions.append(exclusion_row(item, "missing_industry_median"))
            continue
        target_primary = item["growth"] - industry_median
        row = build_output_row(item, industry_median, len(group), target_primary)
        quality_reasons = quality_reasons_for_independent_row(
            row,
            min_revenue=min_revenue,
            max_abs_growth=max_abs_growth,
        )
        row["quality_pass"] = "0" if quality_reasons else "1"
        row["quality_exclusion_reasons"] = ";".join(quality_reasons)
        rows.append(row)

    all_path = processed_dir / "independent_year_primary_dataset.csv"
    quality_path = processed_dir / "independent_year_primary_quality_filtered.csv"
    exclusions_path = output_dir / "independent_year_target_exclusions.csv"
    report_path = output_dir / "independent_year_primary_report.json"
    write_rows(all_path, rows)
    quality_rows = [row for row in rows if row["quality_pass"] == "1"]
    write_rows(quality_path, quality_rows)
    write_rows(exclusions_path, exclusions)
    report = {
        "source_panel_path": str(panel_path),
        "source_macro_path": str(macro_path),
        "dataset_path": str(all_path),
        "quality_filtered_path": str(quality_path),
        "target_exclusions_path": str(exclusions_path),
        "candidate_adjacent_year_rows": len(candidates),
        "rows_with_primary_target": len(rows),
        "quality_filtered_rows": len(quality_rows),
        "target_exclusion_rows": len(exclusions),
        "min_peer_group": min_peer_group,
        "industry_level": "sic_2",
        "feature_timing": "all firm and macro features from feature_year=t-1",
        "target_timing": "target is industry-median-relative revenue growth in prediction_year=t",
        "year_counts": dict(sorted(Counter(row["prediction_year"] for row in rows).items())),
        "quality_year_counts": dict(sorted(Counter(row["prediction_year"] for row in quality_rows).items())),
        "quality_exclusion_reason_counts": dict(Counter(reason for row in rows for reason in row["quality_exclusion_reasons"].split(";") if reason)),
        "target_summary": summarize_numeric(rows, "target_primary_industry_relative_growth"),
        "quality_target_summary": summarize_numeric(quality_rows, "target_primary_industry_relative_growth"),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    report["report_path"] = str(report_path)
    return report


def build_output_row(item: dict, industry_median: float, group_size: int, target_primary: float) -> dict[str, str]:
    feature_row = item["feature_row"]
    target_row = item["target_row"]
    row = {
        "firm_id": target_row["cik"],
        "cik": target_row["cik"],
        "company_name": target_row["company_name"],
        "prediction_year": str(item["prediction_year"]),
        "feature_year": str(item["feature_year"]),
        "industry_id": item["industry_id"],
        "sic": target_row["sic"],
        "sic_2": target_row["sic_2"],
        "sic_3": target_row["sic_3"],
        "target_accession_number": target_row["accession_number"],
        "feature_accession_number": feature_row["accession_number"],
        "revenue_feature_year": feature_row.get("revenue", ""),
        "revenue_prediction_year": target_row.get("revenue", ""),
        "growth_prediction_year": str(item["growth"]),
        "industry_median_growth_prediction_year": str(industry_median),
        "target_primary_industry_relative_growth": str(target_primary),
        "industry_peer_group_size_prediction_year": str(group_size),
    }
    for column in FIRM_FEATURE_COLUMNS:
        row[f"firm_{column}_lag1"] = feature_row.get(column, "")
    for column, value in item["macro_row"].items():
        if column == "year":
            continue
        row[f"macro_{column}_lag1"] = value
    return row


def exclusion_row(item: dict, reason: str) -> dict[str, str]:
    target_row = item["target_row"]
    return {
        "firm_id": target_row["cik"],
        "company_name": target_row["company_name"],
        "prediction_year": str(item["prediction_year"]),
        "feature_year": str(item["feature_year"]),
        "industry_id": item["industry_id"],
        "reason": reason,
        "growth_prediction_year": str(item["growth"]),
        "target_accession_number": target_row["accession_number"],
    }


def quality_reasons_for_independent_row(row: dict[str, str], *, min_revenue: float, max_abs_growth: float) -> list[str]:
    reasons = []
    feature_revenue = parse_float(row.get("revenue_feature_year"))
    target_revenue = parse_float(row.get("revenue_prediction_year"))
    feature_assets = parse_float(row.get("firm_assets_lag1"))
    growth = parse_float(row.get("growth_prediction_year"))
    target = parse_float(row.get("target_primary_industry_relative_growth"))
    if feature_revenue is None or feature_revenue < min_revenue:
        reasons.append("feature_revenue_below_minimum")
    if target_revenue is None or target_revenue < min_revenue:
        reasons.append("prediction_revenue_below_minimum")
    if feature_assets is not None and feature_assets <= 0:
        reasons.append("nonpositive_feature_assets")
    for name, value in (
        ("growth_prediction_year", growth),
        ("target_primary_industry_relative_growth", target),
    ):
        if value is None:
            reasons.append(f"missing_{name}")
        elif abs(value) > max_abs_growth:
            reasons.append(f"{name}_outside_abs_{max_abs_growth:g}")
    return reasons


def revenue_growth(feature_row: dict[str, str], target_row: dict[str, str]) -> float | None:
    revenue_t_minus_1 = parse_float(feature_row.get("revenue"))
    revenue_t = parse_float(target_row.get("revenue"))
    if revenue_t_minus_1 is None or revenue_t is None or revenue_t_minus_1 <= 0:
        return None
    return (revenue_t - revenue_t_minus_1) / revenue_t_minus_1


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_macro_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        return {row["year"]: row for row in csv.DictReader(handle)}


def parse_float(value: str | None) -> float | None:
    if value in {None, "", "."}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def safe_int(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def median(values: list[float]) -> float | None:
    if not values:
        return None
    clean = sorted(values)
    middle = len(clean) // 2
    if len(clean) % 2:
        return clean[middle]
    return (clean[middle - 1] + clean[middle]) / 2


def summarize_numeric(rows: list[dict[str, str]], column: str) -> dict:
    values = [parse_float(row.get(column)) for row in rows]
    values = [value for value in values if value is not None]
    return {
        "count": len(values),
        "missing": len(rows) - len(values),
        "mean": sum(values) / len(values) if values else None,
        "p01": percentile(values, 0.01),
        "p05": percentile(values, 0.05),
        "median": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    clean = sorted(values)
    index = (len(clean) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(clean) - 1)
    fraction = index - lower
    return clean[lower] * (1 - fraction) + clean[upper] * fraction


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
