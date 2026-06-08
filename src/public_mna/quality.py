from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


CORE_FEATURES = [
    "revenue",
    "assets",
    "net_income",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "revenue_growth_t",
    "asset_growth",
    "current_ratio",
    "liabilities_to_assets",
    "cash_to_assets",
    "free_cash_flow_margin",
    "capex_intensity",
    "peer_group_size",
    "target_peer_relative_next_year_revenue_growth",
]

FINANCIAL_SANITY_RULES = {
    "nonpositive_revenue": lambda row: get_float(row, "revenue") is not None and get_float(row, "revenue") <= 0,
    "negative_assets": lambda row: get_float(row, "assets") is not None and get_float(row, "assets") < 0,
    "current_ratio_negative": lambda row: get_float(row, "current_ratio") is not None and get_float(row, "current_ratio") < 0,
    "liabilities_to_assets_extreme": lambda row: abs_or_false(get_float(row, "liabilities_to_assets"), 5),
    "gross_margin_extreme": lambda row: abs_or_false(get_float(row, "gross_margin"), 2),
    "operating_margin_extreme": lambda row: abs_or_false(get_float(row, "operating_margin"), 5),
    "net_margin_extreme": lambda row: abs_or_false(get_float(row, "net_margin"), 5),
    "revenue_growth_extreme": lambda row: abs_or_false(get_float(row, "revenue_growth_t"), 5),
    "target_extreme": lambda row: abs_or_false(get_float(row, "target_peer_relative_next_year_revenue_growth"), 5),
}


def generate_quality_reports(panel_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(panel_path)
    missingness = build_missingness(rows)
    target_summary = summarize_numeric(rows, "target_peer_relative_next_year_revenue_growth")
    peer_summary = build_peer_summary(rows)
    outliers = build_outlier_rows(rows)
    sanity = build_sanity_rows(rows)

    missingness_path = output_dir / "quality_missingness.csv"
    outliers_path = output_dir / "quality_outliers.csv"
    sanity_path = output_dir / "quality_sanity_flags.csv"
    summary_path = output_dir / "quality_summary.json"
    write_rows(missingness_path, missingness)
    write_rows(outliers_path, outliers)
    write_rows(sanity_path, sanity)

    summary = {
        "panel_path": str(panel_path),
        "rows": len(rows),
        "columns": len(rows[0]) if rows else 0,
        "year_counts": dict(sorted(Counter(row["fiscal_year"] for row in rows).items())),
        "unique_ciks": len({row["cik"] for row in rows}),
        "unique_sic2": len({row["sic_2"] for row in rows}),
        "unique_sic3": len({row["sic_3"] for row in rows}),
        "target_summary": target_summary,
        "peer_summary": peer_summary,
        "missingness_path": str(missingness_path),
        "outliers_path": str(outliers_path),
        "sanity_flags_path": str(sanity_path),
        "sanity_flag_rows": len(sanity),
        "outlier_rows": len(outliers),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    summary["summary_path"] = str(summary_path)
    return summary


def build_quality_filtered_dataset(
    panel_path: Path,
    processed_dir: Path,
    output_dir: Path,
    *,
    min_revenue: float = 1_000_000.0,
    max_abs_growth: float = 5.0,
) -> dict:
    """Create a transparent candidate modeling file after basic quality filters."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(panel_path)
    kept: list[dict[str, str]] = []
    exclusions: list[dict[str, str]] = []
    for row in rows:
        reasons = quality_exclusion_reasons(row, min_revenue=min_revenue, max_abs_growth=max_abs_growth)
        if reasons:
            excluded = {
                "cik": row["cik"],
                "company_name": row["company_name"],
                "fiscal_year": row["fiscal_year"],
                "sic": row["sic"],
                "reasons": ";".join(reasons),
                "revenue": row.get("revenue", ""),
                "assets": row.get("assets", ""),
                "revenue_growth_t": row.get("revenue_growth_t", ""),
                "revenue_growth_t_plus_1": row.get("revenue_growth_t_plus_1", ""),
                "target": row.get("target_peer_relative_next_year_revenue_growth", ""),
                "accession_number": row["accession_number"],
            }
            exclusions.append(excluded)
        else:
            kept.append(row)

    filtered_path = processed_dir / "model_dataset_with_macro_quality_filtered.csv"
    exclusions_path = output_dir / "quality_filter_exclusions.csv"
    report_path = output_dir / "quality_filter_report.json"
    write_rows(filtered_path, kept)
    write_rows(exclusions_path, exclusions)
    report = {
        "input_path": str(panel_path),
        "filtered_path": str(filtered_path),
        "exclusions_path": str(exclusions_path),
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "excluded_rows": len(exclusions),
        "min_revenue": min_revenue,
        "max_abs_growth": max_abs_growth,
        "kept_year_counts": dict(sorted(Counter(row["fiscal_year"] for row in kept).items())),
        "exclusion_reason_counts": dict(Counter(reason for row in exclusions for reason in row["reasons"].split(";"))),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    report["report_path"] = str(report_path)
    return report


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def build_missingness(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if not rows:
        return []
    output = []
    total = len(rows)
    for column in rows[0].keys():
        missing = sum(1 for row in rows if row.get(column) in {"", None})
        output.append({
            "column": column,
            "missing_count": str(missing),
            "missing_rate": str(missing / total),
            "non_missing_count": str(total - missing),
            "core_feature": "1" if column in CORE_FEATURES else "0",
        })
    return sorted(output, key=lambda row: (row["core_feature"] != "1", -float(row["missing_rate"]), row["column"]))


def build_peer_summary(rows: list[dict[str, str]]) -> dict:
    sizes = [get_float(row, "peer_group_size") for row in rows]
    sizes = [size for size in sizes if size is not None]
    levels = Counter(row.get("peer_group_level", "") for row in rows)
    return {
        "level_counts": dict(levels),
        "min_peer_group_size": min(sizes) if sizes else None,
        "median_peer_group_size": percentile(sizes, 0.5),
        "p10_peer_group_size": percentile(sizes, 0.1),
        "p90_peer_group_size": percentile(sizes, 0.9),
        "rows_below_5_peers": sum(1 for size in sizes if size < 5),
    }


def build_outlier_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    columns = [
        "revenue_growth_t",
        "target_peer_relative_next_year_revenue_growth",
        "gross_margin",
        "operating_margin",
        "net_margin",
        "free_cash_flow_margin",
        "capex_intensity",
        "liabilities_to_assets",
    ]
    output = []
    for column in columns:
        values = [get_float(row, column) for row in rows]
        values = [value for value in values if value is not None]
        low = percentile(values, 0.01)
        high = percentile(values, 0.99)
        if low is None or high is None:
            continue
        for row in rows:
            value = get_float(row, column)
            if value is None:
                continue
            if value < low or value > high:
                output.append({
                    "cik": row["cik"],
                    "company_name": row["company_name"],
                    "fiscal_year": row["fiscal_year"],
                    "sic": row["sic"],
                    "column": column,
                    "value": str(value),
                    "p01": str(low),
                    "p99": str(high),
                    "accession_number": row["accession_number"],
                })
    return output


def build_sanity_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output = []
    for row in rows:
        for rule_name, rule in FINANCIAL_SANITY_RULES.items():
            if rule(row):
                output.append({
                    "cik": row["cik"],
                    "company_name": row["company_name"],
                    "fiscal_year": row["fiscal_year"],
                    "sic": row["sic"],
                    "rule": rule_name,
                    "revenue": row.get("revenue", ""),
                    "assets": row.get("assets", ""),
                    "target": row.get("target_peer_relative_next_year_revenue_growth", ""),
                    "accession_number": row["accession_number"],
                })
    return output


def quality_exclusion_reasons(row: dict[str, str], *, min_revenue: float, max_abs_growth: float) -> list[str]:
    reasons = []
    revenue = get_float(row, "revenue")
    assets = get_float(row, "assets")
    peer_group_size = get_float(row, "peer_group_size")
    if revenue is None or revenue < min_revenue:
        reasons.append("revenue_below_minimum")
    if assets is not None and assets <= 0:
        reasons.append("nonpositive_assets")
    if peer_group_size is None or peer_group_size < 5:
        reasons.append("peer_group_below_5")
    for column in [
        "revenue_growth_t",
        "revenue_growth_t_plus_1",
        "target_peer_relative_next_year_revenue_growth",
    ]:
        value = get_float(row, column)
        if value is None:
            reasons.append(f"missing_{column}")
        elif abs(value) > max_abs_growth:
            reasons.append(f"{column}_outside_abs_{max_abs_growth:g}")
    return reasons


def summarize_numeric(rows: list[dict[str, str]], column: str) -> dict:
    values = [get_float(row, column) for row in rows]
    values = [value for value in values if value is not None]
    return {
        "count": len(values),
        "missing": len(rows) - len(values),
        "mean": mean(values),
        "p01": percentile(values, 0.01),
        "p05": percentile(values, 0.05),
        "p25": percentile(values, 0.25),
        "median": percentile(values, 0.5),
        "p75": percentile(values, 0.75),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def get_float(row: dict[str, str], column: str) -> float | None:
    value = row.get(column)
    if value in {"", None}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def abs_or_false(value: float | None, threshold: float) -> bool:
    return value is not None and abs(value) > threshold


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    index = (len(sorted_values) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = index - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
