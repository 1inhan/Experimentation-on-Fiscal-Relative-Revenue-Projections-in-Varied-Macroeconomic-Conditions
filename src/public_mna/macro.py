from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path


SERIES = {
    "GDPC1": "real_gdp",
    "CPIAUCSL": "cpi",
    "UNRATE": "unemployment_rate",
    "FEDFUNDS": "fed_funds_rate",
    "DGS10": "ten_year_treasury_yield",
    "T10Y2Y": "ten_year_two_year_spread",
    "INDPRO": "industrial_production",
    "PPIACO": "ppi",
    "USREC": "recession_indicator",
}


@dataclass(frozen=True)
class Observation:
    obs_date: date
    value: float


def clean_fred_data(raw_dir: Path, processed_dir: Path, output_dir: Path, *, start_year: int = 2010, end_year: int = 2025) -> dict:
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    observations = {series: read_series(raw_dir / f"{series}.csv", series) for series in SERIES}
    annual_rows = []
    for year in range(start_year, end_year + 1):
        row = {"year": str(year)}
        for series, prefix in SERIES.items():
            current = values_for_year(observations[series], year)
            previous = values_for_year(observations[series], year - 1)
            row[f"{prefix}_avg"] = value_or_blank(mean(obs.value for obs in current))
            row[f"{prefix}_end"] = value_or_blank(last_value(current))
            row[f"{prefix}_yoy_growth"] = value_or_blank(yoy_growth(last_value(current), last_value(previous)))
            if series == "USREC":
                row["recession_months"] = str(sum(1 for obs in current if obs.value == 1.0))
                row["recession_any"] = "1" if any(obs.value == 1.0 for obs in current) else "0"
        annual_rows.append(row)

    annual_path = processed_dir / "fred_annual_macro_features.csv"
    write_rows(annual_path, annual_rows)
    report = {
        "annual_macro_path": str(annual_path),
        "start_year": start_year,
        "end_year": end_year,
        "series": {
            series: {
                "rows": len(obs),
                "first": obs[0].obs_date.isoformat() if obs else None,
                "last": obs[-1].obs_date.isoformat() if obs else None,
            }
            for series, obs in observations.items()
        },
        "annual_rows": len(annual_rows),
    }
    report_path = output_dir / "fred_macro_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def merge_macro_with_panel(
    panel_path: Path,
    macro_path: Path,
    processed_dir: Path,
    output_dir: Path,
) -> dict:
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    macro_by_year = read_macro_rows(macro_path)
    output_path = processed_dir / "model_dataset_with_macro.csv"
    rows_written = 0
    missing_macro_years: set[str] = set()
    with panel_path.open(newline="") as input_handle, output_path.open("w", newline="") as output_handle:
        reader = csv.DictReader(input_handle)
        macro_fields = [field for field in next(iter(macro_by_year.values())).keys() if field != "year"]
        fieldnames = list(reader.fieldnames or []) + [field for field in macro_fields if field not in (reader.fieldnames or [])]
        writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in reader:
            macro = macro_by_year.get(row["fiscal_year"])
            if not macro:
                missing_macro_years.add(row["fiscal_year"])
                continue
            merged = dict(row)
            for field in macro_fields:
                merged[field] = macro[field]
            writer.writerow(merged)
            rows_written += 1
    report = {
        "model_dataset_with_macro_path": str(output_path),
        "rows_written": rows_written,
        "missing_macro_years": sorted(missing_macro_years),
    }
    report_path = output_dir / "model_dataset_with_macro_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def read_series(path: Path, series: str) -> list[Observation]:
    observations = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = parse_float(row.get(series))
            if value is None:
                continue
            observations.append(Observation(date.fromisoformat(row["observation_date"]), value))
    return sorted(observations, key=lambda obs: obs.obs_date)


def values_for_year(observations: list[Observation], year: int) -> list[Observation]:
    return [obs for obs in observations if obs.obs_date.year == year]


def mean(values) -> float | None:
    vals = list(values)
    return sum(vals) / len(vals) if vals else None


def last_value(observations: list[Observation]) -> float | None:
    return observations[-1].value if observations else None


def yoy_growth(current: float | None, previous: float | None) -> float | None:
    if current is None or previous in {None, 0}:
        return None
    return (current - previous) / previous


def parse_float(value: str | None) -> float | None:
    if value in {None, "", "."}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def value_or_blank(value: float | None) -> str:
    return "" if value is None else str(value)


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_macro_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        return {row["year"]: row for row in csv.DictReader(handle)}
