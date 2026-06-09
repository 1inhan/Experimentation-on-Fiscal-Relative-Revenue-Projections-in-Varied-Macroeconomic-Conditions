from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


Z_TARGET = "target_robust_industry_z_revenue_growth"
DISPERSION = "industry_mad_scaled_growth_prediction_year"


def build_robust_z_target_dataset(
    primary_dataset: Path,
    processed_dir: Path,
    output_dir: Path,
    *,
    min_revenue: float = 1_000_000.0,
    max_abs_growth: float = 5.0,
    max_abs_z: float = 5.0,
) -> dict:
    """Build Experiment 2 target: robust industry z-score of prediction-year revenue growth."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(primary_dataset, dtype={"firm_id": str, "cik": str, "industry_id": str})
    df["growth_prediction_year"] = pd.to_numeric(df["growth_prediction_year"], errors="coerce")

    z_values = []
    medians = []
    dispersions = []
    exclusion_reasons = []
    for _, row in df.iterrows():
        mask = (
            (df["prediction_year"] == row["prediction_year"])
            & (df["industry_id"] == row["industry_id"])
            & (df["firm_id"] != row["firm_id"])
        )
        peers = df.loc[mask, "growth_prediction_year"].dropna()
        if peers.empty:
            z_values.append(np.nan)
            medians.append(np.nan)
            dispersions.append(np.nan)
            exclusion_reasons.append("missing_peer_growths")
            continue
        median = float(peers.median())
        mad = float((peers - median).abs().median())
        scaled_mad = 1.4826 * mad
        medians.append(median)
        dispersions.append(scaled_mad)
        if not np.isfinite(scaled_mad) or scaled_mad <= 0:
            z_values.append(np.nan)
            exclusion_reasons.append("zero_or_missing_peer_dispersion")
            continue
        z = (float(row["growth_prediction_year"]) - median) / scaled_mad
        z_values.append(z)
        exclusion_reasons.append("")

    df["industry_median_growth_prediction_year"] = medians
    df[DISPERSION] = dispersions
    df[Z_TARGET] = z_values
    df["target_exclusion_reason_z"] = exclusion_reasons

    quality_reasons = []
    for _, row in df.iterrows():
        reasons = quality_reasons_for_z_row(
            row,
            min_revenue=min_revenue,
            max_abs_growth=max_abs_growth,
            max_abs_z=max_abs_z,
        )
        quality_reasons.append(";".join(reasons))
    df["quality_pass"] = ["0" if reasons else "1" for reasons in quality_reasons]
    df["quality_exclusion_reasons"] = quality_reasons

    all_path = processed_dir / "independent_year_robust_z_dataset.csv"
    quality_path = processed_dir / "independent_year_robust_z_quality_filtered.csv"
    exclusions_path = output_dir / "robust_z_target_exclusions.csv"
    report_path = output_dir / "robust_z_target_report.json"

    quality_df = df[df["quality_pass"] == "1"].copy()
    exclusions_df = df[df["quality_pass"] != "1"][
        [
            "firm_id",
            "company_name",
            "prediction_year",
            "feature_year",
            "industry_id",
            "growth_prediction_year",
            Z_TARGET,
            "quality_exclusion_reasons",
        ]
    ].copy()
    df.to_csv(all_path, index=False)
    quality_df.to_csv(quality_path, index=False)
    exclusions_df.to_csv(exclusions_path, index=False)

    report = {
        "source_primary_dataset": str(primary_dataset),
        "dataset_path": str(all_path),
        "quality_filtered_path": str(quality_path),
        "exclusions_path": str(exclusions_path),
        "rows": int(len(df)),
        "quality_filtered_rows": int(len(quality_df)),
        "excluded_rows": int(len(exclusions_df)),
        "target": Z_TARGET,
        "target_definition": "(company growth - ex-firm industry median growth) / (1.4826 * ex-firm industry MAD)",
        "quality_exclusion_reason_counts": dict(Counter(reason for reasons in quality_reasons for reason in reasons.split(";") if reason)),
        "year_counts": {str(k): int(v) for k, v in df["prediction_year"].value_counts().sort_index().items()},
        "quality_year_counts": {str(k): int(v) for k, v in quality_df["prediction_year"].value_counts().sort_index().items()},
        "target_summary": summarize(df[Z_TARGET]),
        "quality_target_summary": summarize(quality_df[Z_TARGET]),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    report["report_path"] = str(report_path)
    return report


def quality_reasons_for_z_row(row: pd.Series, *, min_revenue: float, max_abs_growth: float, max_abs_z: float) -> list[str]:
    reasons = []
    feature_revenue = to_float(row.get("revenue_feature_year"))
    prediction_revenue = to_float(row.get("revenue_prediction_year"))
    feature_assets = to_float(row.get("firm_assets_lag1"))
    growth = to_float(row.get("growth_prediction_year"))
    z = to_float(row.get(Z_TARGET))
    dispersion = to_float(row.get(DISPERSION))
    target_exclusion = row.get("target_exclusion_reason_z")
    if target_exclusion:
        reasons.append(str(target_exclusion))
    if feature_revenue is None or feature_revenue < min_revenue:
        reasons.append("feature_revenue_below_minimum")
    if prediction_revenue is None or prediction_revenue < min_revenue:
        reasons.append("prediction_revenue_below_minimum")
    if feature_assets is not None and feature_assets <= 0:
        reasons.append("nonpositive_feature_assets")
    if dispersion is None or dispersion <= 0:
        reasons.append("missing_or_nonpositive_peer_dispersion")
    if growth is None:
        reasons.append("missing_growth_prediction_year")
    elif abs(growth) > max_abs_growth:
        reasons.append(f"growth_prediction_year_outside_abs_{max_abs_growth:g}")
    if z is None:
        reasons.append(f"missing_{Z_TARGET}")
    elif abs(z) > max_abs_z:
        reasons.append(f"{Z_TARGET}_outside_abs_{max_abs_z:g}")
    return reasons


def to_float(value: object) -> float | None:
    if value is None or value == "" or value == ".":
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def summarize(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"count": 0, "missing": int(series.isna().sum())}
    return {
        "count": int(values.count()),
        "missing": int(series.isna().sum()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "min": float(values.min()),
        "max": float(values.max()),
        "p01": float(values.quantile(0.01)),
        "p05": float(values.quantile(0.05)),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
    }

