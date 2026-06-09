from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


SIZE_TARGET = "target_size_adjusted_industry_relative_growth"
EXPECTED = "expected_growth_from_industry_size_model"
RESIDUAL_MODEL_N = "industry_size_model_peer_group_size"


def build_size_adjusted_target_dataset(
    primary_dataset: Path,
    processed_dir: Path,
    output_dir: Path,
    *,
    min_peer_group: int = 20,
    min_revenue: float = 1_000_000.0,
    max_abs_growth: float = 5.0,
    max_abs_target: float = 5.0,
) -> dict:
    """Build Experiment 3 target: residual growth after industry-year size adjustment."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(primary_dataset, dtype={"firm_id": str, "cik": str, "industry_id": str})
    numeric_cols = [
        "growth_prediction_year",
        "firm_log_revenue_lag1",
        "firm_log_assets_lag1",
        "revenue_feature_year",
        "revenue_prediction_year",
        "firm_assets_lag1",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    expected = pd.Series(np.nan, index=df.index, dtype=float)
    model_n = pd.Series(0, index=df.index, dtype=int)
    rank = pd.Series(0, index=df.index, dtype=int)
    for (_, _), group in df.groupby(["prediction_year", "industry_id"], sort=False):
        usable = group.dropna(subset=["growth_prediction_year", "firm_log_revenue_lag1", "firm_log_assets_lag1"])
        if len(usable) < min_peer_group:
            continue
        x = usable[["firm_log_revenue_lag1", "firm_log_assets_lag1"]].to_numpy(dtype=float)
        y = usable["growth_prediction_year"].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(usable)), x])
        try:
            beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        pred = design @ beta
        expected.loc[usable.index] = pred
        model_n.loc[usable.index] = len(usable)
        rank.loc[usable.index] = np.linalg.matrix_rank(design)

    df[EXPECTED] = expected
    df[RESIDUAL_MODEL_N] = model_n
    df["industry_size_model_rank"] = rank
    df[SIZE_TARGET] = df["growth_prediction_year"] - df[EXPECTED]

    quality_reasons = []
    for _, row in df.iterrows():
        reasons = quality_reasons_for_size_row(
            row,
            min_peer_group=min_peer_group,
            min_revenue=min_revenue,
            max_abs_growth=max_abs_growth,
            max_abs_target=max_abs_target,
        )
        quality_reasons.append(";".join(reasons))
    df["quality_pass"] = ["0" if reasons else "1" for reasons in quality_reasons]
    df["quality_exclusion_reasons"] = quality_reasons

    all_path = processed_dir / "independent_year_size_adjusted_dataset.csv"
    quality_path = processed_dir / "independent_year_size_adjusted_quality_filtered.csv"
    exclusions_path = output_dir / "size_adjusted_target_exclusions.csv"
    report_path = output_dir / "size_adjusted_target_report.json"

    quality_df = df[df["quality_pass"] == "1"].copy()
    exclusions_df = df[df["quality_pass"] != "1"][
        [
            "firm_id",
            "company_name",
            "prediction_year",
            "feature_year",
            "industry_id",
            "growth_prediction_year",
            SIZE_TARGET,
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
        "target": SIZE_TARGET,
        "target_definition": "growth residual from industry-year OLS model using prior-year log revenue and log assets",
        "min_peer_group": min_peer_group,
        "quality_exclusion_reason_counts": dict(Counter(reason for reasons in quality_reasons for reason in reasons.split(";") if reason)),
        "year_counts": {str(k): int(v) for k, v in df["prediction_year"].value_counts().sort_index().items()},
        "quality_year_counts": {str(k): int(v) for k, v in quality_df["prediction_year"].value_counts().sort_index().items()},
        "target_summary": summarize(df[SIZE_TARGET]),
        "quality_target_summary": summarize(quality_df[SIZE_TARGET]),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    report["report_path"] = str(report_path)
    return report


def quality_reasons_for_size_row(
    row: pd.Series,
    *,
    min_peer_group: int,
    min_revenue: float,
    max_abs_growth: float,
    max_abs_target: float,
) -> list[str]:
    reasons = []
    feature_revenue = to_float(row.get("revenue_feature_year"))
    prediction_revenue = to_float(row.get("revenue_prediction_year"))
    feature_assets = to_float(row.get("firm_assets_lag1"))
    growth = to_float(row.get("growth_prediction_year"))
    target = to_float(row.get(SIZE_TARGET))
    expected = to_float(row.get(EXPECTED))
    model_n = int(row.get(RESIDUAL_MODEL_N) or 0)
    rank = int(row.get("industry_size_model_rank") or 0)
    if model_n < min_peer_group:
        reasons.append("industry_year_below_min_size_model_peer_group")
    if rank < 2:
        reasons.append("insufficient_size_model_rank")
    if expected is None:
        reasons.append("missing_expected_growth_from_size_model")
    if feature_revenue is None or feature_revenue < min_revenue:
        reasons.append("feature_revenue_below_minimum")
    if prediction_revenue is None or prediction_revenue < min_revenue:
        reasons.append("prediction_revenue_below_minimum")
    if feature_assets is not None and feature_assets <= 0:
        reasons.append("nonpositive_feature_assets")
    if growth is None:
        reasons.append("missing_growth_prediction_year")
    elif abs(growth) > max_abs_growth:
        reasons.append(f"growth_prediction_year_outside_abs_{max_abs_growth:g}")
    if target is None:
        reasons.append(f"missing_{SIZE_TARGET}")
    elif abs(target) > max_abs_target:
        reasons.append(f"{SIZE_TARGET}_outside_abs_{max_abs_target:g}")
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

