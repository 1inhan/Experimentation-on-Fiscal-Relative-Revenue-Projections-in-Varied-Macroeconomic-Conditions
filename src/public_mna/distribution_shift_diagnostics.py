from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from .ridge_experiment import TARGET


@dataclass(frozen=True)
class DistributionShiftDiagnosticsConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    exp7_dir: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history"
    output_dir: str = "experiments/experiment_19_distribution_shift_diagnostics"
    export_dir: str = "export"
    target_column: str = TARGET
    start_test_year: int = 2012
    end_test_year: int = 2024
    min_train_years: int = 1
    size_column: str = "firm_log_revenue_lag1"


def run_distribution_shift_diagnostics(
    config: DistributionShiftDiagnosticsConfig = DistributionShiftDiagnosticsConfig(),
) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0

    years = sorted(int(year) for year in df["prediction_year"].unique())
    test_years = [
        year
        for year in years
        if config.start_test_year <= year <= config.end_test_year
        and len([prior for prior in years if prior < year]) >= config.min_train_years
    ]
    drift_rows = [compute_drift_for_year(df, year, config) for year in test_years]
    drift = pd.DataFrame(drift_rows)

    exp7 = load_exp7_performance(config)
    joined = drift.merge(exp7, on="prediction_year", how="left")
    correlations = correlate_drift_to_performance(joined)
    ranked = build_shift_rankings(joined)

    paths = {
        "drift_by_year": output_dir / "drift_by_year.csv",
        "drift_with_exp7_performance": output_dir / "drift_with_exp7_performance.csv",
        "drift_performance_correlations": output_dir / "drift_performance_correlations.csv",
        "largest_shift_years": output_dir / "largest_shift_years.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    drift.to_csv(paths["drift_by_year"], index=False)
    joined.to_csv(paths["drift_with_exp7_performance"], index=False)
    correlations.to_csv(paths["drift_performance_correlations"], index=False)
    ranked.to_csv(paths["largest_shift_years"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, joined, correlations, ranked, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def compute_drift_for_year(df: pd.DataFrame, test_year: int, config: DistributionShiftDiagnosticsConfig) -> dict:
    train = df[df["prediction_year"] < test_year].copy()
    holdout = df[df["prediction_year"] == test_year].copy()
    firm_columns = [
        column
        for column in df.columns
        if column.startswith("firm_")
        and column
        not in {
            "firm_id",
        }
    ]
    macro_columns = [column for column in df.columns if column.startswith("macro_")]

    train_size, holdout_size = size_buckets(train, holdout, config.size_column)
    train_peer, holdout_peer = peer_size_buckets(train, holdout)
    train_missing, holdout_missing = missingness_buckets(train, holdout)

    numeric_shift = numeric_feature_shift(train, holdout, firm_columns)
    macro_shift = macro_year_shift(df, train, holdout, macro_columns)

    return {
        "prediction_year": int(test_year),
        "train_rows": int(len(train)),
        "holdout_rows": int(len(holdout)),
        "train_year_count": int(train["prediction_year"].nunique()),
        "holdout_actual_outperform_rate": float(holdout["actual_outperform"].mean()),
        "js_sic2": js_divergence(train["sic_2"].astype(str), holdout["sic_2"].astype(str)),
        "js_sic3": js_divergence(train["sic_3"].astype(str), holdout["sic_3"].astype(str)),
        "js_size_quartile": js_divergence(train_size, holdout_size),
        "js_peer_group_size_quartile": js_divergence(train_peer, holdout_peer),
        "js_feature_missingness_quartile": js_divergence(train_missing, holdout_missing),
        "js_actual_outperform": js_divergence(train["actual_outperform"].astype(str), holdout["actual_outperform"].astype(str)),
        "mean_abs_standardized_firm_shift": numeric_shift["mean_abs_standardized_shift"],
        "max_abs_standardized_firm_shift": numeric_shift["max_abs_standardized_shift"],
        "top_shifted_firm_features": numeric_shift["top_shifted_features"],
        "macro_euclidean_z_distance": macro_shift["macro_euclidean_z_distance"],
        "macro_mean_abs_z_shift": macro_shift["macro_mean_abs_z_shift"],
        "top_shifted_macro_features": macro_shift["top_shifted_macro_features"],
        "composite_distribution_shift": float(
            np.nanmean(
                [
                    js_divergence(train["sic_2"].astype(str), holdout["sic_2"].astype(str)),
                    js_divergence(train_size, holdout_size),
                    js_divergence(train_peer, holdout_peer),
                    numeric_shift["mean_abs_standardized_shift"],
                    macro_shift["macro_mean_abs_z_shift"],
                ]
            )
        ),
    }


def js_divergence(train_values: pd.Series, holdout_values: pd.Series) -> float:
    categories = sorted(set(train_values.dropna().astype(str)) | set(holdout_values.dropna().astype(str)))
    if not categories:
        return np.nan
    train_counts = train_values.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy(dtype=float)
    holdout_counts = holdout_values.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy(dtype=float)
    return float(jensenshannon(train_counts, holdout_counts, base=2.0) ** 2)


def size_buckets(train: pd.DataFrame, holdout: pd.DataFrame, size_column: str) -> tuple[pd.Series, pd.Series]:
    if size_column not in train.columns:
        fallback = pd.Series(["unknown"] * len(train), index=train.index)
        return fallback, pd.Series(["unknown"] * len(holdout), index=holdout.index)
    return quantile_buckets(train[size_column], holdout[size_column], labels=("q1_small", "q2", "q3", "q4_large"))


def peer_size_buckets(train: pd.DataFrame, holdout: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    column = "industry_peer_group_size_prediction_year"
    if column not in train.columns:
        fallback = pd.Series(["unknown"] * len(train), index=train.index)
        return fallback, pd.Series(["unknown"] * len(holdout), index=holdout.index)
    return quantile_buckets(train[column], holdout[column], labels=("q1_sparse", "q2", "q3", "q4_dense"))


def missingness_buckets(train: pd.DataFrame, holdout: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    column = "firm_financial_feature_count_lag1"
    if column not in train.columns:
        fallback = pd.Series(["unknown"] * len(train), index=train.index)
        return fallback, pd.Series(["unknown"] * len(holdout), index=holdout.index)
    return quantile_buckets(train[column], holdout[column], labels=("q1_low_count", "q2", "q3", "q4_high_count"))


def quantile_buckets(train_values: pd.Series, holdout_values: pd.Series, labels: tuple[str, str, str, str]) -> tuple[pd.Series, pd.Series]:
    train_numeric = pd.to_numeric(train_values, errors="coerce")
    holdout_numeric = pd.to_numeric(holdout_values, errors="coerce")
    quantiles = train_numeric.dropna().quantile([0.25, 0.5, 0.75]).to_numpy(dtype=float)
    if len(np.unique(quantiles)) < 3:
        train_bucket = pd.Series(np.where(train_numeric.isna(), "missing", "observed"), index=train_values.index)
        holdout_bucket = pd.Series(np.where(holdout_numeric.isna(), "missing", "observed"), index=holdout_values.index)
        return train_bucket, holdout_bucket
    bins = [-np.inf, *quantiles, np.inf]
    train_bucket = pd.cut(train_numeric, bins=bins, labels=labels, include_lowest=True).astype(str)
    holdout_bucket = pd.cut(holdout_numeric, bins=bins, labels=labels, include_lowest=True).astype(str)
    train_bucket[train_numeric.isna()] = "missing"
    holdout_bucket[holdout_numeric.isna()] = "missing"
    return train_bucket, holdout_bucket


def numeric_feature_shift(train: pd.DataFrame, holdout: pd.DataFrame, columns: list[str]) -> dict:
    rows = []
    for column in columns:
        train_values = pd.to_numeric(train[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        holdout_values = pd.to_numeric(holdout[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if train_values.notna().sum() < 20 or holdout_values.notna().sum() < 20:
            continue
        std = float(train_values.std())
        if not np.isfinite(std) or std <= 1e-12:
            continue
        shift = float((holdout_values.mean() - train_values.mean()) / std)
        rows.append((column, shift, abs(shift)))
    if not rows:
        return {"mean_abs_standardized_shift": np.nan, "max_abs_standardized_shift": np.nan, "top_shifted_features": ""}
    shifts = pd.DataFrame(rows, columns=["feature", "standardized_shift", "abs_shift"]).sort_values("abs_shift", ascending=False)
    top = "; ".join(f"{row.feature}:{row.standardized_shift:.2f}" for row in shifts.head(8).itertuples())
    return {
        "mean_abs_standardized_shift": float(shifts["abs_shift"].mean()),
        "max_abs_standardized_shift": float(shifts["abs_shift"].max()),
        "top_shifted_features": top,
    }


def macro_year_shift(df: pd.DataFrame, train: pd.DataFrame, holdout: pd.DataFrame, columns: list[str]) -> dict:
    macro_years = df[["prediction_year", *columns]].drop_duplicates("prediction_year").copy()
    train_years = sorted(train["prediction_year"].unique())
    holdout_year = int(holdout["prediction_year"].iloc[0])
    train_macro = macro_years[macro_years["prediction_year"].isin(train_years)]
    holdout_macro = macro_years[macro_years["prediction_year"].eq(holdout_year)]
    rows = []
    for column in columns:
        train_values = pd.to_numeric(train_macro[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        holdout_value = pd.to_numeric(holdout_macro[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if train_values.notna().sum() < 2 or holdout_value.notna().sum() < 1:
            continue
        std = float(train_values.std())
        if not np.isfinite(std) or std <= 1e-12:
            continue
        shift = float((holdout_value.iloc[0] - train_values.mean()) / std)
        rows.append((column, shift, abs(shift)))
    if not rows:
        return {"macro_euclidean_z_distance": np.nan, "macro_mean_abs_z_shift": np.nan, "top_shifted_macro_features": ""}
    shifts = pd.DataFrame(rows, columns=["feature", "z_shift", "abs_shift"]).sort_values("abs_shift", ascending=False)
    top = "; ".join(f"{row.feature}:{row.z_shift:.2f}" for row in shifts.head(8).itertuples())
    return {
        "macro_euclidean_z_distance": float(np.sqrt(np.mean(np.square(shifts["z_shift"])))),
        "macro_mean_abs_z_shift": float(shifts["abs_shift"].mean()),
        "top_shifted_macro_features": top,
    }


def load_exp7_performance(config: DistributionShiftDiagnosticsConfig) -> pd.DataFrame:
    exp7_dir = Path(config.exp7_dir)
    metrics = pd.read_csv(exp7_dir / "cv_vs_holdout_metrics.csv")
    confidence = pd.read_csv(exp7_dir / "cv_vs_holdout_confidence.csv")
    top10 = confidence[confidence["slice"] == "top_10pct_predicted_probability"].copy()
    out = metrics.rename(columns={"walk_forward_test_year": "prediction_year"}).copy()
    top10 = top10.rename(columns={"walk_forward_test_year": "prediction_year"})
    out = out.merge(
        top10[
            [
                "prediction_year",
                "cv_actual_outperform_rate",
                "holdout_actual_outperform_rate",
                "holdout_minus_cv_actual_outperform_rate",
            ]
        ],
        on="prediction_year",
        how="left",
    )
    out = out.rename(
        columns={
            "cv_actual_outperform_rate": "cv_top10_precision",
            "holdout_actual_outperform_rate": "holdout_top10_precision",
            "holdout_minus_cv_actual_outperform_rate": "holdout_minus_cv_top10_precision",
        }
    )
    return out


def correlate_drift_to_performance(joined: pd.DataFrame) -> pd.DataFrame:
    drift_columns = [
        "js_sic2",
        "js_sic3",
        "js_size_quartile",
        "js_peer_group_size_quartile",
        "js_feature_missingness_quartile",
        "mean_abs_standardized_firm_shift",
        "max_abs_standardized_firm_shift",
        "macro_euclidean_z_distance",
        "macro_mean_abs_z_shift",
        "composite_distribution_shift",
    ]
    performance_columns = [
        "holdout_minus_cv_accuracy",
        "holdout_minus_cv_auc",
        "holdout_minus_cv_precision_outperform",
        "holdout_minus_cv_top10_precision",
        "holdout_accuracy",
        "holdout_auc",
        "holdout_top10_precision",
    ]
    rows = []
    for drift_col in drift_columns:
        for performance_col in performance_columns:
            valid = joined[[drift_col, performance_col]].dropna()
            if len(valid) < 4:
                continue
            corr, pvalue = spearmanr(valid[drift_col], valid[performance_col])
            rows.append(
                {
                    "drift_metric": drift_col,
                    "performance_metric": performance_col,
                    "spearman_correlation": float(corr),
                    "p_value": float(pvalue),
                    "n_years": int(len(valid)),
                }
            )
    return pd.DataFrame(rows).sort_values(["performance_metric", "spearman_correlation"]).reset_index(drop=True)


def build_shift_rankings(joined: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "prediction_year",
        "composite_distribution_shift",
        "js_sic2",
        "js_size_quartile",
        "mean_abs_standardized_firm_shift",
        "macro_mean_abs_z_shift",
        "holdout_minus_cv_auc",
        "holdout_minus_cv_top10_precision",
        "holdout_top10_precision",
        "top_shifted_firm_features",
        "top_shifted_macro_features",
    ]
    return joined[columns].sort_values("composite_distribution_shift", ascending=False).reset_index(drop=True)


def build_summary(
    config: DistributionShiftDiagnosticsConfig,
    joined: pd.DataFrame,
    correlations: pd.DataFrame,
    ranked: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    top_corr = correlations[
        correlations["performance_metric"].isin(["holdout_minus_cv_auc", "holdout_minus_cv_top10_precision", "holdout_top10_precision"])
    ].copy()
    top_corr["abs_corr"] = top_corr["spearman_correlation"].abs()
    top_corr = top_corr.sort_values("abs_corr", ascending=False).drop(columns=["abs_corr"]).head(20)
    return {
        "experiment": "experiment_19_distribution_shift_diagnostics",
        "design": "Distribution-shift diagnostics comparing each future holdout year to the prior-year training pool using JS divergence and numeric feature/macro shift metrics.",
        "config": asdict(config),
        "largest_shift_years": ranked.head(10).to_dict(orient="records"),
        "top_correlations": top_corr.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_19_distribution_shift_diagnostics"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp19_{path.name}")
