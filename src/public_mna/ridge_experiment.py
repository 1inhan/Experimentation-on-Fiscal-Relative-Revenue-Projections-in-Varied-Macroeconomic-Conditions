from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold


TARGET = "target_primary_industry_relative_growth"
ID_COLUMNS = [
    "firm_id",
    "cik",
    "company_name",
    "prediction_year",
    "feature_year",
    "industry_id",
    "sic",
    "sic_2",
    "sic_3",
]
DEFAULT_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10_000.0, 100_000.0)


@dataclass(frozen=True)
class RidgeExperimentConfig:
    dataset_path: str = "data/processed/independent_year_primary_quality_filtered.csv"
    split_path: str = "experiments/primary_target/split_design/cv_fold_assignments.csv"
    output_dir: str = "experiments/primary_target/ridge_baseline"
    target_column: str = TARGET
    split_method: str = "industry_stratified_mmd"
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    inner_cv_folds: int = 5
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99


def run_ridge_baseline_experiment(config: RidgeExperimentConfig = RidgeExperimentConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str})
    splits = pd.read_csv(config.split_path, dtype={"firm_id": str, "industry_id": str})
    splits = splits[splits["method"] == config.split_method].copy()
    if splits.empty:
        raise ValueError(f"No fold assignments found for method={config.split_method!r}")

    feature_columns = select_feature_columns(df, target_column=config.target_column)
    size_feature_columns = [c for c in ["firm_log_revenue_lag1", "firm_log_assets_lag1"] if c in feature_columns]
    if not size_feature_columns:
        raise ValueError("Size-only Ridge needs at least one log size feature.")

    predictions = []
    metrics = []
    coefficients = []

    for year in sorted(df["prediction_year"].unique()):
        year_df = df[df["prediction_year"] == year].copy().reset_index(drop=True)
        year_splits = splits[splits["prediction_year"] == year].copy()
        merged = year_df.merge(
            year_splits[["firm_id", "prediction_year", "repetition", "fold"]],
            on=["firm_id", "prediction_year"],
            how="inner",
            validate="one_to_many",
        )
        expected = len(year_df) * year_splits["repetition"].nunique()
        if len(merged) != expected:
            raise ValueError(
                f"Fold merge mismatch for {year}: got {len(merged):,}, expected {expected:,}."
            )

        for repetition in sorted(merged["repetition"].unique()):
            rep_df = merged[merged["repetition"] == repetition].copy().reset_index(drop=True)
            for fold in sorted(rep_df["fold"].unique()):
                train = rep_df[rep_df["fold"] != fold].copy()
                valid = rep_df[rep_df["fold"] == fold].copy()
                fold_predictions, fold_metrics, fold_coefficients = fit_fold_models(
                    train=train,
                    valid=valid,
                    feature_columns=feature_columns,
                    size_feature_columns=size_feature_columns,
                    year=int(year),
                    repetition=int(repetition),
                    fold=int(fold),
                    config=config,
                )
                predictions.append(fold_predictions)
                metrics.extend(fold_metrics)
                coefficients.extend(fold_coefficients)

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_df = pd.DataFrame(metrics)
    coefficients_df = pd.DataFrame(coefficients)
    metrics_by_year = summarize_metrics_by_year(metrics_df)
    coefficients_by_year = summarize_coefficients_by_year(coefficients_df)
    feature_summary = summarize_features(coefficients_df)

    paths = {
        "predictions": output_dir / "predictions.csv",
        "metrics_by_fold": output_dir / "metrics_by_fold.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "coefficients_by_fold": output_dir / "coefficients_by_fold.csv",
        "coefficients_by_year": output_dir / "coefficients_by_year.csv",
        "feature_summary": output_dir / "feature_summary.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_df.to_csv(paths["metrics_by_fold"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    coefficients_df.to_csv(paths["coefficients_by_fold"], index=False)
    coefficients_by_year.to_csv(paths["coefficients_by_year"], index=False)
    feature_summary.to_csv(paths["feature_summary"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, df, feature_columns, size_feature_columns, metrics_df, feature_summary, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def select_feature_columns(df: pd.DataFrame, *, target_column: str = TARGET) -> list[str]:
    columns = [
        c
        for c in df.columns
        if (c.startswith("firm_") or c.startswith("macro_"))
        and c != target_column
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    leakage_fragments = [
        "prediction_year",
        "target",
        "accession",
        "revenue_prediction_year",
        "growth_prediction_year",
        "industry_median_growth_prediction_year",
    ]
    return [c for c in columns if not any(fragment in c for fragment in leakage_fragments)]


def fit_fold_models(
    *,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    feature_columns: list[str],
    size_feature_columns: list[str],
    year: int,
    repetition: int,
    fold: int,
    config: RidgeExperimentConfig,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    y_train = train[config.target_column].to_numpy(dtype=float)
    y_valid = valid[config.target_column].to_numpy(dtype=float)
    base = valid[["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "fold"]].copy()
    base["repetition"] = repetition
    base["y_true"] = y_valid

    prediction_frames = []
    metrics = []
    coefficients = []

    baseline_predictions = {
        "zero_baseline": np.zeros(len(valid), dtype=float),
        "train_mean_baseline": np.full(len(valid), float(np.mean(y_train)), dtype=float),
    }
    for model_name, y_pred in baseline_predictions.items():
        prediction_frames.append(with_predictions(base, model_name, y_pred))
        metrics.append(score_predictions(y_valid, y_pred, model_name, year, repetition, fold, alpha=np.nan))

    for model_name, columns in {
        "ridge_size_only": size_feature_columns,
        "ridge_full": feature_columns,
    }.items():
        fit = fit_ridge(train[columns], y_train, valid[columns], config)
        prediction_frames.append(with_predictions(base, model_name, fit["predictions"]))
        metrics.append(score_predictions(y_valid, fit["predictions"], model_name, year, repetition, fold, alpha=fit["alpha"]))
        coefficients.extend(coefficient_rows(fit, model_name, year, repetition, fold))

    return pd.concat(prediction_frames, ignore_index=True), metrics, coefficients


def fit_ridge(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_valid: pd.DataFrame,
    config: RidgeExperimentConfig,
) -> dict:
    train_values = x_train.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_values = x_valid.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = train_values.median(axis=0, skipna=True).fillna(0.0)
    train_filled = train_values.fillna(medians)
    valid_filled = valid_values.fillna(medians)
    lower = train_filled.quantile(config.winsorize_lower, axis=0)
    upper = train_filled.quantile(config.winsorize_upper, axis=0)
    train_filled = train_filled.clip(lower=lower, upper=upper, axis=1)
    valid_filled = valid_filled.clip(lower=lower, upper=upper, axis=1)

    means = train_filled.mean(axis=0)
    stds = train_filled.std(axis=0, ddof=0).replace(0.0, np.nan)
    keep = stds.notna()
    kept_columns = train_filled.columns[keep].tolist()
    if not kept_columns:
        y_pred = np.full(len(x_valid), float(np.mean(y_train)), dtype=float)
        return {
            "predictions": y_pred,
            "alpha": np.nan,
            "columns": [],
            "coefficients": np.array([], dtype=float),
            "intercept": float(np.mean(y_train)),
        }

    train_scaled = ((train_filled[kept_columns] - means[kept_columns]) / stds[kept_columns]).to_numpy(dtype=float)
    valid_scaled = ((valid_filled[kept_columns] - means[kept_columns]) / stds[kept_columns]).to_numpy(dtype=float)
    cv_folds = min(config.inner_cv_folds, len(y_train))
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=config.random_seed) if cv_folds >= 2 else None
    model = RidgeCV(alphas=list(config.alphas), cv=cv, scoring="neg_mean_squared_error")
    model.fit(train_scaled, y_train)
    return {
        "predictions": model.predict(valid_scaled),
        "alpha": float(model.alpha_),
        "columns": kept_columns,
        "coefficients": model.coef_.astype(float),
        "intercept": float(model.intercept_),
    }


def with_predictions(base: pd.DataFrame, model_name: str, y_pred: np.ndarray) -> pd.DataFrame:
    out = base.copy()
    out["model"] = model_name
    out["y_pred"] = y_pred
    out["predicted_outperform"] = y_pred > 0
    out["actual_outperform"] = out["y_true"] > 0
    out["error"] = out["y_pred"] - out["y_true"]
    return out


def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    year: int,
    repetition: int,
    fold: int,
    *,
    alpha: float,
) -> dict:
    error = y_pred - y_true
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error * error)))
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (np.sum(error * error) / denominator)) if denominator > 0 else np.nan
    spearman = np.nan
    if np.nanstd(y_pred) > 1e-12 and np.nanstd(y_true) > 1e-12:
        spearman = float(pd.Series(y_true).corr(pd.Series(y_pred), method="spearman"))
    actual_positive = y_true > 0
    predicted_positive = y_pred > 0
    direction_accuracy = float(np.mean(actual_positive == predicted_positive))
    tp = int(np.sum(actual_positive & predicted_positive))
    tn = int(np.sum(~actual_positive & ~predicted_positive))
    fp = int(np.sum(~actual_positive & predicted_positive))
    fn = int(np.sum(actual_positive & ~predicted_positive))
    positive_recall = tp / (tp + fn) if (tp + fn) else np.nan
    negative_recall = tn / (tn + fp) if (tn + fp) else np.nan
    balanced_accuracy = float(np.nanmean([positive_recall, negative_recall]))
    precision_outperform = tp / (tp + fp) if (tp + fp) else np.nan
    recall_outperform = positive_recall
    decile = decile_spread(y_true, y_pred)
    return {
        "prediction_year": year,
        "repetition": repetition,
        "fold": fold,
        "model": model_name,
        "rows": len(y_true),
        "alpha": alpha,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "spearman": spearman,
        "directional_accuracy": direction_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_outperform": precision_outperform,
        "recall_outperform": recall_outperform,
        "top_decile_actual_mean": decile["top_decile_actual_mean"],
        "bottom_decile_actual_mean": decile["bottom_decile_actual_mean"],
        "top_bottom_spread": decile["top_bottom_spread"],
    }


def decile_spread(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).sort_values("y_pred")
    n = max(1, int(np.ceil(len(df) * 0.10)))
    bottom = df.head(n)["y_true"].mean()
    top = df.tail(n)["y_true"].mean()
    return {
        "top_decile_actual_mean": float(top),
        "bottom_decile_actual_mean": float(bottom),
        "top_bottom_spread": float(top - bottom),
    }


def coefficient_rows(fit: dict, model_name: str, year: int, repetition: int, fold: int) -> list[dict]:
    return [
        {
            "prediction_year": year,
            "repetition": repetition,
            "fold": fold,
            "model": model_name,
            "feature": feature,
            "standardized_coefficient": float(coef),
            "alpha": fit["alpha"],
        }
        for feature, coef in zip(fit["columns"], fit["coefficients"], strict=False)
    ]


def summarize_metrics_by_year(metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "mae",
        "rmse",
        "r2",
        "spearman",
        "directional_accuracy",
        "balanced_accuracy",
        "precision_outperform",
        "recall_outperform",
        "top_decile_actual_mean",
        "bottom_decile_actual_mean",
        "top_bottom_spread",
    ]
    return (
        metrics.groupby(["prediction_year", "model"], as_index=False)[metric_columns]
        .agg(["mean", "std"])
        .pipe(flatten_columns)
    )


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = ["_".join([str(part) for part in col if part]) for col in df.columns.to_flat_index()]
    return df.reset_index()


def summarize_coefficients_by_year(coefficients: pd.DataFrame) -> pd.DataFrame:
    if coefficients.empty:
        return pd.DataFrame()
    grouped = coefficients.groupby(["prediction_year", "model", "feature"], as_index=False)
    out = grouped["standardized_coefficient"].agg(
        mean_coefficient="mean",
        mean_abs_coefficient=lambda x: float(np.mean(np.abs(x))),
        sign_consistency=lambda x: float(max(np.mean(x > 0), np.mean(x < 0))),
        nonzero_share=lambda x: float(np.mean(np.abs(x) > 1e-12)),
    )
    return out.sort_values(["prediction_year", "model", "mean_abs_coefficient"], ascending=[True, True, False])


def summarize_features(coefficients: pd.DataFrame) -> pd.DataFrame:
    if coefficients.empty:
        return pd.DataFrame()
    grouped = coefficients.groupby(["model", "feature"], as_index=False)
    out = grouped["standardized_coefficient"].agg(
        mean_coefficient="mean",
        median_coefficient="median",
        mean_abs_coefficient=lambda x: float(np.mean(np.abs(x))),
        sign_consistency=lambda x: float(max(np.mean(x > 0), np.mean(x < 0))),
        nonzero_share=lambda x: float(np.mean(np.abs(x) > 1e-12)),
        fold_count="count",
    )
    return out.sort_values(["model", "mean_abs_coefficient"], ascending=[True, False])


def build_summary(
    config: RidgeExperimentConfig,
    df: pd.DataFrame,
    feature_columns: list[str],
    size_feature_columns: list[str],
    metrics: pd.DataFrame,
    feature_summary: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    overall = (
        metrics.groupby("model")[["mae", "rmse", "r2", "spearman", "directional_accuracy", "top_bottom_spread"]]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )
    top_features = (
        feature_summary[feature_summary["model"] == "ridge_full"]
        .head(15)[["feature", "mean_coefficient", "mean_abs_coefficient", "sign_consistency"]]
        .to_dict(orient="records")
        if not feature_summary.empty
        else []
    )
    return {
        "dataset_path": config.dataset_path,
        "split_path": config.split_path,
        "split_method": config.split_method,
        "target_column": config.target_column,
        "output_dir": config.output_dir,
        "rows": int(len(df)),
        "prediction_years": [int(x) for x in sorted(df["prediction_year"].unique())],
        "feature_count_full": len(feature_columns),
        "feature_count_size_only": len(size_feature_columns),
        "size_features": size_feature_columns,
        "models": ["zero_baseline", "train_mean_baseline", "ridge_size_only", "ridge_full"],
        "overall_metrics_mean": overall,
        "top_ridge_full_features_by_abs_standardized_coefficient": top_features,
        "outputs": {name: str(path) for name, path in paths.items()},
    }
