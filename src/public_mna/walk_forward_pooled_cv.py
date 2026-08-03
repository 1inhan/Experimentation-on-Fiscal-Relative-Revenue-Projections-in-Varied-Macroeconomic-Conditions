from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import (
    build_strata,
    classification_metrics_from_frame,
    prediction_frame,
    summarize_confidence_slices,
)
from .ridge_experiment import TARGET
from .temporal_experiment import build_temporal_feature_frame


@dataclass(frozen=True)
class WalkForwardPooledCVConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_7_walk_forward_pooled_cv"
    target_column: str = TARGET
    start_test_year: int = 2021
    end_test_year: int = 2024
    k_folds: int = 5
    repetitions: int = 3
    min_train_years: int = 3
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    hgb_max_iter: int = 300
    exclude_peer_group_size_feature: bool = False


def run_walk_forward_pooled_cv(config: WalkForwardPooledCVConfig = WalkForwardPooledCVConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0

    years = [int(year) for year in sorted(df["prediction_year"].unique())]
    test_years = [
        year
        for year in years
        if config.start_test_year <= year <= config.end_test_year
        and len([prior for prior in years if prior < year]) >= config.min_train_years
    ]
    if not test_years:
        raise ValueError("No eligible test years for walk-forward pooled CV.")

    cv_predictions = []
    holdout_predictions = []
    cv_metrics = []
    holdout_metrics = []
    split_rows = []
    feature_metadata = []

    for test_year in test_years:
        result = run_one_test_year(df, test_year, config)
        cv_predictions.append(result["cv_predictions"])
        holdout_predictions.append(result["holdout_predictions"])
        cv_metrics.extend(result["cv_metrics"])
        holdout_metrics.append(result["holdout_metrics"])
        split_rows.extend(result["split_rows"])
        feature_metadata.append(result["feature_metadata"])

    cv_predictions_df = pd.concat(cv_predictions, ignore_index=True)
    holdout_predictions_df = pd.concat(holdout_predictions, ignore_index=True)
    cv_metrics_df = pd.DataFrame(cv_metrics)
    holdout_metrics_df = pd.DataFrame(holdout_metrics)
    comparison_df = compare_cv_to_holdout(cv_metrics_df, holdout_metrics_df)
    cv_confidence = summarize_confidence_slices(cv_predictions_df, by=["model", "walk_forward_test_year"])
    holdout_confidence = summarize_confidence_slices(holdout_predictions_df, by=["model", "walk_forward_test_year"])
    confidence_comparison = compare_confidence(cv_confidence, holdout_confidence)

    paths = {
        "cv_predictions": output_dir / "cv_predictions.csv",
        "holdout_predictions": output_dir / "holdout_predictions.csv",
        "cv_metrics_by_fold": output_dir / "cv_metrics_by_fold.csv",
        "holdout_metrics_by_year": output_dir / "holdout_metrics_by_year.csv",
        "cv_vs_holdout_metrics": output_dir / "cv_vs_holdout_metrics.csv",
        "cv_confidence_slices": output_dir / "cv_confidence_slices.csv",
        "holdout_confidence_slices": output_dir / "holdout_confidence_slices.csv",
        "cv_vs_holdout_confidence": output_dir / "cv_vs_holdout_confidence.csv",
        "walk_forward_splits": output_dir / "walk_forward_splits.csv",
        "feature_metadata_by_test_year": output_dir / "feature_metadata_by_test_year.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    cv_predictions_df.to_csv(paths["cv_predictions"], index=False)
    holdout_predictions_df.to_csv(paths["holdout_predictions"], index=False)
    cv_metrics_df.to_csv(paths["cv_metrics_by_fold"], index=False)
    holdout_metrics_df.to_csv(paths["holdout_metrics_by_year"], index=False)
    comparison_df.to_csv(paths["cv_vs_holdout_metrics"], index=False)
    cv_confidence.to_csv(paths["cv_confidence_slices"], index=False)
    holdout_confidence.to_csv(paths["holdout_confidence_slices"], index=False)
    confidence_comparison.to_csv(paths["cv_vs_holdout_confidence"], index=False)
    pd.DataFrame(split_rows).to_csv(paths["walk_forward_splits"], index=False)
    paths["feature_metadata_by_test_year"].write_text(json.dumps(feature_metadata, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, df, test_years, comparison_df, confidence_comparison, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def run_one_test_year(df: pd.DataFrame, test_year: int, config: WalkForwardPooledCVConfig) -> dict:
    historical_mask = df["prediction_year"] < test_year
    holdout_mask = df["prediction_year"] == test_year
    train_pool_idx = np.flatnonzero(historical_mask.to_numpy())
    holdout_idx = np.flatnonzero(holdout_mask.to_numpy())

    feature_frame, feature_columns, metadata = build_temporal_feature_frame(df, train_pool_idx, config)
    if config.exclude_peer_group_size_feature:
        excluded = [column for column in feature_columns if "peer_group_size" in column]
        feature_columns = [column for column in feature_columns if column not in excluded]
        metadata["excluded_peer_group_size_features"] = excluded
        metadata["excluded_peer_group_size_feature_count"] = len(excluded)
    pool_df = df.iloc[train_pool_idx].copy().reset_index(drop=False).rename(columns={"index": "row_index"})
    y_pool = pool_df["actual_outperform"].astype(int).to_numpy()
    strata = build_strata(pool_df, y_pool, config.k_folds)

    cv_predictions = []
    cv_metrics = []
    split_rows = []
    for repetition in range(config.repetitions):
        splitter = StratifiedKFold(
            n_splits=config.k_folds,
            shuffle=True,
            random_state=config.random_seed + test_year * 100 + repetition,
        )
        for fold, (pool_train_pos, pool_valid_pos) in enumerate(splitter.split(np.zeros(len(pool_df)), strata)):
            train_idx = pool_df.iloc[pool_train_pos]["row_index"].to_numpy(dtype=int)
            valid_idx = pool_df.iloc[pool_valid_pos]["row_index"].to_numpy(dtype=int)
            fold_result = fit_hgb(
                df=df,
                feature_frame=feature_frame,
                feature_columns=feature_columns,
                train_idx=train_idx,
                valid_idx=valid_idx,
                test_year=test_year,
                repetition=repetition,
                fold=fold,
                prediction_kind="historical_cv",
                config=config,
            )
            cv_predictions.append(fold_result["predictions"])
            cv_metrics.append(fold_result["metrics"])
            split_rows.append(
                {
                    "walk_forward_test_year": test_year,
                    "repetition": repetition,
                    "fold": fold,
                    "historical_train_years": sorted(int(y) for y in df.iloc[train_idx]["prediction_year"].unique()),
                    "cv_validation_years": sorted(int(y) for y in df.iloc[valid_idx]["prediction_year"].unique()),
                    "train_rows": int(len(train_idx)),
                    "validation_rows": int(len(valid_idx)),
                    "holdout_rows": int(len(holdout_idx)),
                }
            )

    holdout_result = fit_hgb(
        df=df,
        feature_frame=feature_frame,
        feature_columns=feature_columns,
        train_idx=train_pool_idx,
        valid_idx=holdout_idx,
        test_year=test_year,
        repetition=0,
        fold=test_year,
        prediction_kind="future_holdout",
        config=config,
    )
    metadata = {
        "walk_forward_test_year": int(test_year),
        "historical_train_start_year": int(df.iloc[train_pool_idx]["prediction_year"].min()),
        "historical_train_end_year": int(df.iloc[train_pool_idx]["prediction_year"].max()),
        "historical_train_rows": int(len(train_pool_idx)),
        "holdout_rows": int(len(holdout_idx)),
        **metadata,
    }
    return {
        "cv_predictions": pd.concat(cv_predictions, ignore_index=True),
        "holdout_predictions": holdout_result["predictions"],
        "cv_metrics": cv_metrics,
        "holdout_metrics": holdout_result["metrics"],
        "split_rows": split_rows,
        "feature_metadata": metadata,
    }


def fit_hgb(
    *,
    df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    test_year: int,
    repetition: int,
    fold: int,
    prediction_kind: str,
    config: WalkForwardPooledCVConfig,
) -> dict:
    train_df = df.iloc[train_idx].copy()
    valid_df = df.iloc[valid_idx].copy()
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    y_train = train_df["actual_outperform"].to_numpy(dtype=bool)
    y_valid = valid_df["actual_outperform"].to_numpy(dtype=bool)
    train_tree, valid_tree, _ = preprocess_features(x_train, x_valid, config, scale=False)
    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["walk_forward_test_year"] = int(test_year)
    base["prediction_kind"] = prediction_kind
    base["repetition"] = repetition
    base["fold"] = fold
    for column in [c for c in feature_frame.columns if c.startswith("regime_")]:
        base[column] = feature_frame.iloc[valid_idx][column].to_numpy(dtype=float)

    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=config.hgb_max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + test_year * 1000 + repetition * 10 + fold,
    )
    model.fit(train_tree, y_train)
    probability = model.predict_proba(valid_tree)[:, 1]
    predictions = prediction_frame(base, "hgb_walk_forward_pooled_cv", y_valid, probability)
    metrics = score_classification(
        y_valid,
        probability,
        probability >= 0.5,
        "hgb_walk_forward_pooled_cv",
        year=int(test_year),
        repetition=repetition,
        fold=fold,
    )
    metrics["walk_forward_test_year"] = int(test_year)
    metrics["prediction_kind"] = prediction_kind
    metrics["historical_train_start_year"] = int(train_df["prediction_year"].min())
    metrics["historical_train_end_year"] = int(train_df["prediction_year"].max())
    metrics["train_rows"] = int(len(train_df))
    return {"predictions": predictions, "metrics": metrics}


def compare_cv_to_holdout(cv_metrics: pd.DataFrame, holdout_metrics: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["accuracy", "balanced_accuracy", "precision_outperform", "recall_outperform", "auc"]
    cv = (
        cv_metrics.groupby(["model", "walk_forward_test_year"], as_index=False)[metric_cols]
        .mean()
        .rename(columns={col: f"cv_mean_{col}" for col in metric_cols})
    )
    holdout = holdout_metrics[["model", "walk_forward_test_year", *metric_cols]].rename(
        columns={col: f"holdout_{col}" for col in metric_cols}
    )
    out = cv.merge(holdout, on=["model", "walk_forward_test_year"], how="inner")
    for col in metric_cols:
        out[f"holdout_minus_cv_{col}"] = out[f"holdout_{col}"] - out[f"cv_mean_{col}"]
    return out.sort_values(["model", "walk_forward_test_year"]).reset_index(drop=True)


def compare_confidence(cv_confidence: pd.DataFrame, holdout_confidence: pd.DataFrame) -> pd.DataFrame:
    cols = ["model", "walk_forward_test_year", "slice"]
    cv = cv_confidence[cols + ["actual_outperform_rate", "mean_predicted_probability"]].rename(
        columns={
            "actual_outperform_rate": "cv_actual_outperform_rate",
            "mean_predicted_probability": "cv_mean_predicted_probability",
        }
    )
    holdout = holdout_confidence[cols + ["actual_outperform_rate", "mean_predicted_probability"]].rename(
        columns={
            "actual_outperform_rate": "holdout_actual_outperform_rate",
            "mean_predicted_probability": "holdout_mean_predicted_probability",
        }
    )
    out = cv.merge(holdout, on=cols, how="inner")
    out["holdout_minus_cv_actual_outperform_rate"] = (
        out["holdout_actual_outperform_rate"] - out["cv_actual_outperform_rate"]
    )
    out["holdout_minus_cv_mean_predicted_probability"] = (
        out["holdout_mean_predicted_probability"] - out["cv_mean_predicted_probability"]
    )
    return out.sort_values(cols).reset_index(drop=True)


def build_summary(
    config: WalkForwardPooledCVConfig,
    df: pd.DataFrame,
    test_years: list[int],
    comparison: pd.DataFrame,
    confidence_comparison: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    metric_cols = ["accuracy", "balanced_accuracy", "precision_outperform", "recall_outperform", "auc"]
    overall = {}
    for col in metric_cols:
        overall[f"mean_cv_{col}"] = float(comparison[f"cv_mean_{col}"].mean())
        overall[f"mean_holdout_{col}"] = float(comparison[f"holdout_{col}"].mean())
        overall[f"mean_holdout_minus_cv_{col}"] = float(comparison[f"holdout_minus_cv_{col}"].mean())
    top10 = confidence_comparison[confidence_comparison["slice"] == "top_10pct_predicted_probability"]
    return {
        "experiment": "experiment_7_walk_forward_pooled_cv",
        "dataset_path": config.dataset_path,
        "target_column": config.target_column,
        "output_dir": config.output_dir,
        "rows": int(len(df)),
        "unique_ciks": int(df["cik"].nunique()),
        "test_years": test_years,
        "design": {
            "historical_pool": "all prediction_year rows before the holdout test year",
            "inner_validation": "pooled repeated stratified k-fold CV inside historical pool",
            "final_test": "refit HGB on full historical pool and test next prediction year",
            "unit": "company-year rows treated as independent observations",
            "k_folds": config.k_folds,
            "repetitions": config.repetitions,
        },
        "overall_cv_vs_holdout": overall,
        "yearly_cv_vs_holdout": comparison.to_dict(orient="records"),
        "top10_confidence_cv_vs_holdout": top10.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
