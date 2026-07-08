from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame


@dataclass(frozen=True)
class RandomValidationBalancedTrainingConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_22_random_validation_balanced_training"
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
    min_group_size: int = 40
    min_sample_weight: float = 0.20
    max_sample_weight: float = 8.0


def run_random_validation_balanced_training(
    config: RandomValidationBalancedTrainingConfig = RandomValidationBalancedTrainingConfig(),
) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0

    temporal_config = TemporalExperimentConfig(
        dataset_path=config.dataset_path,
        output_dir=config.output_dir,
        target_column=config.target_column,
        min_train_years=config.min_train_years,
        rolling_windows=(),
        random_seed=config.random_seed,
        winsorize_lower=config.winsorize_lower,
        winsorize_upper=config.winsorize_upper,
        hgb_max_iter=config.hgb_max_iter,
    )

    years = [int(year) for year in sorted(df["prediction_year"].unique())]
    test_years = [
        year
        for year in years
        if config.start_test_year <= year <= config.end_test_year
        and len([prior for prior in years if prior < year]) >= config.min_train_years
    ]
    if not test_years:
        raise ValueError("No eligible test years.")

    cv_predictions = []
    holdout_predictions = []
    cv_metrics = []
    holdout_metrics = []
    sampling_rows = []
    for test_year in test_years:
        print(f"running Exp22 test year {test_year}", flush=True)
        result = run_one_year(df, test_year, config, temporal_config)
        cv_predictions.append(result["cv_predictions"])
        holdout_predictions.append(result["holdout_predictions"])
        cv_metrics.extend(result["cv_metrics"])
        holdout_metrics.append(result["holdout_metrics"])
        sampling_rows.extend(result["sampling_rows"])

    cv_predictions_df = pd.concat(cv_predictions, ignore_index=True)
    holdout_predictions_df = pd.concat(holdout_predictions, ignore_index=True)
    cv_metrics_df = pd.DataFrame(cv_metrics)
    holdout_metrics_df = pd.DataFrame(holdout_metrics)
    sampling_df = pd.DataFrame(sampling_rows)
    cv_confidence = summarize_confidence_slices(cv_predictions_df, by=["model", "walk_forward_test_year"])
    holdout_confidence = summarize_confidence_slices(holdout_predictions_df, by=["model", "walk_forward_test_year"])
    cv_metrics_by_year = summarize_group_metrics(cv_predictions_df, ["model", "walk_forward_test_year"])
    holdout_metrics_by_year = summarize_group_metrics(holdout_predictions_df, ["model", "walk_forward_test_year"])
    comparison = compare_confidence(cv_confidence, holdout_confidence)

    paths = {
        "cv_predictions": output_dir / "cv_predictions.csv",
        "holdout_predictions": output_dir / "holdout_predictions.csv",
        "cv_metrics_by_fold": output_dir / "cv_metrics_by_fold.csv",
        "holdout_metrics_by_year": output_dir / "holdout_metrics_by_year.csv",
        "cv_metrics_by_year": output_dir / "cv_metrics_by_year.csv",
        "cv_confidence_slices": output_dir / "cv_confidence_slices.csv",
        "holdout_confidence_slices": output_dir / "holdout_confidence_slices.csv",
        "cv_vs_holdout_confidence": output_dir / "cv_vs_holdout_confidence.csv",
        "sampling_diagnostics": output_dir / "sampling_diagnostics.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    cv_predictions_df.to_csv(paths["cv_predictions"], index=False)
    holdout_predictions_df.to_csv(paths["holdout_predictions"], index=False)
    cv_metrics_df.to_csv(paths["cv_metrics_by_fold"], index=False)
    holdout_metrics_df.to_csv(paths["holdout_metrics_by_year"], index=False)
    cv_metrics_by_year.to_csv(paths["cv_metrics_by_year"], index=False)
    holdout_metrics_by_year.to_csv(paths["holdout_metrics_by_year"], index=False)
    cv_confidence.to_csv(paths["cv_confidence_slices"], index=False)
    holdout_confidence.to_csv(paths["holdout_confidence_slices"], index=False)
    comparison.to_csv(paths["cv_vs_holdout_confidence"], index=False)
    sampling_df.to_csv(paths["sampling_diagnostics"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = build_summary(config, comparison, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def run_one_year(
    df: pd.DataFrame,
    test_year: int,
    config: RandomValidationBalancedTrainingConfig,
    temporal_config: TemporalExperimentConfig,
) -> dict:
    pool_idx = np.flatnonzero((df["prediction_year"] < test_year).to_numpy())
    holdout_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
    feature_frame, feature_columns, _ = build_temporal_feature_frame(df, pool_idx, temporal_config)
    pool_df = df.iloc[pool_idx].copy().reset_index(drop=False).rename(columns={"index": "row_index"})

    cv_predictions = []
    cv_metrics = []
    sampling_rows = []
    for repetition in range(config.repetitions):
        splitter = KFold(
            n_splits=config.k_folds,
            shuffle=True,
            random_state=config.random_seed + test_year * 100 + repetition,
        )
        for fold, (train_pos, valid_pos) in enumerate(splitter.split(np.zeros(len(pool_df)))):
            raw_train_idx = pool_df.iloc[train_pos]["row_index"].to_numpy(dtype=int)
            valid_idx = pool_df.iloc[valid_pos]["row_index"].to_numpy(dtype=int)
            sample_weight, diag = balanced_training_weights(df, raw_train_idx, config)
            fit = fit_hgb(
                df=df,
                feature_frame=feature_frame,
                feature_columns=feature_columns,
                train_idx=raw_train_idx,
                valid_idx=valid_idx,
                sample_weight=sample_weight,
                test_year=test_year,
                repetition=repetition,
                fold=fold,
                prediction_kind="random_validation_cv",
                config=config,
            )
            cv_predictions.append(fit["predictions"])
            cv_metrics.append(fit["metrics"])
            sampling_rows.append({"walk_forward_test_year": test_year, "repetition": repetition, "fold": fold, **diag})

    sample_weight, diag = balanced_training_weights(df, pool_idx, config)
    holdout = fit_hgb(
        df=df,
        feature_frame=feature_frame,
        feature_columns=feature_columns,
        train_idx=pool_idx,
        valid_idx=holdout_idx,
        sample_weight=sample_weight,
        test_year=test_year,
        repetition=0,
        fold=test_year,
        prediction_kind="future_holdout",
        config=config,
    )
    sampling_rows.append({"walk_forward_test_year": test_year, "repetition": 0, "fold": test_year, **diag})
    return {
        "cv_predictions": pd.concat(cv_predictions, ignore_index=True),
        "holdout_predictions": holdout["predictions"],
        "cv_metrics": cv_metrics,
        "holdout_metrics": holdout["metrics"],
        "sampling_rows": sampling_rows,
    }


def balanced_training_weights(
    df: pd.DataFrame,
    idx: np.ndarray,
    config: RandomValidationBalancedTrainingConfig,
) -> tuple[np.ndarray, dict]:
    train = df.iloc[idx].copy()
    group = profile_group(train)
    counts = group.value_counts()
    common = counts[counts >= config.min_group_size]
    if common.empty:
        weights = np.ones(len(idx), dtype=float)
        return weights, {
            "raw_train_rows": int(len(idx)),
            "weighted_train_rows": int(len(idx)),
            "balance_group_count": 0,
            "sample_weight_min": 1.0,
            "sample_weight_median": 1.0,
            "sample_weight_mean": 1.0,
            "sample_weight_max": 1.0,
        }
    raw_weights = 1.0 / group.map(counts).to_numpy(dtype=float)
    weights = raw_weights / np.mean(raw_weights)
    weights = np.clip(weights, config.min_sample_weight, config.max_sample_weight)
    weights = weights / np.mean(weights)
    return weights, {
        "raw_train_rows": int(len(idx)),
        "weighted_train_rows": int(len(idx)),
        "balance_group_count": int(len(common)),
        "sample_weight_min": float(np.min(weights)),
        "sample_weight_median": float(np.median(weights)),
        "sample_weight_mean": float(np.mean(weights)),
        "sample_weight_max": float(np.max(weights)),
        "largest_raw_group_count": int(counts.max()),
        "median_raw_group_count": float(counts.median()),
    }


def profile_group(df: pd.DataFrame) -> pd.Series:
    industry = df["industry_id"].fillna("missing").astype(str)
    outcome = "y" + df["actual_outperform"].astype(int).astype(str)
    return industry + "|" + outcome


def fit_hgb(
    *,
    df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    sample_weight: np.ndarray,
    test_year: int,
    repetition: int,
    fold: int,
    prediction_kind: str,
    config: RandomValidationBalancedTrainingConfig,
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
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=config.hgb_max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + test_year * 1000 + repetition * 10 + fold,
    )
    model.fit(train_tree, y_train, sample_weight=sample_weight)
    probability = model.predict_proba(valid_tree)[:, 1]
    predictions = prediction_frame(base, "hgb_random_validation_balanced_training", y_valid, probability)
    metrics = score_classification(
        y_valid,
        probability,
        probability >= 0.5,
        "hgb_random_validation_balanced_training",
        year=int(test_year),
        repetition=repetition,
        fold=fold,
    )
    metrics["walk_forward_test_year"] = int(test_year)
    metrics["prediction_kind"] = prediction_kind
    metrics["train_rows"] = int(len(train_df))
    return {"predictions": predictions, "metrics": metrics}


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
    out["holdout_minus_cv_actual_outperform_rate"] = out["holdout_actual_outperform_rate"] - out["cv_actual_outperform_rate"]
    out["holdout_minus_cv_mean_predicted_probability"] = (
        out["holdout_mean_predicted_probability"] - out["cv_mean_predicted_probability"]
    )
    return out.sort_values(["model", "walk_forward_test_year", "slice"]).reset_index(drop=True)


def build_summary(config: RandomValidationBalancedTrainingConfig, comparison: pd.DataFrame, paths: dict[str, Path]) -> dict:
    top10 = comparison[comparison["slice"].eq("top_10pct_predicted_probability")].copy()
    return {
        "experiment": "experiment_22_random_validation_balanced_training",
        "design": (
            "Exp7 architecture with random validation folds, while each training fold keeps every row and uses "
            "industry/outcome-balanced sample weights. Validation is deliberately not stratified to mirror training proportions."
        ),
        "config": asdict(config),
        "top10_cv_vs_holdout": top10.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
