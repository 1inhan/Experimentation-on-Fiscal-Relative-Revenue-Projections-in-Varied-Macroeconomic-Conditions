from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import (
    classification_metrics_from_frame,
    prediction_frame,
    summarize_confidence_slices,
    summarize_group_metrics,
)
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame, build_temporal_splits


@dataclass(frozen=True)
class TemporalModelZooConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_6_temporal_model_zoo"
    target_column: str = TARGET
    temporal_method: str = "expanding_window"
    min_train_years: int = 3
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99


def run_temporal_model_zoo(config: TemporalModelZooConfig = TemporalModelZooConfig()) -> dict:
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
    )
    splits = [split for split in build_temporal_splits(df, temporal_config) if split["method"] == config.temporal_method]
    if not splits:
        raise ValueError(f"No temporal splits found for method={config.temporal_method!r}")

    predictions = []
    metrics = []
    feature_metadata = []
    for split in splits:
        result = fit_model_zoo_split(df, split, config)
        predictions.append(result["predictions"])
        metrics.extend(result["metrics"])
        feature_metadata.append(result["feature_metadata"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_df = pd.DataFrame(metrics)
    metrics_by_model = summarize_group_metrics(predictions_df, ["model", "method"])
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "method", "prediction_year"])
    metrics_by_industry = summarize_group_metrics(predictions_df, ["model", "method", "industry_id"])
    confidence_slices = summarize_confidence_slices(predictions_df, by=["model", "method"])
    confidence_slices_by_year = summarize_confidence_slices(predictions_df, by=["model", "method", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "metrics_by_split": output_dir / "metrics_by_split.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "metrics_by_industry": output_dir / "metrics_by_industry.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "feature_metadata_by_split": output_dir / "feature_metadata_by_split.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_df.to_csv(paths["metrics_by_split"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    metrics_by_industry.to_csv(paths["metrics_by_industry"], index=False)
    confidence_slices.to_csv(paths["confidence_slices"], index=False)
    confidence_slices_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    paths["feature_metadata_by_split"].write_text(json.dumps(feature_metadata, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, df, splits, metrics_by_model, confidence_slices, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def fit_model_zoo_split(df: pd.DataFrame, split: dict, config: TemporalModelZooConfig) -> dict:
    train_mask = df["prediction_year"].isin(split["train_years"])
    valid_mask = df["prediction_year"] == split["test_year"]
    train_idx = np.flatnonzero(train_mask.to_numpy())
    valid_idx = np.flatnonzero(valid_mask.to_numpy())
    temporal_config = TemporalExperimentConfig(
        dataset_path=config.dataset_path,
        output_dir=config.output_dir,
        target_column=config.target_column,
        min_train_years=config.min_train_years,
        rolling_windows=(),
        random_seed=config.random_seed,
        winsorize_lower=config.winsorize_lower,
        winsorize_upper=config.winsorize_upper,
    )
    feature_frame, feature_columns, metadata = build_temporal_feature_frame(df, train_idx, temporal_config)

    train_df = df.iloc[train_idx].copy()
    valid_df = df.iloc[valid_idx].copy()
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    y_train = train_df["actual_outperform"].to_numpy(dtype=bool)
    y_valid = valid_df["actual_outperform"].to_numpy(dtype=bool)

    train_linear, valid_linear, _ = preprocess_features(x_train, x_valid, temporal_config, scale=True)
    train_tree, valid_tree, _ = preprocess_features(x_train, x_valid, temporal_config, scale=False)

    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["method"] = split["method"]
    base["train_start_year"] = split["train_start_year"]
    base["train_end_year"] = split["train_end_year"]
    base["train_year_count"] = split["train_year_count"]
    base["repetition"] = 0
    base["fold"] = int(split["test_year"])
    regime_cols = [column for column in feature_frame.columns if column.startswith("regime_")]
    for column in regime_cols:
        base[column] = feature_frame.iloc[valid_idx][column].to_numpy(dtype=float)

    model_specs = build_model_specs(config, split)
    prediction_frames = []
    metrics = []
    probabilities = {}
    for model_name, model, matrix_name in model_specs:
        x_fit = train_linear if matrix_name == "linear" else train_tree
        x_score = valid_linear if matrix_name == "linear" else valid_tree
        model.fit(x_fit, y_train)
        probability = model.predict_proba(x_score)[:, 1]
        probabilities[model_name] = probability
        prediction_frames.append(prediction_frame(base, model_name, y_valid, probability))
        metrics.append(metric_row(y_valid, probability, model_name, split))

    ensemble_members = [
        name
        for name in [
            "hgb_default",
            "hgb_conservative",
            "extra_trees",
            "random_forest",
            "mlp_neural_net",
            "logistic_l2",
        ]
        if name in probabilities
    ]
    if len(ensemble_members) >= 2:
        ensemble_probability = np.mean([probabilities[name] for name in ensemble_members], axis=0)
        prediction_frames.append(prediction_frame(base, "average_probability_ensemble", y_valid, ensemble_probability))
        metrics.append(metric_row(y_valid, ensemble_probability, "average_probability_ensemble", split))

    metadata = {
        "method": split["method"],
        "test_year": int(split["test_year"]),
        "train_start_year": int(split["train_start_year"]),
        "train_end_year": int(split["train_end_year"]),
        **metadata,
    }
    return {
        "predictions": pd.concat(prediction_frames, ignore_index=True),
        "metrics": metrics,
        "feature_metadata": metadata,
    }


def build_model_specs(config: TemporalModelZooConfig, split: dict) -> list[tuple[str, object, str]]:
    seed = config.random_seed + int(split["test_year"]) * 31 + int(split["train_year_count"])
    return [
        (
            "logistic_l2",
            LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=5_000, random_state=seed),
            "linear",
        ),
        (
            "hgb_default",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=31,
                l2_regularization=0.1,
                early_stopping=True,
                random_state=seed,
            ),
            "tree",
        ),
        (
            "hgb_conservative",
            HistGradientBoostingClassifier(
                learning_rate=0.03,
                max_iter=500,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                early_stopping=True,
                random_state=seed + 1,
            ),
            "tree",
        ),
        (
            "extra_trees",
            ExtraTreesClassifier(
                n_estimators=350,
                max_features="sqrt",
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed + 2,
            ),
            "tree",
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=350,
                max_features="sqrt",
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed + 3,
            ),
            "tree",
        ),
        (
            "mlp_neural_net",
            MLPClassifier(
                hidden_layer_sizes=(96, 32),
                alpha=0.01,
                batch_size=512,
                learning_rate_init=0.001,
                early_stopping=True,
                validation_fraction=0.15,
                max_iter=250,
                random_state=seed + 4,
            ),
            "linear",
        ),
    ]


def metric_row(y_valid: np.ndarray, probability: np.ndarray, model_name: str, split: dict) -> dict:
    row = score_classification(
        y_valid,
        probability,
        probability >= 0.5,
        model_name,
        year=int(split["test_year"]),
        repetition=0,
        fold=int(split["test_year"]),
    )
    row["method"] = split["method"]
    row["test_year"] = int(split["test_year"])
    row["train_start_year"] = int(split["train_start_year"])
    row["train_end_year"] = int(split["train_end_year"])
    row["train_year_count"] = int(split["train_year_count"])
    return row


def build_summary(
    config: TemporalModelZooConfig,
    df: pd.DataFrame,
    splits: list[dict],
    metrics_by_model: pd.DataFrame,
    confidence_slices: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    metric_cols = ["accuracy", "balanced_accuracy", "precision_outperform", "recall_outperform", "auc"]
    model_rows = metrics_by_model[["model", "method", *metric_cols]].sort_values("auc", ascending=False)
    top10 = confidence_slices[confidence_slices["slice"] == "top_10pct_predicted_probability"].sort_values(
        "actual_outperform_rate", ascending=False
    )
    return {
        "experiment": "experiment_6_temporal_model_zoo",
        "dataset_path": config.dataset_path,
        "target_column": config.target_column,
        "output_dir": config.output_dir,
        "temporal_method": config.temporal_method,
        "rows": int(len(df)),
        "unique_ciks": int(df["cik"].nunique()),
        "prediction_years": [int(x) for x in sorted(df["prediction_year"].unique())],
        "split_count": len(splits),
        "model_metrics": model_rows.to_dict(orient="records"),
        "top10_confidence_slices": top10.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
