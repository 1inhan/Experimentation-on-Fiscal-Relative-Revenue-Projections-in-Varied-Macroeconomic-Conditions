from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .model_sequence import preprocess_features
from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame, build_temporal_splits


@dataclass(frozen=True)
class HgbRegularizationConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_18_hgb_regularization_grid"
    export_dir: str = "export"
    target_column: str = TARGET
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_train_years: int = 3
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99


MODEL_SPECS = [
    {
        "model": "hgb_exp7_like",
        "learning_rate": 0.05,
        "max_iter": 220,
        "max_leaf_nodes": 31,
        "l2_regularization": 0.1,
        "min_samples_leaf": 20,
    },
    {
        "model": "hgb_moderately_regularized",
        "learning_rate": 0.035,
        "max_iter": 260,
        "max_leaf_nodes": 15,
        "l2_regularization": 1.0,
        "min_samples_leaf": 35,
    },
    {
        "model": "hgb_strongly_regularized",
        "learning_rate": 0.025,
        "max_iter": 320,
        "max_leaf_nodes": 7,
        "l2_regularization": 5.0,
        "min_samples_leaf": 60,
    },
]


def run_hgb_regularization_experiment(config: HgbRegularizationConfig = HgbRegularizationConfig()) -> dict:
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
    splits = [
        split
        for split in build_temporal_splits(df, temporal_config)
        if split["method"] == "expanding_window"
        and config.start_test_year <= int(split["test_year"]) <= config.end_test_year
    ]
    predictions = []
    for split in splits:
        predictions.append(fit_split(df, split, config, temporal_config))

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_by_model = summarize_group_metrics(predictions_df, ["model"])
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "prediction_year"])
    confidence = summarize_confidence_slices(predictions_df, by=["model"])
    confidence_by_year = summarize_confidence_slices(predictions_df, by=["model", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "model_specs": output_dir / "model_specs.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    confidence.to_csv(paths["confidence_slices"], index=False)
    confidence_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    paths["model_specs"].write_text(json.dumps(MODEL_SPECS, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, metrics_by_model, confidence, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def fit_split(
    df: pd.DataFrame,
    split: dict,
    config: HgbRegularizationConfig,
    temporal_config: TemporalExperimentConfig,
) -> pd.DataFrame:
    train_idx = np.flatnonzero(df["prediction_year"].isin(split["train_years"]).to_numpy())
    valid_idx = np.flatnonzero((df["prediction_year"] == split["test_year"]).to_numpy())
    feature_frame, feature_columns, _ = build_temporal_feature_frame(df, train_idx, temporal_config)

    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    train_tree, valid_tree, _ = preprocess_features(x_train, x_valid, temporal_config, scale=False)
    y_train = df.iloc[train_idx]["actual_outperform"].to_numpy(dtype=bool)
    y_valid = df.iloc[valid_idx]["actual_outperform"].to_numpy(dtype=bool)
    base = df.iloc[valid_idx][
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = df.iloc[valid_idx][config.target_column].to_numpy(dtype=float)
    base["method"] = "expanding_window_regularization_grid"
    base["train_start_year"] = split["train_start_year"]
    base["train_end_year"] = split["train_end_year"]
    base["train_year_count"] = split["train_year_count"]
    base["repetition"] = 0
    base["fold"] = int(split["test_year"])

    frames = []
    for spec in MODEL_SPECS:
        model = HistGradientBoostingClassifier(
            learning_rate=spec["learning_rate"],
            max_iter=spec["max_iter"],
            max_leaf_nodes=spec["max_leaf_nodes"],
            l2_regularization=spec["l2_regularization"],
            min_samples_leaf=spec["min_samples_leaf"],
            early_stopping=True,
            random_state=config.random_seed + int(split["test_year"]) * 101 + int(spec["max_leaf_nodes"]),
        )
        model.fit(train_tree, y_train)
        probability = model.predict_proba(valid_tree)[:, 1]
        frames.append(prediction_frame(base, spec["model"], y_valid, probability))
    return pd.concat(frames, ignore_index=True)


def build_summary(
    config: HgbRegularizationConfig,
    metrics_by_model: pd.DataFrame,
    confidence: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    top10 = confidence[confidence["slice"] == "top_10pct_predicted_probability"].copy()
    return {
        "experiment": "experiment_18_hgb_regularization_grid",
        "design": "Exp7-style expanding walk-forward HGB retrained with stronger regularization settings.",
        "config": asdict(config),
        "models_by_top10_precision": top10.sort_values("actual_outperform_rate", ascending=False).to_dict(orient="records"),
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_18_hgb_regularization_grid"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp18_{path.name}")
