from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame, build_temporal_splits


@dataclass(frozen=True)
class TransferGapConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_12_transfer_gap_weighting"
    target_column: str = TARGET
    start_test_year: int = 2021
    end_test_year: int = 2024
    min_train_years: int = 3
    half_lives: tuple[float, ...] = (2.0, 3.0, 5.0, 8.0)
    inner_validation_years: int = 3
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    hgb_max_iter: int = 300
    selection_metric: str = "top10_precision"


def run_transfer_gap_experiment(config: TransferGapConfig = TransferGapConfig()) -> dict:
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
    splits = [
        split
        for split in build_temporal_splits(df, temporal_config)
        if split["method"] == "expanding_window"
        and config.start_test_year <= int(split["test_year"]) <= config.end_test_year
    ]
    predictions = []
    metrics = []
    selection_rows = []
    diagnostics = []
    for split in splits:
        result = fit_transfer_gap_split(df, split, config, temporal_config)
        predictions.append(result["predictions"])
        metrics.extend(result["metrics"])
        selection_rows.append(result["selection"])
        diagnostics.extend(result["diagnostics"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_by_split = pd.DataFrame(metrics)
    selection_df = pd.DataFrame(selection_rows)
    diagnostics_df = pd.DataFrame(diagnostics)
    metrics_by_model = summarize_group_metrics(predictions_df, ["model", "method"])
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "method", "prediction_year"])
    confidence = summarize_confidence_slices(predictions_df, by=["model", "method"])
    confidence_by_year = summarize_confidence_slices(predictions_df, by=["model", "method", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "metrics_by_split": output_dir / "metrics_by_split.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "selected_half_lives": output_dir / "selected_half_lives_by_year.csv",
        "inner_selection_diagnostics": output_dir / "inner_selection_diagnostics.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_by_split.to_csv(paths["metrics_by_split"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    confidence.to_csv(paths["confidence_slices"], index=False)
    confidence_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    selection_df.to_csv(paths["selected_half_lives"], index=False)
    diagnostics_df.to_csv(paths["inner_selection_diagnostics"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = {
        "experiment": "experiment_12_transfer_gap_weighting",
        "design": "Exp7-style HGB with recency-weighted training rows; half-life selected by inner walk-forward validation",
        "test_years": [int(split["test_year"]) for split in splits],
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "top10_confidence": confidence[confidence["slice"] == "top_10pct_predicted_probability"].to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def fit_transfer_gap_split(
    df: pd.DataFrame,
    split: dict,
    config: TransferGapConfig,
    temporal_config: TemporalExperimentConfig,
) -> dict:
    test_year = int(split["test_year"])
    train_years = sorted(int(year) for year in split["train_years"])
    train_idx = np.flatnonzero(df["prediction_year"].isin(train_years).to_numpy())
    test_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
    feature_frame, feature_columns, _ = build_temporal_feature_frame(df, train_idx, temporal_config)

    candidates: list[float | None] = [None, *config.half_lives]
    diagnostics = []
    for half_life in candidates:
        inner_scores = []
        validation_years = train_years[-config.inner_validation_years :]
        for val_year in validation_years:
            inner_train_years = [year for year in train_years if year < val_year]
            if len(inner_train_years) < config.min_train_years:
                continue
            inner_train_idx = np.flatnonzero(df["prediction_year"].isin(inner_train_years).to_numpy())
            inner_valid_idx = np.flatnonzero((df["prediction_year"] == val_year).to_numpy())
            probability, y_valid = fit_predict_hgb(
                df,
                feature_frame,
                feature_columns,
                inner_train_idx,
                inner_valid_idx,
                val_year,
                half_life,
                config,
            )
            score = score_probability(probability, y_valid)
            score.update(
                {
                    "test_year": test_year,
                    "candidate_half_life": "unweighted" if half_life is None else half_life,
                    "inner_valid_year": int(val_year),
                    "inner_train_rows": int(len(inner_train_idx)),
                    "inner_valid_rows": int(len(inner_valid_idx)),
                }
            )
            diagnostics.append(score)
            inner_scores.append(score[config.selection_metric])
        if inner_scores:
            diagnostics.append(
                {
                    "test_year": test_year,
                    "candidate_half_life": "unweighted" if half_life is None else half_life,
                    "inner_valid_year": "mean",
                    "inner_train_rows": np.nan,
                    "inner_valid_rows": np.nan,
                    config.selection_metric: float(np.mean(inner_scores)),
                    "top10_precision": float(np.mean(inner_scores)) if config.selection_metric == "top10_precision" else np.nan,
                }
            )
    mean_rows = [row for row in diagnostics if row.get("test_year") == test_year and row.get("inner_valid_year") == "mean"]
    best = max(mean_rows, key=lambda row: row[config.selection_metric])
    selected_half_life = None if best["candidate_half_life"] == "unweighted" else float(best["candidate_half_life"])

    prediction_frames = []
    metric_rows = []
    for model_name, half_life in [
        ("hgb_unweighted_expanding_reference", None),
        ("hgb_recency_weighted_selected", selected_half_life),
    ]:
        probability, y_test = fit_predict_hgb(
            df,
            feature_frame,
            feature_columns,
            train_idx,
            test_idx,
            test_year,
            half_life,
            config,
        )
        base = prediction_base(df.iloc[test_idx].copy(), split, config)
        base["selected_half_life"] = "unweighted" if half_life is None else half_life
        prediction_frames.append(prediction_frame(base, model_name, y_test, probability))
        row = score_classification(y_test, probability, probability >= 0.5, model_name, test_year, 0, test_year)
        row["method"] = "expanding_transfer_gap_weighting"
        row["selected_half_life"] = "unweighted" if half_life is None else half_life
        row["train_start_year"] = int(min(train_years))
        row["train_end_year"] = int(max(train_years))
        row["train_year_count"] = int(len(train_years))
        metric_rows.append(row)

    selection = {
        "test_year": test_year,
        "selected_half_life": "unweighted" if selected_half_life is None else selected_half_life,
        "selection_metric": config.selection_metric,
        "selection_score": float(best[config.selection_metric]),
        "inner_validation_years": train_years[-config.inner_validation_years :],
    }
    return {
        "predictions": pd.concat(prediction_frames, ignore_index=True),
        "metrics": metric_rows,
        "selection": selection,
        "diagnostics": diagnostics,
    }


def fit_predict_hgb(
    df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    year: int,
    half_life: float | None,
    config: TransferGapConfig,
) -> tuple[np.ndarray, np.ndarray]:
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    train_tree, valid_tree, _ = preprocess_features(x_train, x_valid, config, scale=False)
    y_all = df["actual_outperform"].to_numpy(dtype=bool)
    weights = None
    if half_life is not None:
        age = year - df.iloc[train_idx]["prediction_year"].to_numpy(dtype=float)
        weights = np.power(0.5, age / float(half_life))
        weights = weights / np.mean(weights)
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=config.hgb_max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + int(year) + (0 if half_life is None else int(half_life * 100)),
    )
    model.fit(train_tree, y_all[train_idx], sample_weight=weights)
    return model.predict_proba(valid_tree)[:, 1], y_all[valid_idx]


def score_probability(probability: np.ndarray, y: np.ndarray) -> dict:
    n = max(1, int(np.ceil(len(probability) * 0.10)))
    top = np.argsort(probability)[-n:]
    out = {
        "top10_precision": float(np.mean(y[top])),
        "accuracy": float(np.mean((probability >= 0.5) == y)),
        "auc": np.nan,
    }
    if len(np.unique(y)) == 2 and np.nanstd(probability) > 1e-12:
        from sklearn.metrics import roc_auc_score

        out["auc"] = float(roc_auc_score(y, probability))
    return out


def prediction_base(valid_df: pd.DataFrame, split: dict, config: TransferGapConfig) -> pd.DataFrame:
    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["method"] = "expanding_transfer_gap_weighting"
    base["train_start_year"] = split["train_start_year"]
    base["train_end_year"] = split["train_end_year"]
    base["train_year_count"] = split["train_year_count"]
    base["repetition"] = 0
    base["fold"] = int(split["test_year"])
    return base
