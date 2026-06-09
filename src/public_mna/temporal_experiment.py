from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import (
    FIRM_INTERACTION_CANDIDATES,
    MACRO_INTERACTION_CANDIDATES,
    REGIME_SPECS,
    classification_metrics_from_frame,
    feature_group,
    logistic_coefficient_rows,
    prediction_frame,
    summarize_confidence_slices,
    summarize_group_metrics,
    summarize_logistic_features,
    summarize_regime_metrics,
)
from .ridge_experiment import TARGET, select_feature_columns


@dataclass(frozen=True)
class TemporalExperimentConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_5_temporal_validation"
    target_column: str = TARGET
    min_train_years: int = 3
    rolling_windows: tuple[int, ...] = (3, 5)
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    logistic_c: float = 1.0
    hgb_max_iter: int = 300


def run_temporal_experiment(config: TemporalExperimentConfig = TemporalExperimentConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0

    splits = build_temporal_splits(df, config)
    predictions = []
    metrics = []
    coefficients = []
    split_feature_metadata = []

    for split in splits:
        result = fit_temporal_split(df=df, split=split, config=config)
        predictions.append(result["predictions"])
        metrics.extend(result["metrics"])
        coefficients.extend(result["coefficients"])
        split_feature_metadata.append(result["feature_metadata"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_df = pd.DataFrame(metrics)
    coefficients_df = pd.DataFrame(coefficients)
    feature_summary = summarize_logistic_features(coefficients_df)
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "method", "prediction_year"])
    metrics_by_method = summarize_group_metrics(predictions_df, ["model", "method"])
    metrics_by_industry = summarize_group_metrics(predictions_df, ["model", "method", "industry_id"])
    regime_columns = sorted([c for c in predictions_df.columns if c.startswith("regime_")])
    metrics_by_regime = summarize_regime_metrics(predictions_df, regime_columns)
    confidence_slices = summarize_confidence_slices(predictions_df, by=["model", "method"])
    confidence_slices_by_year = summarize_confidence_slices(predictions_df, by=["model", "method", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "temporal_splits": output_dir / "temporal_splits.csv",
        "metrics_by_split": output_dir / "metrics_by_split.csv",
        "metrics_by_method": output_dir / "metrics_by_method.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "metrics_by_industry": output_dir / "metrics_by_industry.csv",
        "metrics_by_regime": output_dir / "metrics_by_regime.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "logistic_coefficients_by_split": output_dir / "logistic_coefficients_by_split.csv",
        "logistic_feature_summary": output_dir / "logistic_feature_summary.csv",
        "feature_metadata_by_split": output_dir / "feature_metadata_by_split.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    pd.DataFrame(splits).to_csv(paths["temporal_splits"], index=False)
    metrics_df.to_csv(paths["metrics_by_split"], index=False)
    metrics_by_method.to_csv(paths["metrics_by_method"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    metrics_by_industry.to_csv(paths["metrics_by_industry"], index=False)
    metrics_by_regime.to_csv(paths["metrics_by_regime"], index=False)
    confidence_slices.to_csv(paths["confidence_slices"], index=False)
    confidence_slices_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    coefficients_df.to_csv(paths["logistic_coefficients_by_split"], index=False)
    feature_summary.to_csv(paths["logistic_feature_summary"], index=False)
    paths["feature_metadata_by_split"].write_text(json.dumps(split_feature_metadata, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_temporal_summary(config, df, splits, metrics_by_method, confidence_slices, feature_summary, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def build_temporal_splits(df: pd.DataFrame, config: TemporalExperimentConfig) -> list[dict]:
    years = [int(y) for y in sorted(df["prediction_year"].unique())]
    splits = []
    for test_year in years:
        prior_years = [year for year in years if year < test_year]
        if len(prior_years) < config.min_train_years:
            continue
        splits.append(
            {
                "method": "expanding_window",
                "test_year": test_year,
                "train_start_year": min(prior_years),
                "train_end_year": max(prior_years),
                "train_years": prior_years,
                "train_year_count": len(prior_years),
            }
        )
        for window in config.rolling_windows:
            if len(prior_years) < window:
                continue
            window_years = prior_years[-window:]
            splits.append(
                {
                    "method": f"rolling_{window}yr",
                    "test_year": test_year,
                    "train_start_year": min(window_years),
                    "train_end_year": max(window_years),
                    "train_years": window_years,
                    "train_year_count": len(window_years),
                }
            )
    return splits


def fit_temporal_split(df: pd.DataFrame, split: dict, config: TemporalExperimentConfig) -> dict:
    train_mask = df["prediction_year"].isin(split["train_years"])
    valid_mask = df["prediction_year"] == split["test_year"]
    train_idx = np.flatnonzero(train_mask.to_numpy())
    valid_idx = np.flatnonzero(valid_mask.to_numpy())
    feature_frame, feature_columns, metadata = build_temporal_feature_frame(df, train_idx, config)

    train_df = df.iloc[train_idx].copy()
    valid_df = df.iloc[valid_idx].copy()
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    y_train = train_df["actual_outperform"].to_numpy(dtype=bool)
    y_valid = valid_df["actual_outperform"].to_numpy(dtype=bool)

    train_linear, valid_linear, kept_linear_columns = preprocess_features(x_train, x_valid, config, scale=True)
    train_tree, valid_tree, _ = preprocess_features(x_train, x_valid, config, scale=False)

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
    for regime_name, _, _ in REGIME_SPECS:
        if regime_name in feature_frame.columns:
            base[regime_name] = feature_frame.iloc[valid_idx][regime_name].to_numpy(dtype=float)

    prediction_frames = []
    metrics = []
    coefficients = []

    logistic = LogisticRegression(
        C=config.logistic_c,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=5_000,
        random_state=config.random_seed + int(split["test_year"]),
    )
    logistic.fit(train_linear, y_train)
    logistic_probability = logistic.predict_proba(valid_linear)[:, 1]
    prediction_frames.append(prediction_frame(base, "logistic_temporal_macro_interactions", y_valid, logistic_probability))
    metrics.append(
        temporal_metric_row(
            y_valid=y_valid,
            probability=logistic_probability,
            model_name="logistic_temporal_macro_interactions",
            split=split,
        )
    )
    for row in logistic_coefficient_rows(logistic, kept_linear_columns, repetition=0, fold=int(split["test_year"])):
        row["method"] = split["method"]
        row["test_year"] = int(split["test_year"])
        row["train_start_year"] = int(split["train_start_year"])
        row["train_end_year"] = int(split["train_end_year"])
        coefficients.append(row)

    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=config.hgb_max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + int(split["test_year"]) * 10 + split["train_year_count"],
    )
    hgb.fit(train_tree, y_train)
    hgb_probability = hgb.predict_proba(valid_tree)[:, 1]
    prediction_frames.append(prediction_frame(base, "hgb_temporal_macro_interactions", y_valid, hgb_probability))
    metrics.append(
        temporal_metric_row(
            y_valid=y_valid,
            probability=hgb_probability,
            model_name="hgb_temporal_macro_interactions",
            split=split,
        )
    )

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
        "coefficients": coefficients,
        "feature_metadata": metadata,
    }


def temporal_metric_row(y_valid: np.ndarray, probability: np.ndarray, model_name: str, split: dict) -> dict:
    predicted = probability >= 0.5
    row = score_classification(
        y_valid,
        probability,
        predicted,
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


def build_temporal_feature_frame(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    config: TemporalExperimentConfig,
) -> tuple[pd.DataFrame, list[str], dict]:
    base_feature_columns = select_feature_columns(df, target_column=config.target_column)
    out = df[base_feature_columns].copy()
    train_df = df.iloc[train_idx]

    industry_dummies = pd.get_dummies(df["industry_id"].fillna("missing").astype(str), prefix="sic2", dtype=float)
    out = pd.concat([out, industry_dummies], axis=1)

    regime_columns = []
    regime_thresholds = {}
    for regime_name, source_column, rule in REGIME_SPECS:
        if source_column not in df.columns:
            continue
        values = pd.to_numeric(df[source_column], errors="coerce")
        train_values = pd.to_numeric(train_df[source_column], errors="coerce")
        if rule == "above_median":
            threshold = float(train_values.median(skipna=True))
            regime = (values > threshold).astype(float)
        elif rule == "below_median":
            threshold = float(train_values.median(skipna=True))
            regime = (values < threshold).astype(float)
        elif rule == "below_zero":
            threshold = 0.0
            regime = (values < threshold).astype(float)
        elif rule == "above_zero":
            threshold = 0.0
            regime = (values > threshold).astype(float)
        else:
            raise ValueError(f"Unknown regime rule: {rule}")
        out[regime_name] = regime.fillna(0.0)
        regime_columns.append(regime_name)
        regime_thresholds[regime_name] = {"source_column": source_column, "rule": rule, "threshold": threshold}

    firm_interaction_columns = [c for c in FIRM_INTERACTION_CANDIDATES if c in out.columns]
    macro_interaction_columns = [c for c in MACRO_INTERACTION_CANDIDATES if c in out.columns]
    firm_macro_interactions = {}
    for firm_col in firm_interaction_columns:
        for macro_col in macro_interaction_columns:
            name = f"interact__{firm_col}__x__{macro_col}"
            firm_macro_interactions[name] = pd.to_numeric(out[firm_col], errors="coerce") * pd.to_numeric(
                out[macro_col], errors="coerce"
            )

    industry_regime_interactions = {}
    for industry_col in industry_dummies.columns:
        for regime_col in regime_columns:
            name = f"interact__{industry_col}__x__{regime_col}"
            industry_regime_interactions[name] = industry_dummies[industry_col] * out[regime_col]

    interaction_frames = []
    if firm_macro_interactions:
        interaction_frames.append(pd.DataFrame(firm_macro_interactions, index=df.index))
    if industry_regime_interactions:
        interaction_frames.append(pd.DataFrame(industry_regime_interactions, index=df.index))
    if interaction_frames:
        out = pd.concat([out, *interaction_frames], axis=1).copy()

    feature_columns = out.columns.tolist()
    metadata = {
        "base_feature_count": len(base_feature_columns),
        "industry_dummy_count": len(industry_dummies.columns),
        "regime_count": len(regime_columns),
        "regime_columns": regime_columns,
        "regime_thresholds": regime_thresholds,
        "firm_macro_interaction_count": len(firm_macro_interactions),
        "industry_regime_interaction_count": len(industry_regime_interactions),
        "total_feature_count": len(feature_columns),
    }
    return out, feature_columns, metadata


def build_temporal_summary(
    config: TemporalExperimentConfig,
    df: pd.DataFrame,
    splits: list[dict],
    metrics_by_method: pd.DataFrame,
    confidence_slices: pd.DataFrame,
    feature_summary: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    metric_cols = ["accuracy", "balanced_accuracy", "precision_outperform", "recall_outperform", "auc"]
    hgb_methods = metrics_by_method[metrics_by_method["model"] == "hgb_temporal_macro_interactions"]
    top_confidence = confidence_slices[confidence_slices["model"] == "hgb_temporal_macro_interactions"].to_dict(orient="records")
    top_logistic_features = (
        feature_summary.head(20)[["feature", "feature_group", "mean_coefficient", "mean_abs_coefficient", "sign_consistency"]]
        .to_dict(orient="records")
        if not feature_summary.empty
        else []
    )
    return {
        "experiment": "experiment_5_temporal_validation",
        "dataset_path": config.dataset_path,
        "target_column": config.target_column,
        "output_dir": config.output_dir,
        "rows": int(len(df)),
        "unique_ciks": int(df["cik"].nunique()),
        "prediction_years": [int(x) for x in sorted(df["prediction_year"].unique())],
        "temporal_designs": sorted(set(split["method"] for split in splits)),
        "split_count": len(splits),
        "models": ["logistic_temporal_macro_interactions", "hgb_temporal_macro_interactions"],
        "hgb_metrics_by_temporal_design": hgb_methods[["method", *metric_cols]].to_dict(orient="records"),
        "hgb_top_confidence_slices": top_confidence,
        "top_logistic_features_by_abs_standardized_coefficient": top_logistic_features,
        "outputs": {name: str(path) for name, path in paths.items()},
    }
