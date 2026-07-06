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
class DriftAwareForecastConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_20_drift_aware_forecast"
    export_dir: str = "export"
    target_column: str = TARGET
    start_test_year: int = 2021
    end_test_year: int = 2024
    min_train_years: int = 3
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    hgb_max_iter: int = 220
    max_weight: float = 8.0
    min_weight: float = 0.15
    profile_bandwidth: float = 2.0
    macro_bandwidth: float = 1.5


WEIGHTING_SPECS = [
    {
        "model": "hgb_unweighted_exp7_style",
        "industry": 0.0,
        "size": 0.0,
        "peer": 0.0,
        "firm_profile": 0.0,
        "macro": 0.0,
    },
    {
        "model": "hgb_industry_size_peer_weighted",
        "industry": 0.6,
        "size": 0.4,
        "peer": 0.5,
        "firm_profile": 0.0,
        "macro": 0.0,
    },
    {
        "model": "hgb_firm_profile_weighted",
        "industry": 0.0,
        "size": 0.0,
        "peer": 0.0,
        "firm_profile": 1.0,
        "macro": 0.0,
    },
    {
        "model": "hgb_macro_similarity_weighted",
        "industry": 0.0,
        "size": 0.0,
        "peer": 0.0,
        "firm_profile": 0.0,
        "macro": 1.0,
    },
    {
        "model": "hgb_full_drift_weighted",
        "industry": 0.5,
        "size": 0.3,
        "peer": 0.5,
        "firm_profile": 0.7,
        "macro": 0.8,
    },
]


def run_drift_aware_forecast(config: DriftAwareForecastConfig = DriftAwareForecastConfig()) -> dict:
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
    weight_diagnostics = []
    for split in splits:
        result = fit_split(df, split, config, temporal_config)
        predictions.append(result["predictions"])
        weight_diagnostics.extend(result["weight_diagnostics"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    diagnostics_df = pd.DataFrame(weight_diagnostics)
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
        "weight_diagnostics": output_dir / "weight_diagnostics.csv",
        "weighting_specs": output_dir / "weighting_specs.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    confidence.to_csv(paths["confidence_slices"], index=False)
    confidence_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    diagnostics_df.to_csv(paths["weight_diagnostics"], index=False)
    paths["weighting_specs"].write_text(json.dumps(WEIGHTING_SPECS, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, metrics_by_model, confidence, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def fit_split(
    df: pd.DataFrame,
    split: dict,
    config: DriftAwareForecastConfig,
    temporal_config: TemporalExperimentConfig,
) -> dict:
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
    base["method"] = "expanding_window_drift_aware"
    base["train_start_year"] = split["train_start_year"]
    base["train_end_year"] = split["train_end_year"]
    base["train_year_count"] = split["train_year_count"]
    base["repetition"] = 0
    base["fold"] = int(split["test_year"])

    train_df = df.iloc[train_idx].copy()
    holdout_df = df.iloc[valid_idx].copy()
    components = build_weight_components(train_df, holdout_df, config)

    frames = []
    diagnostics = []
    for spec in WEIGHTING_SPECS:
        weights = combine_weights(components, spec, config)
        # Match Experiment 7's holdout seed so the unweighted copy is an audit baseline,
        # and weighted copies differ only by their sample weights.
        model_seed = config.random_seed + int(split["test_year"]) * 1000 + int(split["test_year"])
        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=config.hgb_max_iter,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            min_samples_leaf=20,
            early_stopping=True,
            random_state=model_seed,
        )
        fit_kwargs = {} if spec["model"] == "hgb_unweighted_exp7_style" else {"sample_weight": weights}
        model.fit(train_tree, y_train, **fit_kwargs)
        probability = model.predict_proba(valid_tree)[:, 1]
        frames.append(prediction_frame(base, spec["model"], y_valid, probability))
        diagnostics.append(weight_diagnostic_row(spec["model"], int(split["test_year"]), weights, components))

    return {"predictions": pd.concat(frames, ignore_index=True), "weight_diagnostics": diagnostics}


def build_weight_components(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    config: DriftAwareForecastConfig,
) -> dict[str, np.ndarray]:
    components = {
        "industry": category_ratio_weight(train["sic_2"].astype(str), holdout["sic_2"].astype(str), train["sic_2"].astype(str)),
        "size": bucket_ratio_weight(train, holdout, "firm_log_revenue_lag1"),
        "peer": bucket_ratio_weight(train, holdout, "industry_peer_group_size_prediction_year"),
        "firm_profile": firm_profile_similarity_weight(train, holdout, config),
        "macro": macro_similarity_weight(train, holdout, config),
    }
    return {name: normalize_weight(values, config) for name, values in components.items()}


def category_ratio_weight(train_values: pd.Series, holdout_values: pd.Series, row_values: pd.Series) -> np.ndarray:
    categories = sorted(set(train_values.dropna().astype(str)) | set(holdout_values.dropna().astype(str)))
    train_dist = train_values.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0.0)
    holdout_dist = holdout_values.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0.0)
    ratio = (holdout_dist + 1e-4) / (train_dist + 1e-4)
    return row_values.astype(str).map(ratio).fillna(1.0).to_numpy(dtype=float)


def bucket_ratio_weight(train: pd.DataFrame, holdout: pd.DataFrame, column: str) -> np.ndarray:
    if column not in train.columns:
        return np.ones(len(train), dtype=float)
    train_bucket, holdout_bucket = quantile_buckets(train[column], holdout[column])
    return category_ratio_weight(train_bucket, holdout_bucket, train_bucket)


def quantile_buckets(train_values: pd.Series, holdout_values: pd.Series) -> tuple[pd.Series, pd.Series]:
    train_numeric = pd.to_numeric(train_values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    holdout_numeric = pd.to_numeric(holdout_values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    quantiles = train_numeric.dropna().quantile([0.25, 0.5, 0.75]).to_numpy(dtype=float)
    if len(np.unique(quantiles)) < 3:
        return (
            pd.Series(np.where(train_numeric.isna(), "missing", "observed"), index=train_values.index),
            pd.Series(np.where(holdout_numeric.isna(), "missing", "observed"), index=holdout_values.index),
        )
    bins = [-np.inf, *quantiles, np.inf]
    train_bucket = pd.cut(train_numeric, bins=bins, labels=["q1", "q2", "q3", "q4"], include_lowest=True).astype(str)
    holdout_bucket = pd.cut(holdout_numeric, bins=bins, labels=["q1", "q2", "q3", "q4"], include_lowest=True).astype(str)
    train_bucket[train_numeric.isna()] = "missing"
    holdout_bucket[holdout_numeric.isna()] = "missing"
    return train_bucket, holdout_bucket


def firm_profile_similarity_weight(train: pd.DataFrame, holdout: pd.DataFrame, config: DriftAwareForecastConfig) -> np.ndarray:
    columns = [
        column
        for column in train.columns
        if column.startswith("firm_")
        and column
        not in {
            "firm_id",
        }
        and train[column].notna().sum() >= 50
        and pd.to_numeric(train[column], errors="coerce").nunique(dropna=True) > 5
    ]
    if not columns:
        return np.ones(len(train), dtype=float)
    train_numeric = train[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    holdout_numeric = holdout[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = train_numeric.median(numeric_only=True)
    train_numeric = train_numeric.fillna(medians)
    holdout_numeric = holdout_numeric.fillna(medians)
    std = train_numeric.std().replace(0, np.nan)
    keep = std[std.notna()].index.tolist()
    if not keep:
        return np.ones(len(train), dtype=float)
    z_train = (train_numeric[keep] - train_numeric[keep].mean()) / std[keep]
    z_holdout = (holdout_numeric[keep] - train_numeric[keep].mean()) / std[keep]
    holdout_center = z_holdout.mean(axis=0).to_numpy(dtype=float)
    distances = np.linalg.norm(z_train.to_numpy(dtype=float) - holdout_center, axis=1) / np.sqrt(len(keep))
    return np.exp(-(distances**2) / (2 * config.profile_bandwidth**2))


def macro_similarity_weight(train: pd.DataFrame, holdout: pd.DataFrame, config: DriftAwareForecastConfig) -> np.ndarray:
    columns = [
        column
        for column in train.columns
        if column.startswith("macro_")
        and train[column].notna().sum() >= 3
        and pd.to_numeric(train[column], errors="coerce").nunique(dropna=True) > 1
    ]
    if not columns:
        return np.ones(len(train), dtype=float)
    train_year = train[["prediction_year", *columns]].drop_duplicates("prediction_year").copy()
    holdout_year = holdout[["prediction_year", *columns]].drop_duplicates("prediction_year").copy()
    train_numeric = train_year[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    holdout_numeric = holdout_year[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = train_numeric.median(numeric_only=True)
    train_numeric = train_numeric.fillna(medians)
    holdout_numeric = holdout_numeric.fillna(medians)
    std = train_numeric.std().replace(0, np.nan)
    keep = std[std.notna()].index.tolist()
    if not keep:
        return np.ones(len(train), dtype=float)
    train_z = (train_numeric[keep] - train_numeric[keep].mean()) / std[keep]
    holdout_z = (holdout_numeric[keep] - train_numeric[keep].mean()) / std[keep]
    holdout_vec = holdout_z.iloc[0].to_numpy(dtype=float)
    distances = np.linalg.norm(train_z.to_numpy(dtype=float) - holdout_vec, axis=1) / np.sqrt(len(keep))
    year_weights = np.exp(-(distances**2) / (2 * config.macro_bandwidth**2))
    mapping = dict(zip(train_year["prediction_year"].astype(int), year_weights, strict=False))
    return train["prediction_year"].astype(int).map(mapping).fillna(1.0).to_numpy(dtype=float)


def combine_weights(
    components: dict[str, np.ndarray],
    spec: dict,
    config: DriftAwareForecastConfig,
) -> np.ndarray:
    weights = np.ones_like(next(iter(components.values())), dtype=float)
    for name, component in components.items():
        exponent = float(spec.get(name, 0.0))
        if exponent:
            weights *= np.power(component, exponent)
    return normalize_weight(weights, config)


def normalize_weight(values: np.ndarray, config: DriftAwareForecastConfig) -> np.ndarray:
    weights = np.asarray(values, dtype=float)
    weights = np.where(np.isfinite(weights), weights, 1.0)
    weights = np.clip(weights, config.min_weight, config.max_weight)
    mean = weights.mean()
    if not np.isfinite(mean) or mean <= 1e-12:
        return np.ones(len(weights), dtype=float)
    weights = weights / mean
    return np.clip(weights, config.min_weight, config.max_weight)


def weight_diagnostic_row(
    model_name: str,
    prediction_year: int,
    weights: np.ndarray,
    components: dict[str, np.ndarray],
) -> dict:
    row = {
        "model": model_name,
        "prediction_year": int(prediction_year),
        "weight_min": float(np.min(weights)),
        "weight_p10": float(np.quantile(weights, 0.10)),
        "weight_median": float(np.median(weights)),
        "weight_mean": float(np.mean(weights)),
        "weight_p90": float(np.quantile(weights, 0.90)),
        "weight_max": float(np.max(weights)),
    }
    for name, component in components.items():
        row[f"{name}_component_min"] = float(np.min(component))
        row[f"{name}_component_max"] = float(np.max(component))
        row[f"{name}_component_std"] = float(np.std(component))
    return row


def build_summary(
    config: DriftAwareForecastConfig,
    metrics_by_model: pd.DataFrame,
    confidence: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    top10 = confidence[confidence["slice"] == "top_10pct_predicted_probability"].copy()
    return {
        "experiment": "experiment_20_drift_aware_forecast",
        "design": (
            "Exp7-style walk-forward HGB copies with covariate-shift importance weights. "
            "Training rows are reweighted to resemble the holdout feature distribution across industry, size, peer density, firm profiles, and macro conditions."
        ),
        "config": asdict(config),
        "models_by_top10_precision": top10.sort_values("actual_outperform_rate", ascending=False).to_dict(orient="records"),
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_20_drift_aware_forecast"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp20_{path.name}")
