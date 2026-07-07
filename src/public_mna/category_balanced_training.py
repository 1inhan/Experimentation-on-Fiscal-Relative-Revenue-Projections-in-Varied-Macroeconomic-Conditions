from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import build_strata, prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame


@dataclass(frozen=True)
class CategoryBalancedTrainingConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_21_category_balanced_training"
    export_dir: str = "export"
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
    min_group_size: int = 20
    min_weight: float = 0.20
    max_weight: float = 8.0
    model_names: tuple[str, ...] = ("hgb_exp7_unweighted_audit", "hgb_balanced_sic2_size_peer_class")


BALANCE_SPECS = [
    {
        "model": "hgb_exp7_unweighted_audit",
        "group_columns": [],
        "include_target_class": False,
        "drop_sic2_main_effects": False,
    },
    {
        "model": "hgb_balanced_sic2",
        "group_columns": ["sic_2"],
        "include_target_class": False,
        "drop_sic2_main_effects": False,
    },
    {
        "model": "hgb_balanced_sic2_size_peer",
        "group_columns": ["sic_2", "size_quartile", "peer_size_quartile"],
        "include_target_class": False,
        "drop_sic2_main_effects": False,
    },
    {
        "model": "hgb_balanced_sic2_size_peer_class",
        "group_columns": ["sic_2", "size_quartile", "peer_size_quartile"],
        "include_target_class": True,
        "drop_sic2_main_effects": False,
    },
    {
        "model": "hgb_balanced_profile_no_sic2_main",
        "group_columns": ["sic_2", "size_quartile", "peer_size_quartile"],
        "include_target_class": False,
        "drop_sic2_main_effects": True,
    },
]


def run_category_balanced_training(
    config: CategoryBalancedTrainingConfig = CategoryBalancedTrainingConfig(),
) -> dict:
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
        raise ValueError("No eligible test years for category-balanced training.")

    cv_predictions = []
    holdout_predictions = []
    cv_metrics = []
    holdout_metrics = []
    weight_diagnostics = []
    split_rows = []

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

    for test_year in test_years:
        print(f"running Exp21 walk-forward year {test_year}", flush=True)
        result = run_one_test_year(df, test_year, config, temporal_config)
        cv_predictions.append(result["cv_predictions"])
        holdout_predictions.append(result["holdout_predictions"])
        cv_metrics.extend(result["cv_metrics"])
        holdout_metrics.extend(result["holdout_metrics"])
        weight_diagnostics.extend(result["weight_diagnostics"])
        split_rows.extend(result["split_rows"])

    cv_predictions_df = pd.concat(cv_predictions, ignore_index=True)
    holdout_predictions_df = pd.concat(holdout_predictions, ignore_index=True)
    cv_metrics_df = pd.DataFrame(cv_metrics)
    holdout_metrics_df = pd.DataFrame(holdout_metrics)
    weight_diagnostics_df = pd.DataFrame(weight_diagnostics)
    split_rows_df = pd.DataFrame(split_rows)

    cv_confidence = summarize_confidence_slices(cv_predictions_df, by=["model", "walk_forward_test_year"])
    holdout_confidence = summarize_confidence_slices(holdout_predictions_df, by=["model", "walk_forward_test_year"])
    cv_metrics_by_year = summarize_group_metrics(cv_predictions_df, ["model", "walk_forward_test_year"])
    holdout_metrics_by_year = summarize_group_metrics(holdout_predictions_df, ["model", "walk_forward_test_year"])
    comparison = compare_validation_to_holdout(cv_confidence, holdout_confidence)

    paths = {
        "cv_predictions": output_dir / "cv_predictions.csv",
        "holdout_predictions": output_dir / "holdout_predictions.csv",
        "cv_metrics_by_fold": output_dir / "cv_metrics_by_fold.csv",
        "holdout_metrics_by_year": output_dir / "holdout_metrics_by_year.csv",
        "cv_metrics_by_year": output_dir / "cv_metrics_by_year.csv",
        "cv_confidence_slices": output_dir / "cv_confidence_slices.csv",
        "holdout_confidence_slices": output_dir / "holdout_confidence_slices.csv",
        "validation_vs_holdout_top10": output_dir / "validation_vs_holdout_top10.csv",
        "weight_diagnostics": output_dir / "weight_diagnostics.csv",
        "split_rows": output_dir / "walk_forward_splits.csv",
        "balance_specs": output_dir / "balance_specs.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    cv_predictions_df.to_csv(paths["cv_predictions"], index=False)
    holdout_predictions_df.to_csv(paths["holdout_predictions"], index=False)
    cv_metrics_df.to_csv(paths["cv_metrics_by_fold"], index=False)
    holdout_metrics_df.to_csv(paths["holdout_metrics_by_year"], index=False)
    cv_metrics_by_year.to_csv(paths["cv_metrics_by_year"], index=False)
    cv_confidence.to_csv(paths["cv_confidence_slices"], index=False)
    holdout_confidence.to_csv(paths["holdout_confidence_slices"], index=False)
    comparison.to_csv(paths["validation_vs_holdout_top10"], index=False)
    weight_diagnostics_df.to_csv(paths["weight_diagnostics"], index=False)
    split_rows_df.to_csv(paths["split_rows"], index=False)
    paths["balance_specs"].write_text(json.dumps(BALANCE_SPECS, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, comparison, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def run_one_test_year(
    df: pd.DataFrame,
    test_year: int,
    config: CategoryBalancedTrainingConfig,
    temporal_config: TemporalExperimentConfig,
) -> dict:
    train_pool_idx = np.flatnonzero((df["prediction_year"] < test_year).to_numpy())
    holdout_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
    feature_frame, feature_columns, _ = build_temporal_feature_frame(df, train_pool_idx, temporal_config)

    pool_df = df.iloc[train_pool_idx].copy().reset_index(drop=False).rename(columns={"index": "row_index"})
    y_pool = pool_df["actual_outperform"].astype(int).to_numpy()
    strata = build_strata(pool_df, y_pool, config.k_folds)

    cv_predictions = []
    cv_metrics = []
    holdout_predictions = []
    holdout_metrics = []
    weight_diagnostics = []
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
            result = fit_hgb_variants(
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
            cv_predictions.append(result["predictions"])
            cv_metrics.extend(result["metrics"])
            weight_diagnostics.extend(result["weight_diagnostics"])
            split_rows.append(
                {
                    "walk_forward_test_year": test_year,
                    "repetition": repetition,
                    "fold": fold,
                    "prediction_kind": "historical_cv",
                    "train_rows": int(len(train_idx)),
                    "validation_rows": int(len(valid_idx)),
                    "holdout_rows": int(len(holdout_idx)),
                }
            )

    holdout_result = fit_hgb_variants(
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
    holdout_predictions.append(holdout_result["predictions"])
    holdout_metrics.extend(holdout_result["metrics"])
    weight_diagnostics.extend(holdout_result["weight_diagnostics"])

    return {
        "cv_predictions": pd.concat(cv_predictions, ignore_index=True),
        "holdout_predictions": pd.concat(holdout_predictions, ignore_index=True),
        "cv_metrics": cv_metrics,
        "holdout_metrics": holdout_metrics,
        "weight_diagnostics": weight_diagnostics,
        "split_rows": split_rows,
    }


def fit_hgb_variants(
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
    config: CategoryBalancedTrainingConfig,
) -> dict:
    train_df = df.iloc[train_idx].copy()
    valid_df = df.iloc[valid_idx].copy()
    y_train = train_df["actual_outperform"].to_numpy(dtype=bool)
    y_valid = valid_df["actual_outperform"].to_numpy(dtype=bool)

    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["walk_forward_test_year"] = int(test_year)
    base["prediction_kind"] = prediction_kind
    base["repetition"] = repetition
    base["fold"] = fold

    frames = []
    metrics = []
    diagnostics = []
    for spec in [item for item in BALANCE_SPECS if item["model"] in set(config.model_names)]:
        columns = feature_columns
        if spec["drop_sic2_main_effects"]:
            columns = [column for column in feature_columns if not column.startswith("sic2_")]
        x_train = feature_frame.iloc[train_idx][columns]
        x_valid = feature_frame.iloc[valid_idx][columns]
        train_tree, valid_tree, _ = preprocess_features(x_train, x_valid, config, scale=False)
        weights = build_balanced_loss_weights(train_df, spec, config)
        random_seed = config.random_seed + test_year * 1000 + repetition * 10 + fold
        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=config.hgb_max_iter,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            early_stopping=True,
            random_state=random_seed,
        )
        fit_kwargs = {} if not spec["group_columns"] and not spec["include_target_class"] else {"sample_weight": weights}
        model.fit(train_tree, y_train, **fit_kwargs)
        probability = model.predict_proba(valid_tree)[:, 1]
        frames.append(prediction_frame(base, spec["model"], y_valid, probability))
        metric = score_classification(
            y_valid,
            probability,
            probability >= 0.5,
            spec["model"],
            year=int(test_year),
            repetition=repetition,
            fold=fold,
        )
        metric["walk_forward_test_year"] = int(test_year)
        metric["prediction_kind"] = prediction_kind
        metrics.append(metric)
        diagnostics.append(weight_diagnostic_row(spec, weights, test_year, repetition, fold, prediction_kind))

    return {"predictions": pd.concat(frames, ignore_index=True), "metrics": metrics, "weight_diagnostics": diagnostics}


def build_balanced_loss_weights(
    train_df: pd.DataFrame,
    spec: dict,
    config: CategoryBalancedTrainingConfig,
) -> np.ndarray:
    if not spec["group_columns"] and not spec["include_target_class"]:
        return np.ones(len(train_df), dtype=float)

    groups = build_profile_groups(train_df, config)
    key_parts = []
    for column in spec["group_columns"]:
        key_parts.append(groups[column].astype(str))
    if spec["include_target_class"]:
        key_parts.append(train_df["actual_outperform"].astype(int).astype(str))
    if not key_parts:
        return np.ones(len(train_df), dtype=float)

    key = key_parts[0]
    for part in key_parts[1:]:
        key = key + "|" + part

    counts = key.value_counts(dropna=False)
    common_key = key.where(key.map(counts) >= config.min_group_size, "OTHER_SMALL_GROUP")
    common_counts = common_key.value_counts(dropna=False)
    weights = common_key.map(1.0 / common_counts).to_numpy(dtype=float)
    weights = weights / np.mean(weights)
    weights = np.clip(weights, config.min_weight, config.max_weight)
    weights = weights / np.mean(weights)
    return weights


def build_profile_groups(df: pd.DataFrame, config: CategoryBalancedTrainingConfig) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["sic_2"] = df["sic_2"].fillna("missing").astype(str)
    out["size_quartile"] = quantile_bucket_labels(df.get("firm_log_revenue_lag1"), "size")
    out["peer_size_quartile"] = quantile_bucket_labels(df.get("industry_peer_group_size_prediction_year"), "peer")
    return out


def quantile_bucket_labels(values: pd.Series | None, prefix: str) -> pd.Series:
    if values is None:
        return pd.Series(f"{prefix}_missing", dtype=str)
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    quantiles = numeric.dropna().quantile([0.25, 0.5, 0.75]).to_numpy(dtype=float)
    if len(np.unique(quantiles)) < 3:
        return pd.Series(np.where(numeric.isna(), f"{prefix}_missing", f"{prefix}_observed"), index=values.index)
    bins = [-np.inf, *quantiles, np.inf]
    labels = [f"{prefix}_q1", f"{prefix}_q2", f"{prefix}_q3", f"{prefix}_q4"]
    bucket = pd.cut(numeric, bins=bins, labels=labels, include_lowest=True).astype(str)
    bucket[numeric.isna()] = f"{prefix}_missing"
    return bucket


def weight_diagnostic_row(
    spec: dict,
    weights: np.ndarray,
    test_year: int,
    repetition: int,
    fold: int,
    prediction_kind: str,
) -> dict:
    return {
        "model": spec["model"],
        "walk_forward_test_year": int(test_year),
        "prediction_kind": prediction_kind,
        "repetition": int(repetition),
        "fold": int(fold),
        "weight_min": float(np.min(weights)),
        "weight_median": float(np.median(weights)),
        "weight_mean": float(np.mean(weights)),
        "weight_std": float(np.std(weights)),
        "weight_p90": float(np.quantile(weights, 0.90)),
        "weight_max": float(np.max(weights)),
    }


def compare_validation_to_holdout(cv_confidence: pd.DataFrame, holdout_confidence: pd.DataFrame) -> pd.DataFrame:
    slice_name = "top_10pct_predicted_probability"
    cv = cv_confidence[cv_confidence["slice"].eq(slice_name)].copy()
    holdout = holdout_confidence[holdout_confidence["slice"].eq(slice_name)].copy()
    rows = []
    for model in sorted(set(cv["model"]) & set(holdout["model"])):
        cv_model = cv[cv["model"].eq(model)]
        holdout_model = holdout[holdout["model"].eq(model)]
        for phase, data in (("validation_cv", cv_model), ("testing_holdout", holdout_model)):
            n = int(data["selected_validation_observations"].sum())
            rows.append(
                {
                    "model": model,
                    "phase": phase,
                    "selected_n": n,
                    "top10_precision": float(
                        (data["actual_outperform_rate"] * data["selected_validation_observations"]).sum() / n
                    ),
                    "mean_predicted_probability": float(
                        (data["mean_predicted_probability"] * data["selected_validation_observations"]).sum() / n
                    ),
                }
            )
    out = pd.DataFrame(rows)
    wide = out.pivot(index="model", columns="phase", values="top10_precision").reset_index()
    wide["testing_minus_validation"] = wide["testing_holdout"] - wide["validation_cv"]
    return wide.sort_values("testing_holdout", ascending=False).reset_index(drop=True)


def build_summary(
    config: CategoryBalancedTrainingConfig,
    comparison: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    return {
        "experiment": "experiment_21_category_balanced_training",
        "design": (
            "Exp7 model architecture with group-balanced empirical risk. "
            "Training loss is reweighted so SIC/profile buckets do not dominate because they are common."
        ),
        "config": asdict(config),
        "top10_validation_vs_testing": comparison.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_21_category_balanced_training"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp21_{path.name}")
