from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from .ridge_experiment import (
    DEFAULT_ALPHAS,
    TARGET,
    decile_spread,
    flatten_columns,
    score_predictions,
    select_feature_columns,
)


@dataclass(frozen=True)
class ModelSequenceConfig:
    dataset_path: str = "data/processed/independent_year_primary_quality_filtered.csv"
    split_path: str = "experiments/primary_target/split_design/cv_fold_assignments.csv"
    output_dir: str = "experiments/primary_target/model_sequence"
    target_column: str = TARGET
    split_method: str = "industry_stratified_mmd"
    inner_cv_folds: int = 5
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    elastic_net_l1_ratios: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
    elastic_net_alphas: tuple[float, ...] = DEFAULT_ALPHAS


def run_model_sequence(config: ModelSequenceConfig = ModelSequenceConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str})
    splits = pd.read_csv(config.split_path, dtype={"firm_id": str, "industry_id": str})
    splits = splits[splits["method"] == config.split_method].copy()
    if splits.empty:
        raise ValueError(f"No fold assignments found for method={config.split_method!r}")

    feature_columns = select_feature_columns(df, target_column=config.target_column)
    predictions = []
    regression_metrics = []
    classification_predictions = []
    classification_metrics = []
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
            raise ValueError(f"Fold merge mismatch for {year}: got {len(merged):,}, expected {expected:,}.")

        for repetition in sorted(merged["repetition"].unique()):
            rep_df = merged[merged["repetition"] == repetition].copy().reset_index(drop=True)
            for fold in sorted(rep_df["fold"].unique()):
                train = rep_df[rep_df["fold"] != fold].copy()
                valid = rep_df[rep_df["fold"] == fold].copy()
                result = fit_sequence_fold(train, valid, feature_columns, int(year), int(repetition), int(fold), config)
                predictions.append(result["regression_predictions"])
                regression_metrics.extend(result["regression_metrics"])
                classification_predictions.append(result["classification_predictions"])
                classification_metrics.extend(result["classification_metrics"])
                coefficients.extend(result["coefficients"])

    regression_predictions_df = pd.concat(predictions, ignore_index=True)
    regression_metrics_df = pd.DataFrame(regression_metrics)
    classification_predictions_df = pd.concat(classification_predictions, ignore_index=True)
    classification_metrics_df = pd.DataFrame(classification_metrics)
    coefficients_df = pd.DataFrame(coefficients)

    regression_metrics_by_year = summarize_regression_by_year(regression_metrics_df)
    classification_metrics_by_year = summarize_classification_by_year(classification_metrics_df)
    feature_summary = summarize_elastic_net_features(coefficients_df)

    paths = {
        "regression_predictions": output_dir / "regression_predictions.csv",
        "regression_metrics_by_fold": output_dir / "regression_metrics_by_fold.csv",
        "regression_metrics_by_year": output_dir / "regression_metrics_by_year.csv",
        "classification_predictions": output_dir / "classification_predictions.csv",
        "classification_metrics_by_fold": output_dir / "classification_metrics_by_fold.csv",
        "classification_metrics_by_year": output_dir / "classification_metrics_by_year.csv",
        "elastic_net_coefficients_by_fold": output_dir / "elastic_net_coefficients_by_fold.csv",
        "elastic_net_feature_summary": output_dir / "elastic_net_feature_summary.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    regression_predictions_df.to_csv(paths["regression_predictions"], index=False)
    regression_metrics_df.to_csv(paths["regression_metrics_by_fold"], index=False)
    regression_metrics_by_year.to_csv(paths["regression_metrics_by_year"], index=False)
    classification_predictions_df.to_csv(paths["classification_predictions"], index=False)
    classification_metrics_df.to_csv(paths["classification_metrics_by_fold"], index=False)
    classification_metrics_by_year.to_csv(paths["classification_metrics_by_year"], index=False)
    coefficients_df.to_csv(paths["elastic_net_coefficients_by_fold"], index=False)
    feature_summary.to_csv(paths["elastic_net_feature_summary"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, df, feature_columns, regression_metrics_df, classification_metrics_df, feature_summary, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def fit_sequence_fold(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    feature_columns: list[str],
    year: int,
    repetition: int,
    fold: int,
    config: ModelSequenceConfig,
) -> dict:
    y_train = train[config.target_column].to_numpy(dtype=float)
    y_valid = valid[config.target_column].to_numpy(dtype=float)
    y_train_binary = y_train > 0
    y_valid_binary = y_valid > 0
    base = valid[["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "fold"]].copy()
    base["repetition"] = repetition

    train_linear, valid_linear, kept_columns = preprocess_features(train[feature_columns], valid[feature_columns], config, scale=True)
    train_tree, valid_tree, tree_columns = preprocess_features(train[feature_columns], valid[feature_columns], config, scale=False)

    regression_frames = []
    regression_metrics = []
    coefficients = []

    enet = fit_elastic_net(train_linear, y_train, config)
    enet_pred = enet.predict(valid_linear)
    regression_frames.append(regression_prediction_frame(base, "elastic_net_full", y_valid, enet_pred))
    regression_metrics.append(
        score_predictions(y_valid, enet_pred, "elastic_net_full", year, repetition, fold, alpha=float(enet.alpha_))
        | {"l1_ratio": float(enet.l1_ratio_)}
    )
    coefficients.extend(elastic_net_coefficient_rows(enet, kept_columns, year, repetition, fold))

    hgb = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + year * 100 + repetition * 10 + fold,
    )
    hgb.fit(train_tree, y_train)
    hgb_pred = hgb.predict(valid_tree)
    regression_frames.append(regression_prediction_frame(base, "hist_gradient_boosting_full", y_valid, hgb_pred))
    regression_metrics.append(score_predictions(y_valid, hgb_pred, "hist_gradient_boosting_full", year, repetition, fold, alpha=np.nan))

    classification_frames = []
    classification_metrics = []
    class_models = [
        ("logistic_full", fit_logistic(train_linear, y_train_binary, config), valid_linear),
        (
            "hist_gradient_boosting_classifier_full",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=31,
                l2_regularization=0.1,
                early_stopping=True,
                random_state=config.random_seed + year * 100 + repetition * 10 + fold,
            ).fit(train_tree, y_train_binary),
            valid_tree,
        ),
    ]
    for model_name, model, x_valid in class_models:
        if hasattr(model, "predict_proba"):
            p_outperform = model.predict_proba(x_valid)[:, 1]
        else:
            p_outperform = model.predict(x_valid)
        y_pred_binary = p_outperform >= 0.5
        classification_frames.append(classification_prediction_frame(base, model_name, y_valid_binary, p_outperform, y_pred_binary))
        classification_metrics.append(score_classification(y_valid_binary, p_outperform, y_pred_binary, model_name, year, repetition, fold))

    return {
        "regression_predictions": pd.concat(regression_frames, ignore_index=True),
        "regression_metrics": regression_metrics,
        "classification_predictions": pd.concat(classification_frames, ignore_index=True),
        "classification_metrics": classification_metrics,
        "coefficients": coefficients,
    }


def preprocess_features(
    x_train: pd.DataFrame,
    x_valid: pd.DataFrame,
    config: ModelSequenceConfig,
    *,
    scale: bool,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_values = x_train.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_values = x_valid.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = train_values.median(axis=0, skipna=True).fillna(0.0)
    train_filled = train_values.fillna(medians)
    valid_filled = valid_values.fillna(medians)
    lower = train_filled.quantile(config.winsorize_lower, axis=0)
    upper = train_filled.quantile(config.winsorize_upper, axis=0)
    train_filled = train_filled.clip(lower=lower, upper=upper, axis=1)
    valid_filled = valid_filled.clip(lower=lower, upper=upper, axis=1)
    stds = train_filled.std(axis=0, ddof=0).replace(0.0, np.nan)
    keep = stds.notna()
    kept_columns = train_filled.columns[keep].tolist()
    train_kept = train_filled[kept_columns]
    valid_kept = valid_filled[kept_columns]
    if scale:
        means = train_kept.mean(axis=0)
        stds = train_kept.std(axis=0, ddof=0).replace(0.0, 1.0)
        train_kept = (train_kept - means) / stds
        valid_kept = (valid_kept - means) / stds
    return train_kept.to_numpy(dtype=float), valid_kept.to_numpy(dtype=float), kept_columns


def fit_elastic_net(x_train: np.ndarray, y_train: np.ndarray, config: ModelSequenceConfig) -> ElasticNetCV:
    cv = KFold(n_splits=min(config.inner_cv_folds, len(y_train)), shuffle=True, random_state=config.random_seed)
    model = ElasticNetCV(
        alphas=list(config.elastic_net_alphas),
        l1_ratio=list(config.elastic_net_l1_ratios),
        cv=cv,
        max_iter=50_000,
        random_state=config.random_seed,
        selection="cyclic",
    )
    model.fit(x_train, y_train)
    return model


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, config: ModelSequenceConfig) -> LogisticRegressionCV:
    cv = KFold(n_splits=min(config.inner_cv_folds, len(y_train)), shuffle=True, random_state=config.random_seed)
    model = LogisticRegressionCV(
        Cs=[0.01, 0.1, 1.0, 10.0],
        penalty="l2",
        solver="lbfgs",
        scoring="balanced_accuracy",
        cv=cv,
        max_iter=5_000,
        random_state=config.random_seed,
    )
    model.fit(x_train, y_train)
    return model


def regression_prediction_frame(base: pd.DataFrame, model_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    out = base.copy()
    out["model"] = model_name
    out["y_true"] = y_true
    out["y_pred"] = y_pred
    out["error"] = y_pred - y_true
    out["predicted_outperform"] = y_pred > 0
    out["actual_outperform"] = y_true > 0
    return out


def classification_prediction_frame(
    base: pd.DataFrame,
    model_name: str,
    y_true: np.ndarray,
    p_outperform: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    out = base.copy()
    out["model"] = model_name
    out["actual_outperform"] = y_true
    out["predicted_probability_outperform"] = p_outperform
    out["predicted_outperform"] = y_pred
    return out


def score_classification(
    y_true: np.ndarray,
    p_outperform: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    year: int,
    repetition: int,
    fold: int,
) -> dict:
    tp = int(np.sum(y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    accuracy = float(np.mean(y_true == y_pred))
    positive_recall = tp / (tp + fn) if (tp + fn) else np.nan
    negative_recall = tn / (tn + fp) if (tn + fp) else np.nan
    balanced_accuracy = float(np.nanmean([positive_recall, negative_recall]))
    precision_outperform = tp / (tp + fp) if (tp + fp) else np.nan
    auc = np.nan
    if len(np.unique(y_true)) == 2 and np.nanstd(p_outperform) > 1e-12:
        auc = float(roc_auc_score(y_true, p_outperform))
    return {
        "prediction_year": year,
        "repetition": repetition,
        "fold": fold,
        "model": model_name,
        "rows": len(y_true),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_outperform": precision_outperform,
        "recall_outperform": positive_recall,
        "auc": auc,
        "positive_rate_actual": float(np.mean(y_true)),
        "positive_rate_predicted": float(np.mean(y_pred)),
    }


def elastic_net_coefficient_rows(model: ElasticNetCV, columns: list[str], year: int, repetition: int, fold: int) -> list[dict]:
    return [
        {
            "prediction_year": year,
            "repetition": repetition,
            "fold": fold,
            "model": "elastic_net_full",
            "feature": feature,
            "standardized_coefficient": float(coef),
            "alpha": float(model.alpha_),
            "l1_ratio": float(model.l1_ratio_),
        }
        for feature, coef in zip(columns, model.coef_, strict=False)
    ]


def summarize_regression_by_year(metrics: pd.DataFrame) -> pd.DataFrame:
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


def summarize_classification_by_year(metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision_outperform",
        "recall_outperform",
        "auc",
        "positive_rate_actual",
        "positive_rate_predicted",
    ]
    return (
        metrics.groupby(["prediction_year", "model"], as_index=False)[metric_columns]
        .agg(["mean", "std"])
        .pipe(flatten_columns)
    )


def summarize_elastic_net_features(coefficients: pd.DataFrame) -> pd.DataFrame:
    if coefficients.empty:
        return pd.DataFrame()
    out = coefficients.groupby(["model", "feature"], as_index=False)["standardized_coefficient"].agg(
        mean_coefficient="mean",
        median_coefficient="median",
        mean_abs_coefficient=lambda x: float(np.mean(np.abs(x))),
        selection_rate=lambda x: float(np.mean(np.abs(x) > 1e-12)),
        sign_consistency=lambda x: float(max(np.mean(x > 0), np.mean(x < 0))),
        fold_count="count",
    )
    return out.sort_values(["model", "selection_rate", "mean_abs_coefficient"], ascending=[True, False, False])


def build_summary(
    config: ModelSequenceConfig,
    df: pd.DataFrame,
    feature_columns: list[str],
    regression_metrics: pd.DataFrame,
    classification_metrics: pd.DataFrame,
    feature_summary: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    regression_overall = (
        regression_metrics.groupby("model")[["mae", "rmse", "r2", "spearman", "directional_accuracy", "top_bottom_spread"]]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )
    classification_overall = (
        classification_metrics.groupby("model")[["accuracy", "balanced_accuracy", "precision_outperform", "recall_outperform", "auc"]]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )
    top_elastic_net_features = (
        feature_summary.head(20)[["feature", "mean_coefficient", "mean_abs_coefficient", "selection_rate", "sign_consistency"]]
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
        "regression_models": ["elastic_net_full", "hist_gradient_boosting_full"],
        "classification_models": ["logistic_full", "hist_gradient_boosting_classifier_full"],
        "regression_overall_metrics_mean": regression_overall,
        "classification_overall_metrics_mean": classification_overall,
        "top_elastic_net_features": top_elastic_net_features,
        "outputs": {name: str(path) for name, path in paths.items()},
    }
