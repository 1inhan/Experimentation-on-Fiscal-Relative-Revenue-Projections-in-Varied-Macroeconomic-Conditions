from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import KFold

from .model_sequence import ModelSequenceConfig, preprocess_features
from .ridge_experiment import select_feature_columns


@dataclass(frozen=True)
class ThreeClassConfig:
    dataset_path: str = "data/processed/independent_year_size_adjusted_quality_filtered.csv"
    split_path: str = "experiments/size_adjusted_target/split_design/cv_fold_assignments.csv"
    output_dir: str = "experiments/size_adjusted_target/three_class"
    target_column: str = "target_size_adjusted_industry_relative_growth"
    split_method: str = "industry_stratified_mmd"
    near_expected_band: float = 0.25
    inner_cv_folds: int = 5
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99


LABELS = ["underperform", "near_expected", "outperform"]
LABEL_TO_INT = {label: idx for idx, label in enumerate(LABELS)}
INT_TO_LABEL = {idx: label for label, idx in LABEL_TO_INT.items()}


def run_three_class_experiment(config: ThreeClassConfig = ThreeClassConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str})
    splits = pd.read_csv(config.split_path, dtype={"firm_id": str, "industry_id": str})
    splits = splits[splits["method"] == config.split_method].copy()
    feature_columns = select_feature_columns(df, target_column=config.target_column)
    predictions = []
    metrics = []

    for year in sorted(df["prediction_year"].unique()):
        year_df = df[df["prediction_year"] == year].copy().reset_index(drop=True)
        year_splits = splits[splits["prediction_year"] == year].copy()
        merged = year_df.merge(
            year_splits[["firm_id", "prediction_year", "repetition", "fold"]],
            on=["firm_id", "prediction_year"],
            how="inner",
            validate="one_to_many",
        )
        for repetition in sorted(merged["repetition"].unique()):
            rep_df = merged[merged["repetition"] == repetition].copy().reset_index(drop=True)
            for fold in sorted(rep_df["fold"].unique()):
                train = rep_df[rep_df["fold"] != fold].copy()
                valid = rep_df[rep_df["fold"] == fold].copy()
                result = fit_three_class_fold(train, valid, feature_columns, int(year), int(repetition), int(fold), config)
                predictions.append(result["predictions"])
                metrics.extend(result["metrics"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_df = pd.DataFrame(metrics)
    by_year = summarize_by_year(metrics_df)
    confidence = confidence_slices(predictions_df)
    paths = {
        "predictions": output_dir / "predictions.csv",
        "metrics_by_fold": output_dir / "metrics_by_fold.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_df.to_csv(paths["metrics_by_fold"], index=False)
    by_year.to_csv(paths["metrics_by_year"], index=False)
    confidence.to_csv(paths["confidence_slices"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = build_summary(config, df, metrics_df, confidence, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def fit_three_class_fold(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    feature_columns: list[str],
    year: int,
    repetition: int,
    fold: int,
    config: ThreeClassConfig,
) -> dict:
    model_config = ModelSequenceConfig(
        dataset_path=config.dataset_path,
        split_path=config.split_path,
        output_dir=config.output_dir,
        target_column=config.target_column,
        split_method=config.split_method,
        inner_cv_folds=config.inner_cv_folds,
        random_seed=config.random_seed,
        winsorize_lower=config.winsorize_lower,
        winsorize_upper=config.winsorize_upper,
    )
    y_train_label = target_to_label(train[config.target_column], config.near_expected_band)
    y_valid_label = target_to_label(valid[config.target_column], config.near_expected_band)
    y_train = np.array([LABEL_TO_INT[x] for x in y_train_label])
    y_valid = np.array([LABEL_TO_INT[x] for x in y_valid_label])
    train_linear, valid_linear, _ = preprocess_features(train[feature_columns], valid[feature_columns], model_config, scale=True)
    train_tree, valid_tree, _ = preprocess_features(train[feature_columns], valid[feature_columns], model_config, scale=False)

    base = valid[["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "fold"]].copy()
    base["repetition"] = repetition
    base["target_value"] = valid[config.target_column].to_numpy(dtype=float)
    base["actual_class"] = y_valid_label.to_numpy()

    models = [
        ("logistic_multiclass", fit_logistic(train_linear, y_train, config), valid_linear),
        ("hist_gradient_boosting_multiclass", fit_hgb(train_tree, y_train, year, repetition, fold, config), valid_tree),
    ]
    frames = []
    metrics = []
    for model_name, model, x_valid in models:
        proba = model.predict_proba(x_valid)
        pred = proba.argmax(axis=1)
        frame = base.copy()
        frame["model"] = model_name
        frame["predicted_class"] = [INT_TO_LABEL[int(x)] for x in pred]
        for idx, label in enumerate(LABELS):
            frame[f"prob_{label}"] = proba[:, idx]
        frame["confidence"] = proba.max(axis=1)
        frames.append(frame)
        metrics.append(score_multiclass(y_valid, pred, proba, model_name, year, repetition, fold))
    return {"predictions": pd.concat(frames, ignore_index=True), "metrics": metrics}


def target_to_label(target: pd.Series, band: float) -> pd.Series:
    values = pd.to_numeric(target, errors="coerce")
    return pd.Series(
        np.select(
            [values < -band, values > band],
            ["underperform", "outperform"],
            default="near_expected",
        ),
        index=target.index,
    )


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, config: ThreeClassConfig) -> LogisticRegressionCV:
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


def fit_hgb(x_train: np.ndarray, y_train: np.ndarray, year: int, repetition: int, fold: int, config: ThreeClassConfig):
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + year * 100 + repetition * 10 + fold,
    )
    model.fit(x_train, y_train)
    return model


def score_multiclass(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray, model: str, year: int, repetition: int, fold: int) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        zero_division=0,
    )
    out = {
        "prediction_year": year,
        "repetition": repetition,
        "fold": fold,
        "model": model,
        "rows": len(y_true),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mean_confidence": float(proba.max(axis=1).mean()),
    }
    for idx, label in enumerate(LABELS):
        out[f"precision_{label}"] = float(precision[idx])
        out[f"recall_{label}"] = float(recall[idx])
        out[f"f1_{label}"] = float(f1[idx])
        out[f"support_{label}"] = int(support[idx])
    return out


def summarize_by_year(metrics: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in metrics.columns if c not in {"prediction_year", "repetition", "fold", "model"}]
    return metrics.groupby(["prediction_year", "model"], as_index=False)[cols].agg(["mean", "std"]).pipe(flatten)


def flatten(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = ["_".join([str(p) for p in col if p]) for col in df.columns.to_flat_index()]
    return df.reset_index()


def confidence_slices(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, year, repetition, fold), group in predictions.groupby(["model", "prediction_year", "repetition", "fold"]):
        for quantile in [0.10, 0.20, 0.30]:
            n = max(1, int(np.ceil(len(group) * quantile)))
            selected = group.sort_values("confidence", ascending=False).head(n)
            rows.append({
                "model": model,
                "prediction_year": int(year),
                "repetition": int(repetition),
                "fold": int(fold),
                "quantile": quantile,
                "rows": len(selected),
                "accuracy": float(np.mean(selected["actual_class"] == selected["predicted_class"])),
                "near_expected_prediction_share": float(np.mean(selected["predicted_class"] == "near_expected")),
                "outperform_prediction_share": float(np.mean(selected["predicted_class"] == "outperform")),
                "underperform_prediction_share": float(np.mean(selected["predicted_class"] == "underperform")),
            })
    return pd.DataFrame(rows)


def build_summary(config: ThreeClassConfig, df: pd.DataFrame, metrics: pd.DataFrame, confidence: pd.DataFrame, paths: dict[str, Path]) -> dict:
    overall = metrics.groupby("model")[
        [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "precision_underperform",
            "precision_near_expected",
            "precision_outperform",
            "recall_underperform",
            "recall_near_expected",
            "recall_outperform",
        ]
    ].mean().reset_index()
    conf = confidence.groupby(["model", "quantile"])[["accuracy", "near_expected_prediction_share", "outperform_prediction_share", "underperform_prediction_share"]].mean().reset_index()
    counts = target_to_label(df[config.target_column], config.near_expected_band).value_counts().to_dict()
    return {
        "dataset_path": config.dataset_path,
        "split_path": config.split_path,
        "output_dir": config.output_dir,
        "target_column": config.target_column,
        "near_expected_math_definition": f"near_expected if abs({config.target_column}) <= {config.near_expected_band}",
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "overall_metrics_mean": overall.to_dict(orient="records"),
        "confidence_metrics_mean": conf.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
