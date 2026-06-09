from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .ridge_experiment import score_predictions
from .model_sequence import score_classification


@dataclass(frozen=True)
class ConfidenceExperimentConfig:
    ridge_predictions_path: str = "experiments/primary_target/ridge_baseline/predictions.csv"
    sequence_regression_predictions_path: str = "experiments/primary_target/model_sequence/regression_predictions.csv"
    sequence_classification_predictions_path: str = "experiments/primary_target/model_sequence/classification_predictions.csv"
    output_dir: str = "experiments/primary_target/confidence_analysis"
    confidence_quantiles: tuple[float, ...] = (0.10, 0.20, 0.30)


def run_confidence_experiment(config: ConfidenceExperimentConfig = ConfidenceExperimentConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ridge = pd.read_csv(config.ridge_predictions_path, dtype={"firm_id": str, "cik": str, "industry_id": str})
    seq_reg = pd.read_csv(config.sequence_regression_predictions_path, dtype={"firm_id": str, "cik": str, "industry_id": str})
    seq_cls = pd.read_csv(config.sequence_classification_predictions_path, dtype={"firm_id": str, "cik": str, "industry_id": str})

    reg_predictions = build_regression_ensembles(ridge, seq_reg)
    cls_predictions = build_classification_ensembles(seq_cls)

    reg_metrics = score_regression_predictions(reg_predictions)
    cls_metrics = score_classification_predictions(cls_predictions)
    reg_confidence = confidence_slices_regression(reg_predictions, config.confidence_quantiles)
    cls_confidence = confidence_slices_classification(cls_predictions, config.confidence_quantiles)

    paths = {
        "regression_predictions": output_dir / "regression_predictions_with_ensembles.csv",
        "classification_predictions": output_dir / "classification_predictions_with_ensembles.csv",
        "regression_metrics_by_fold": output_dir / "regression_metrics_by_fold.csv",
        "classification_metrics_by_fold": output_dir / "classification_metrics_by_fold.csv",
        "regression_confidence_slices": output_dir / "regression_confidence_slices.csv",
        "classification_confidence_slices": output_dir / "classification_confidence_slices.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    reg_predictions.to_csv(paths["regression_predictions"], index=False)
    cls_predictions.to_csv(paths["classification_predictions"], index=False)
    reg_metrics.to_csv(paths["regression_metrics_by_fold"], index=False)
    cls_metrics.to_csv(paths["classification_metrics_by_fold"], index=False)
    reg_confidence.to_csv(paths["regression_confidence_slices"], index=False)
    cls_confidence.to_csv(paths["classification_confidence_slices"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, reg_metrics, cls_metrics, reg_confidence, cls_confidence, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


KEYS = ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "repetition", "fold"]


def build_regression_ensembles(ridge: pd.DataFrame, seq_reg: pd.DataFrame) -> pd.DataFrame:
    keep_ridge = ridge[ridge["model"].isin(["ridge_full", "ridge_size_only"])].copy()
    keep_seq = seq_reg[seq_reg["model"].isin(["elastic_net_full", "hist_gradient_boosting_full"])].copy()
    base = pd.concat([keep_ridge, keep_seq], ignore_index=True, sort=False)
    index_cols = KEYS + ["y_true"]
    wide = base.pivot_table(index=index_cols, columns="model", values="y_pred", aggfunc="first").reset_index()
    model_cols = ["ridge_full", "elastic_net_full", "hist_gradient_boosting_full"]
    wide["ensemble_mean_full"] = wide[model_cols].mean(axis=1)
    wide["ensemble_weighted_rank_full"] = (
        0.20 * wide["ridge_full"].rank(pct=True)
        + 0.30 * wide["elastic_net_full"].rank(pct=True)
        + 0.50 * wide["hist_gradient_boosting_full"].rank(pct=True)
    )
    # Convert rank ensemble back to the target scale within each year/fold using training-free validation distribution.
    # This is only for ranking/confidence diagnostics; error metrics are reported separately and interpreted cautiously.
    wide["ensemble_rank_score_full"] = np.nan
    for _, group in wide.groupby(["prediction_year", "repetition", "fold"], sort=False):
        order = group["ensemble_weighted_rank_full"].rank(method="first").to_numpy()
        hgb_sorted = np.sort(group["hist_gradient_boosting_full"].to_numpy())
        mapped = hgb_sorted[np.clip(order.astype(int) - 1, 0, len(hgb_sorted) - 1)]
        wide.loc[group.index, "ensemble_rank_score_full"] = mapped

    out = []
    for model in ["ridge_full", "ridge_size_only", "elastic_net_full", "hist_gradient_boosting_full", "ensemble_mean_full", "ensemble_rank_score_full"]:
        frame = wide[index_cols].copy()
        frame["model"] = model
        frame["y_pred"] = wide[model]
        frame["error"] = frame["y_pred"] - frame["y_true"]
        frame["predicted_outperform"] = frame["y_pred"] > 0
        frame["actual_outperform"] = frame["y_true"] > 0
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def build_classification_ensembles(seq_cls: pd.DataFrame) -> pd.DataFrame:
    wide = seq_cls.pivot_table(
        index=KEYS + ["actual_outperform"],
        columns="model",
        values="predicted_probability_outperform",
        aggfunc="first",
    ).reset_index()
    wide["ensemble_probability_mean"] = wide[
        ["logistic_full", "hist_gradient_boosting_classifier_full"]
    ].mean(axis=1)
    wide["ensemble_probability_weighted"] = (
        0.35 * wide["logistic_full"] + 0.65 * wide["hist_gradient_boosting_classifier_full"]
    )
    out = []
    for model in [
        "logistic_full",
        "hist_gradient_boosting_classifier_full",
        "ensemble_probability_mean",
        "ensemble_probability_weighted",
    ]:
        frame = wide[KEYS + ["actual_outperform"]].copy()
        frame["model"] = model
        frame["predicted_probability_outperform"] = wide[model]
        frame["predicted_outperform"] = frame["predicted_probability_outperform"] >= 0.5
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def score_regression_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (year, repetition, fold, model), group in predictions.groupby(["prediction_year", "repetition", "fold", "model"]):
        rows.append(
            score_predictions(
                group["y_true"].to_numpy(dtype=float),
                group["y_pred"].to_numpy(dtype=float),
                model,
                int(year),
                int(repetition),
                int(fold),
                alpha=np.nan,
            )
        )
    return pd.DataFrame(rows)


def score_classification_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (year, repetition, fold, model), group in predictions.groupby(["prediction_year", "repetition", "fold", "model"]):
        rows.append(
            score_classification(
                group["actual_outperform"].to_numpy(dtype=bool),
                group["predicted_probability_outperform"].to_numpy(dtype=float),
                group["predicted_outperform"].to_numpy(dtype=bool),
                model,
                int(year),
                int(repetition),
                int(fold),
            )
        )
    return pd.DataFrame(rows)


def confidence_slices_regression(predictions: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
    rows = []
    for (year, repetition, fold, model), group in predictions.groupby(["prediction_year", "repetition", "fold", "model"]):
        group = group.copy()
        for q in quantiles:
            n = max(1, int(np.ceil(len(group) * q)))
            ranked = group.sort_values("y_pred")
            bottom = ranked.head(n)
            top = ranked.tail(n)
            selected = pd.concat([bottom.assign(slice="bottom"), top.assign(slice="top")], ignore_index=True)
            rows.append({
                "prediction_year": int(year),
                "repetition": int(repetition),
                "fold": int(fold),
                "model": model,
                "quantile": q,
                "selected_rows": len(selected),
                "coverage_share": len(selected) / len(group),
                "top_actual_mean": float(top["y_true"].mean()),
                "bottom_actual_mean": float(bottom["y_true"].mean()),
                "top_bottom_spread": float(top["y_true"].mean() - bottom["y_true"].mean()),
                "top_outperform_rate": float((top["y_true"] > 0).mean()),
                "bottom_outperform_rate": float((bottom["y_true"] > 0).mean()),
                "confidence_directional_accuracy": float(np.mean(selected["predicted_outperform"] == selected["actual_outperform"])),
            })
    return pd.DataFrame(rows)


def confidence_slices_classification(predictions: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
    rows = []
    for (year, repetition, fold, model), group in predictions.groupby(["prediction_year", "repetition", "fold", "model"]):
        group = group.copy()
        group["confidence"] = np.abs(group["predicted_probability_outperform"] - 0.5)
        for q in quantiles:
            n = max(1, int(np.ceil(len(group) * q)))
            selected = group.sort_values("confidence", ascending=False).head(n)
            top_prob = group.sort_values("predicted_probability_outperform", ascending=False).head(n)
            bottom_prob = group.sort_values("predicted_probability_outperform").head(n)
            rows.append({
                "prediction_year": int(year),
                "repetition": int(repetition),
                "fold": int(fold),
                "model": model,
                "quantile": q,
                "selected_rows": len(selected),
                "coverage_share": len(selected) / len(group),
                "confidence_accuracy": float(np.mean(selected["predicted_outperform"] == selected["actual_outperform"])),
                "confidence_balanced_accuracy": balanced_accuracy(selected["actual_outperform"], selected["predicted_outperform"]),
                "top_probability_actual_outperform_rate": float(top_prob["actual_outperform"].mean()),
                "bottom_probability_actual_outperform_rate": float(bottom_prob["actual_outperform"].mean()),
                "top_bottom_outperform_rate_spread": float(top_prob["actual_outperform"].mean() - bottom_prob["actual_outperform"].mean()),
                "mean_confidence": float(selected["confidence"].mean()),
            })
    return pd.DataFrame(rows)


def balanced_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    y_true = y_true.to_numpy(dtype=bool)
    y_pred = y_pred.to_numpy(dtype=bool)
    positive_recall = np.mean(y_pred[y_true]) if np.any(y_true) else np.nan
    negative_recall = np.mean(~y_pred[~y_true]) if np.any(~y_true) else np.nan
    return float(np.nanmean([positive_recall, negative_recall]))


def build_summary(
    config: ConfidenceExperimentConfig,
    reg_metrics: pd.DataFrame,
    cls_metrics: pd.DataFrame,
    reg_confidence: pd.DataFrame,
    cls_confidence: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    reg_overall = reg_metrics.groupby("model")[["mae", "rmse", "r2", "spearman", "directional_accuracy", "top_bottom_spread"]].mean()
    cls_overall = cls_metrics.groupby("model")[["accuracy", "balanced_accuracy", "precision_outperform", "recall_outperform", "auc"]].mean()
    reg_conf = reg_confidence.groupby(["model", "quantile"])[
        ["top_bottom_spread", "top_outperform_rate", "bottom_outperform_rate", "confidence_directional_accuracy"]
    ].mean()
    cls_conf = cls_confidence.groupby(["model", "quantile"])[
        ["confidence_accuracy", "confidence_balanced_accuracy", "top_probability_actual_outperform_rate", "bottom_probability_actual_outperform_rate", "top_bottom_outperform_rate_spread"]
    ].mean()
    return {
        "output_dir": config.output_dir,
        "confidence_quantiles": list(config.confidence_quantiles),
        "regression_overall_metrics_mean": reg_overall.reset_index().to_dict(orient="records"),
        "classification_overall_metrics_mean": cls_overall.reset_index().to_dict(orient="records"),
        "regression_confidence_mean": reg_conf.reset_index().to_dict(orient="records"),
        "classification_confidence_mean": cls_conf.reset_index().to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }

