from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .model_sequence import preprocess_features, score_classification
from .one_year_transfer_experiment import OneYearTransferConfig, build_firm_only_feature_frame
from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET


@dataclass(frozen=True)
class OneYearTransferTuningConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    baseline_predictions_path: str = "experiments/experiment_9_one_year_transfer_firm_only/classification_predictions.csv"
    output_dir: str = "experiments/experiment_14_one_year_transfer_hyperparameter_tuning"
    export_dir: str = "export"
    target_column: str = TARGET
    start_test_year: int = 2014
    end_test_year: int = 2024
    min_tuning_validation_years: int = 2
    selection_metric: str = "top10_precision"
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    include_industry_dummies: bool = True


def run_one_year_transfer_tuning(config: OneYearTransferTuningConfig = OneYearTransferTuningConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0
    feature_config = OneYearTransferConfig(
        dataset_path=config.dataset_path,
        output_dir=config.output_dir,
        target_column=config.target_column,
        random_seed=config.random_seed,
        winsorize_lower=config.winsorize_lower,
        winsorize_upper=config.winsorize_upper,
        include_industry_dummies=config.include_industry_dummies,
    )
    feature_frame, feature_columns, metadata = build_firm_only_feature_frame(df, feature_config)
    candidates = build_hgb_candidates()
    years = sorted(int(year) for year in df["prediction_year"].unique())
    test_years = [
        year
        for year in years
        if config.start_test_year <= year <= config.end_test_year
        and year - 1 in years
        and len([prior for prior in years if 2012 <= prior < year]) >= config.min_tuning_validation_years
    ]
    if not test_years:
        raise ValueError("No eligible tuned one-year-transfer test years.")

    predictions = []
    metrics = []
    selected_rows = []
    diagnostics = []
    for test_year in test_years:
        result = fit_tuned_year(df, feature_frame, feature_columns, candidates, test_year, config)
        predictions.append(result["predictions"])
        metrics.append(result["metrics"])
        selected_rows.append(result["selected"])
        diagnostics.extend(result["diagnostics"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    baseline_df = load_baseline(config, test_years)
    comparison_predictions = pd.concat([baseline_df, predictions_df], ignore_index=True)
    metrics_by_split = pd.DataFrame(metrics)
    selected_df = pd.DataFrame(selected_rows)
    diagnostics_df = pd.DataFrame(diagnostics)
    metrics_by_model = summarize_group_metrics(comparison_predictions, ["model", "method"])
    metrics_by_year = summarize_group_metrics(comparison_predictions, ["model", "method", "prediction_year"])
    metrics_by_industry = summarize_group_metrics(comparison_predictions, ["model", "method", "industry_id"])
    confidence = summarize_confidence_slices(comparison_predictions, by=["model", "method"])
    confidence_by_year = summarize_confidence_slices(comparison_predictions, by=["model", "method", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "baseline_vs_tuned_predictions": output_dir / "baseline_vs_tuned_predictions.csv",
        "metrics_by_split": output_dir / "metrics_by_split.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "metrics_by_industry": output_dir / "metrics_by_industry.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "selected_hyperparameters": output_dir / "selected_hyperparameters_by_year.csv",
        "candidate_diagnostics": output_dir / "candidate_diagnostics.csv",
        "feature_metadata": output_dir / "feature_metadata.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    comparison_predictions.to_csv(paths["baseline_vs_tuned_predictions"], index=False)
    metrics_by_split.to_csv(paths["metrics_by_split"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    metrics_by_industry.to_csv(paths["metrics_by_industry"], index=False)
    confidence.to_csv(paths["confidence_slices"], index=False)
    confidence_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    selected_df.to_csv(paths["selected_hyperparameters"], index=False)
    diagnostics_df.to_csv(paths["candidate_diagnostics"], index=False)
    paths["feature_metadata"].write_text(json.dumps(metadata, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = build_summary(config, test_years, metrics_by_model, confidence, selected_df, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def build_hgb_candidates() -> list[dict]:
    rows = []
    for learning_rate, max_leaf_nodes, l2_regularization, min_samples_leaf, max_iter in product(
        (0.03, 0.05, 0.08),
        (15, 31, 63),
        (0.0, 0.1, 1.0),
        (20, 50),
        (200, 350),
    ):
        rows.append(
            {
                "learning_rate": learning_rate,
                "max_leaf_nodes": max_leaf_nodes,
                "l2_regularization": l2_regularization,
                "min_samples_leaf": min_samples_leaf,
                "max_iter": max_iter,
            }
        )
    return rows


def fit_tuned_year(
    df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    candidates: list[dict],
    test_year: int,
    config: OneYearTransferTuningConfig,
) -> dict:
    tuning_years = [year for year in sorted(int(y) for y in df["prediction_year"].unique()) if 2012 <= year < test_year]
    diagnostics = []
    for candidate_id, candidate in enumerate(candidates):
        scores = []
        for validation_year in tuning_years:
            train_year = validation_year - 1
            train_idx = np.flatnonzero((df["prediction_year"] == train_year).to_numpy())
            valid_idx = np.flatnonzero((df["prediction_year"] == validation_year).to_numpy())
            if len(train_idx) == 0 or len(valid_idx) == 0:
                continue
            probability, y_valid = fit_predict(df, feature_frame, feature_columns, train_idx, valid_idx, validation_year, candidate, config)
            row = score_probability(probability, y_valid)
            row.update({"candidate_id": candidate_id, "test_year": test_year, "validation_year": validation_year, **candidate})
            diagnostics.append(row)
            scores.append(row[config.selection_metric])
        if scores:
            diagnostics.append(
                {
                    "candidate_id": candidate_id,
                    "test_year": test_year,
                    "validation_year": "mean",
                    config.selection_metric: float(np.mean(scores)),
                    **candidate,
                }
            )
    means = [row for row in diagnostics if row.get("test_year") == test_year and row.get("validation_year") == "mean"]
    best = max(means, key=lambda row: row[config.selection_metric])
    best_candidate = {key: best[key] for key in ["learning_rate", "max_leaf_nodes", "l2_regularization", "min_samples_leaf", "max_iter"]}

    train_idx = np.flatnonzero((df["prediction_year"] == test_year - 1).to_numpy())
    valid_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
    probability, y_valid = fit_predict(df, feature_frame, feature_columns, train_idx, valid_idx, test_year, best_candidate, config)
    base = prediction_base(df.iloc[valid_idx].copy(), test_year, best_candidate, config)
    predictions = prediction_frame(base, "hgb_one_year_transfer_tuned", y_valid, probability)
    metrics = score_classification(y_valid, probability, probability >= 0.5, "hgb_one_year_transfer_tuned", test_year, 0, test_year)
    metrics.update(
        {
            "method": "one_year_transfer_hyperparameter_tuned",
            "train_prediction_year": int(test_year - 1),
            "test_prediction_year": int(test_year),
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(valid_idx)),
            **best_candidate,
        }
    )
    selected = {
        "test_year": int(test_year),
        "selection_metric": config.selection_metric,
        "selection_score": float(best[config.selection_metric]),
        "tuning_validation_years": tuning_years,
        **best_candidate,
    }
    return {"predictions": predictions, "metrics": metrics, "selected": selected, "diagnostics": diagnostics}


def fit_predict(
    df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    year: int,
    params: dict,
    config: OneYearTransferTuningConfig,
) -> tuple[np.ndarray, np.ndarray]:
    train_tree, valid_tree, _ = preprocess_features(
        feature_frame.iloc[train_idx][feature_columns],
        feature_frame.iloc[valid_idx][feature_columns],
        config,
        scale=False,
    )
    y_all = df["actual_outperform"].to_numpy(dtype=bool)
    model = HistGradientBoostingClassifier(
        learning_rate=float(params["learning_rate"]),
        max_iter=int(params["max_iter"]),
        max_leaf_nodes=int(params["max_leaf_nodes"]),
        l2_regularization=float(params["l2_regularization"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        early_stopping=True,
        random_state=config.random_seed + int(year),
    )
    model.fit(train_tree, y_all[train_idx])
    return model.predict_proba(valid_tree)[:, 1], y_all[valid_idx]


def score_probability(probability: np.ndarray, y: np.ndarray) -> dict:
    n = max(1, int(np.ceil(len(probability) * 0.10)))
    top = np.argsort(probability)[-n:]
    return {
        "top10_precision": float(np.mean(y[top])),
        "accuracy": float(np.mean((probability >= 0.5) == y)),
    }


def prediction_base(valid_df: pd.DataFrame, test_year: int, params: dict, config: OneYearTransferTuningConfig) -> pd.DataFrame:
    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["method"] = "one_year_transfer_hyperparameter_tuned"
    base["train_prediction_year"] = int(test_year - 1)
    base["test_prediction_year"] = int(test_year)
    base["repetition"] = 0
    base["fold"] = int(test_year)
    for key, value in params.items():
        base[key] = value
    return base


def load_baseline(config: OneYearTransferTuningConfig, test_years: list[int]) -> pd.DataFrame:
    baseline = pd.read_csv(config.baseline_predictions_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    baseline = baseline[baseline["prediction_year"].isin(test_years)].copy()
    baseline["actual_outperform"] = baseline["actual_outperform"].astype(bool)
    baseline["model"] = "hgb_one_year_transfer_default"
    return baseline


def build_summary(
    config: OneYearTransferTuningConfig,
    test_years: list[int],
    metrics_by_model: pd.DataFrame,
    confidence: pd.DataFrame,
    selected: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    top10 = confidence[confidence["slice"] == "top_10pct_predicted_probability"].copy()
    return {
        "experiment": "experiment_14_one_year_transfer_hyperparameter_tuning",
        "design": (
            "Forecast-safe hyperparameter tuning for Exp9. For each test year, candidate HGB settings are selected "
            "using only earlier one-year-transfer validation years; final fit uses only the immediately previous year."
        ),
        "test_years": test_years,
        "config": asdict(config),
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "top10_confidence": top10.to_dict(orient="records"),
        "selected_hyperparameters": selected.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_14_one_year_transfer_hyperparameter_tuning"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp14_{path.name}")
