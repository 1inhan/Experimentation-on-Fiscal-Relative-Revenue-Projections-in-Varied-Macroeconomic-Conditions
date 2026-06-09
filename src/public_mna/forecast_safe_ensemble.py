from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from .pooled_macro_experiment import classification_metrics_from_frame, summarize_confidence_slices, summarize_group_metrics


KEY_COLUMNS = ["firm_id", "prediction_year"]
BASE_COLUMNS = [
    "firm_id",
    "cik",
    "company_name",
    "prediction_year",
    "feature_year",
    "industry_id",
    "sic",
    "sic_2",
    "sic_3",
    "target_primary_industry_relative_growth",
    "actual_outperform",
]


@dataclass(frozen=True)
class ForecastSafeEnsembleConfig:
    output_dir: str = "experiments/experiment_13_forecast_safe_ensemble"
    export_dir: str = "export"
    exp7_predictions: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    exp5_predictions: str = "experiments/experiment_5_temporal_validation/classification_predictions.csv"
    exp9_predictions: str = "experiments/experiment_9_one_year_transfer_firm_only/classification_predictions.csv"
    exp12_predictions: str = "experiments/experiment_12_transfer_gap_weighting/classification_predictions.csv"
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_meta_train_years: int = 2
    random_seed: int = 2026


def run_forecast_safe_ensemble(config: ForecastSafeEnsembleConfig = ForecastSafeEnsembleConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_macro = try_build_clean_macro_component_frame(config)
    if clean_macro is None:
        raise ValueError("Could not build clean macro-only component frame.")
    clean_macro_results = run_panel(
        clean_macro,
        component_columns=[
            "full_history_macro_model",
            "recency_weighted_macro_model",
        ],
        panel_name="clean_macro_only_2023_2024",
        config=config,
        start_year=max(config.start_test_year, 2023),
    )
    paths = {
        "aligned_components": output_dir / "aligned_components.csv",
        "ensemble_predictions": output_dir / "ensemble_predictions.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "weights_by_year": output_dir / "weights_by_year.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    clean_macro.to_csv(paths["aligned_components"], index=False)
    clean_macro_results["predictions"].to_csv(paths["ensemble_predictions"], index=False)
    clean_macro_results["metrics_by_model"].to_csv(paths["metrics_by_model"], index=False)
    clean_macro_results["metrics_by_year"].to_csv(paths["metrics_by_year"], index=False)
    clean_macro_results["confidence_slices"].to_csv(paths["confidence_slices"], index=False)
    clean_macro_results["weights_by_year"].to_csv(paths["weights_by_year"], index=False)

    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = build_summary(config, paths, clean_macro_results)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def build_core_component_frame(config: ForecastSafeEnsembleConfig) -> pd.DataFrame:
    frames = [
        load_component(config.exp7_predictions, "exp7_walk_forward"),
        load_component(
            config.exp5_predictions,
            "exp5_expanding_hgb",
            method="expanding_window",
            model="hgb_temporal_macro_interactions",
        ),
        load_component(
            config.exp5_predictions,
            "exp5_rolling3_hgb",
            method="rolling_3yr",
            model="hgb_temporal_macro_interactions",
        ),
        load_component(
            config.exp9_predictions,
            "exp9_one_year_firm_only",
            method="one_year_transfer_firm_only",
            model="hgb_one_year_transfer_firm_only",
        ),
    ]
    return inner_join_components(frames)


def try_build_exp12_component_frame(core: pd.DataFrame, config: ForecastSafeEnsembleConfig) -> pd.DataFrame | None:
    path = Path(config.exp12_predictions)
    if not path.exists():
        return None
    exp12 = load_component(
        config.exp12_predictions,
        "exp12_recency_selected",
        method="expanding_transfer_gap_weighting",
        model="hgb_recency_weighted_selected",
    )
    out = core.merge(exp12[KEY_COLUMNS + ["exp12_recency_selected"]], on=KEY_COLUMNS, how="inner")
    if out["prediction_year"].nunique() < config.min_meta_train_years + 1:
        return None
    return out


def try_build_clean_macro_component_frame(config: ForecastSafeEnsembleConfig) -> pd.DataFrame | None:
    path = Path(config.exp12_predictions)
    if not path.exists():
        return None
    frames = [
        load_component(config.exp7_predictions, "full_history_macro_model"),
        load_component(
            config.exp12_predictions,
            "recency_weighted_macro_model",
            method="expanding_transfer_gap_weighting",
            model="hgb_recency_weighted_selected",
        ),
    ]
    out = inner_join_components(frames)
    if out["prediction_year"].nunique() < config.min_meta_train_years + 1:
        return None
    return out


def load_component(path: str, component_name: str, method: str | None = None, model: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    if method is not None and "method" in df.columns:
        df = df[df["method"] == method].copy()
    if model is not None:
        df = df[df["model"] == model].copy()
    keep = [column for column in BASE_COLUMNS if column in df.columns]
    out = df[keep + ["predicted_probability_outperform"]].copy()
    out = out.rename(columns={"predicted_probability_outperform": component_name})
    out["actual_outperform"] = out["actual_outperform"].astype(bool)
    out = out.drop_duplicates(KEY_COLUMNS)
    return out


def inner_join_components(frames: list[pd.DataFrame]) -> pd.DataFrame:
    base = frames[0].copy()
    for frame in frames[1:]:
        value_columns = [column for column in frame.columns if column not in BASE_COLUMNS]
        base = base.merge(frame[KEY_COLUMNS + value_columns], on=KEY_COLUMNS, how="inner")
    return base.sort_values(["prediction_year", "firm_id"]).reset_index(drop=True)


def run_panel(
    aligned: pd.DataFrame,
    component_columns: list[str],
    panel_name: str,
    config: ForecastSafeEnsembleConfig,
    start_year: int | None = None,
) -> dict:
    start_year = config.start_test_year if start_year is None else start_year
    years = [
        int(year)
        for year in sorted(aligned["prediction_year"].unique())
        if start_year <= int(year) <= config.end_test_year
        and len([prior for prior in aligned["prediction_year"].unique() if int(prior) < int(year)]) >= config.min_meta_train_years
    ]
    predictions = []
    weights = []
    for year in years:
        prior = aligned[aligned["prediction_year"] < year].copy()
        test = aligned[aligned["prediction_year"] == year].copy()
        if prior["prediction_year"].nunique() < config.min_meta_train_years or test.empty:
            continue
        year_predictions, year_weights = predict_one_year(prior, test, component_columns, panel_name, year, config)
        predictions.append(year_predictions)
        weights.extend(year_weights)
    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_by_model = summarize_group_metrics(predictions_df, ["panel", "model"])
    metrics_by_year = summarize_group_metrics(predictions_df, ["panel", "model", "prediction_year"])
    confidence = summarize_confidence_slices(predictions_df, by=["panel", "model"])
    confidence_by_year = summarize_confidence_slices(predictions_df, by=["panel", "model", "prediction_year"])
    return {
        "predictions": predictions_df,
        "metrics_by_model": metrics_by_model,
        "metrics_by_year": metrics_by_year,
        "confidence_slices": confidence,
        "confidence_slices_by_year": confidence_by_year,
        "weights_by_year": pd.DataFrame(weights),
    }


def predict_one_year(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    component_columns: list[str],
    panel_name: str,
    year: int,
    config: ForecastSafeEnsembleConfig,
) -> tuple[pd.DataFrame, list[dict]]:
    y_prior = prior["actual_outperform"].to_numpy(dtype=bool)
    y_test = test["actual_outperform"].to_numpy(dtype=bool)
    rows = []
    weight_rows = []

    for component in component_columns:
        rows.append(make_prediction_frame(test, panel_name, component, test[component].to_numpy(dtype=float)))

    equal_probability = test[component_columns].mean(axis=1).to_numpy(dtype=float)
    rows.append(make_prediction_frame(test, panel_name, "ensemble_equal_mean", equal_probability))
    weight_rows.extend(weight_row(panel_name, year, "ensemble_equal_mean", component_columns, np.repeat(1 / len(component_columns), len(component_columns))))

    top10_scores = np.array([top_slice_precision(prior[column].to_numpy(dtype=float), y_prior, 0.10) for column in component_columns])
    top10_weights = positive_skill_weights(top10_scores)
    rows.append(make_prediction_frame(test, panel_name, "ensemble_prior_top10_weighted", np.dot(test[component_columns], top10_weights)))
    weight_rows.extend(weight_row(panel_name, year, "ensemble_prior_top10_weighted", component_columns, top10_weights, top10_scores))

    loss_scores = np.array([safe_log_loss(y_prior, prior[column].to_numpy(dtype=float)) for column in component_columns])
    loss_weights = inverse_loss_weights(loss_scores)
    rows.append(make_prediction_frame(test, panel_name, "ensemble_prior_logloss_weighted", np.dot(test[component_columns], loss_weights)))
    weight_rows.extend(weight_row(panel_name, year, "ensemble_prior_logloss_weighted", component_columns, loss_weights, loss_scores))

    rank_probability = rank_average_probability(test, component_columns)
    rows.append(make_prediction_frame(test, panel_name, "ensemble_rank_average", rank_probability))
    weight_rows.extend(weight_row(panel_name, year, "ensemble_rank_average", component_columns, np.repeat(1 / len(component_columns), len(component_columns))))

    stacked_probability, stack_weights = logistic_stack(prior, test, component_columns, year, config)
    rows.append(make_prediction_frame(test, panel_name, "stacker_logistic_prior_years", stacked_probability))
    weight_rows.extend(weight_row(panel_name, year, "stacker_logistic_prior_years", component_columns, stack_weights))

    return pd.concat(rows, ignore_index=True), weight_rows


def make_prediction_frame(test: pd.DataFrame, panel_name: str, model_name: str, probability: np.ndarray) -> pd.DataFrame:
    base = test[[column for column in BASE_COLUMNS if column in test.columns]].copy()
    probability = np.clip(probability.astype(float), 1e-6, 1 - 1e-6)
    base["panel"] = panel_name
    base["model"] = model_name
    base["predicted_probability_outperform"] = probability
    base["predicted_outperform"] = probability >= 0.5
    base["confidence_distance_from_50"] = np.abs(probability - 0.5)
    return base


def top_slice_precision(probability: np.ndarray, y: np.ndarray, share: float) -> float:
    n = max(1, int(math.ceil(len(probability) * share)))
    selected = np.argsort(probability)[-n:]
    return float(np.mean(y[selected]))


def safe_log_loss(y: np.ndarray, probability: np.ndarray) -> float:
    return float(log_loss(y, np.clip(probability, 1e-6, 1 - 1e-6), labels=[False, True]))


def positive_skill_weights(scores: np.ndarray) -> np.ndarray:
    skill = np.clip(scores - 0.5, 0, None) + 0.01
    return skill / skill.sum()


def inverse_loss_weights(losses: np.ndarray) -> np.ndarray:
    weights = 1 / np.clip(losses, 1e-6, None)
    return weights / weights.sum()


def rank_average_probability(test: pd.DataFrame, component_columns: list[str]) -> np.ndarray:
    ranks = [test[column].rank(method="average", pct=True).to_numpy(dtype=float) for column in component_columns]
    return np.mean(np.vstack(ranks), axis=0)


def logistic_stack(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    component_columns: list[str],
    year: int,
    config: ForecastSafeEnsembleConfig,
) -> tuple[np.ndarray, np.ndarray]:
    model = LogisticRegression(
        C=0.5,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=5_000,
        random_state=config.random_seed + year,
    )
    model.fit(prior[component_columns], prior["actual_outperform"].to_numpy(dtype=bool))
    probability = model.predict_proba(test[component_columns])[:, 1]
    return probability, model.coef_[0].astype(float)


def weight_row(
    panel_name: str,
    year: int,
    method: str,
    component_columns: list[str],
    weights: np.ndarray,
    score_basis: np.ndarray | None = None,
) -> list[dict]:
    rows = []
    score_basis = np.repeat(np.nan, len(component_columns)) if score_basis is None else score_basis
    for component, weight, score in zip(component_columns, weights, score_basis, strict=False):
        rows.append(
            {
                "panel": panel_name,
                "prediction_year": int(year),
                "ensemble_method": method,
                "component": component,
                "weight_or_coefficient": float(weight),
                "prior_score_basis": float(score) if not pd.isna(score) else np.nan,
            }
        )
    return rows


def build_summary(
    config: ForecastSafeEnsembleConfig,
    paths: dict[str, Path],
    clean_macro_results: dict,
) -> dict:
    top10 = clean_macro_results["confidence_slices"]
    top10 = top10[top10["slice"] == "top_10pct_predicted_probability"].copy()
    best_top10 = top10.sort_values("actual_outperform_rate", ascending=False).head(10)
    summary = {
        "experiment": "experiment_13_forecast_safe_ensemble",
        "design": (
            "Clean forecast-safe ensemble over two conceptually distinct future-holdout macro models. "
            "For each test year, ensemble weights and logistic stacker are learned only from earlier holdout years."
        ),
        "config": asdict(config),
        "models_by_top10_precision": best_top10.to_dict(orient="records"),
        "metrics_by_model": clean_macro_results["metrics_by_model"].to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    return summary


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_13_forecast_safe_ensemble"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp13_{path.name}")
