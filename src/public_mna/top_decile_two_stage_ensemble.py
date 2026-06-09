from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .diverse_model_ensemble import build_diverse_component_frame
from .forecast_safe_ensemble import make_prediction_frame
from .pooled_macro_experiment import summarize_confidence_slices, summarize_group_metrics


@dataclass(frozen=True)
class TopDecileTwoStageConfig:
    output_dir: str = "experiments/experiment_16_top_decile_two_stage_ensemble"
    export_dir: str = "export"
    full_history_predictions: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    model_zoo_predictions: str = "experiments/experiment_6_temporal_model_zoo/classification_predictions.csv"
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_meta_train_years: int = 2
    top_decile_weight_multiplier: float = 12.0
    candidate_shares: tuple[float, ...] = (0.30, 0.40, 0.50)
    random_seed: int = 2026


COMPONENT_COLUMNS = [
    "full_history_boosted_tree",
    "conservative_boosted_tree",
    "random_forest",
    "extra_trees",
    "linear_logistic",
    "neural_network",
]


def run_top_decile_two_stage_ensemble(config: TopDecileTwoStageConfig = TopDecileTwoStageConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aligned = build_diverse_component_frame(config)
    results = run_panel(aligned, config)

    paths = {
        "aligned_components": output_dir / "aligned_components.csv",
        "ensemble_predictions": output_dir / "ensemble_predictions.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "candidate_diagnostics": output_dir / "candidate_diagnostics.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    aligned.to_csv(paths["aligned_components"], index=False)
    results["predictions"].to_csv(paths["ensemble_predictions"], index=False)
    results["metrics_by_model"].to_csv(paths["metrics_by_model"], index=False)
    results["metrics_by_year"].to_csv(paths["metrics_by_year"], index=False)
    results["confidence_slices"].to_csv(paths["confidence_slices"], index=False)
    results["candidate_diagnostics"].to_csv(paths["candidate_diagnostics"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = build_summary(config, results, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def run_panel(aligned: pd.DataFrame, config: TopDecileTwoStageConfig) -> dict:
    predictions = []
    diagnostics = []
    years = [
        int(year)
        for year in sorted(aligned["prediction_year"].unique())
        if config.start_test_year <= int(year) <= config.end_test_year
        and len([prior for prior in aligned["prediction_year"].unique() if int(prior) < int(year)]) >= config.min_meta_train_years
    ]
    for year in years:
        prior = aligned[aligned["prediction_year"] < year].copy()
        test = aligned[aligned["prediction_year"] == year].copy()
        if prior["prediction_year"].nunique() < config.min_meta_train_years or test.empty:
            continue
        year_predictions, year_diagnostics = predict_one_year(prior, test, year, config)
        predictions.append(year_predictions)
        diagnostics.extend(year_diagnostics)
    predictions_df = pd.concat(predictions, ignore_index=True)
    return {
        "predictions": predictions_df,
        "metrics_by_model": summarize_group_metrics(predictions_df, ["model"]),
        "metrics_by_year": summarize_group_metrics(predictions_df, ["model", "prediction_year"]),
        "confidence_slices": summarize_confidence_slices(predictions_df, by=["model"]),
        "candidate_diagnostics": pd.DataFrame(diagnostics),
    }


def predict_one_year(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    year: int,
    config: TopDecileTwoStageConfig,
) -> tuple[pd.DataFrame, list[dict]]:
    rows = [make_prediction_frame(test, "top_decile_two_stage", component, test[component].to_numpy(dtype=float)) for component in COMPONENT_COLUMNS]
    diagnostics = []

    top_weighted_probability = fit_weighted_stacker(prior, test, year, config)
    rows.append(make_prediction_frame(test, "top_decile_two_stage", "top_decile_weighted_stacker", top_weighted_probability))

    rank_average = np.mean([test[column].rank(method="average", pct=True).to_numpy(dtype=float) for column in COMPONENT_COLUMNS], axis=0)
    rows.append(make_prediction_frame(test, "top_decile_two_stage", "rank_average_diverse_models", rank_average))

    for share in config.candidate_shares:
        for candidate_source in ("full_history_boosted_tree", "rank_average"):
            probability, diag = two_stage_probability(prior, test, year, share, candidate_source, config)
            model_name = f"two_stage_{candidate_source}_top{int(share * 100)}_reranker"
            rows.append(make_prediction_frame(test, "top_decile_two_stage", model_name, probability))
            diagnostics.append(diag)

    return pd.concat(rows, ignore_index=True), diagnostics


def fit_weighted_stacker(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    year: int,
    config: TopDecileTwoStageConfig,
) -> np.ndarray:
    weights = np.ones(len(prior), dtype=float)
    for prior_year, group in prior.groupby("prediction_year"):
        n = max(1, int(math.ceil(len(group) * 0.10)))
        top_index = group.nlargest(n, "full_history_boosted_tree").index
        weights[prior.index.get_indexer(top_index)] = config.top_decile_weight_multiplier
    model = LogisticRegression(
        C=0.5,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=5_000,
        random_state=config.random_seed + year,
    )
    model.fit(prior[COMPONENT_COLUMNS], prior["actual_outperform"].to_numpy(dtype=bool), sample_weight=weights)
    return model.predict_proba(test[COMPONENT_COLUMNS])[:, 1]


def two_stage_probability(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    year: int,
    candidate_share: float,
    candidate_source: str,
    config: TopDecileTwoStageConfig,
) -> tuple[np.ndarray, dict]:
    prior_score = add_candidate_score(prior, candidate_source)
    test_score = add_candidate_score(test, candidate_source)
    prior_candidate_mask = per_year_top_mask(prior, prior_score, candidate_share)
    test_candidate_mask = top_mask(test_score, candidate_share)
    candidate_prior = prior[prior_candidate_mask].copy()

    if candidate_prior["actual_outperform"].nunique() < 2 or len(candidate_prior) < 50:
        probability = test_score.to_numpy(dtype=float) * 0.01
        probability[test_candidate_mask] = test_score[test_candidate_mask].to_numpy(dtype=float)
    else:
        model = LogisticRegression(
            C=0.5,
            penalty="l2",
            solver="lbfgs",
            class_weight="balanced",
            max_iter=5_000,
            random_state=config.random_seed + year + int(candidate_share * 100),
        )
        model.fit(candidate_prior[COMPONENT_COLUMNS], candidate_prior["actual_outperform"].to_numpy(dtype=bool))
        probability = np.full(len(test), 1e-6, dtype=float)
        if test_candidate_mask.any():
            probability[test_candidate_mask] = model.predict_proba(test.loc[test_candidate_mask, COMPONENT_COLUMNS])[:, 1]

    diag = {
        "prediction_year": int(year),
        "candidate_source": candidate_source,
        "candidate_share": float(candidate_share),
        "prior_candidate_rows": int(prior_candidate_mask.sum()),
        "test_candidate_rows": int(test_candidate_mask.sum()),
        "prior_candidate_outperform_rate": float(prior.loc[prior_candidate_mask, "actual_outperform"].mean()),
        "test_candidate_outperform_rate": float(test.loc[test_candidate_mask, "actual_outperform"].mean()),
    }
    return probability, diag


def add_candidate_score(df: pd.DataFrame, candidate_source: str) -> pd.Series:
    if candidate_source == "rank_average":
        return pd.Series(np.mean([df[column].rank(method="average", pct=True).to_numpy(dtype=float) for column in COMPONENT_COLUMNS], axis=0), index=df.index)
    return df[candidate_source].astype(float)


def per_year_top_mask(df: pd.DataFrame, score: pd.Series, share: float) -> np.ndarray:
    mask = np.zeros(len(df), dtype=bool)
    for _, group in df.groupby("prediction_year"):
        n = max(1, int(math.ceil(len(group) * share)))
        top_index = score.loc[group.index].nlargest(n).index
        mask[df.index.get_indexer(top_index)] = True
    return mask


def top_mask(score: pd.Series, share: float) -> np.ndarray:
    n = max(1, int(math.ceil(len(score) * share)))
    mask = np.zeros(len(score), dtype=bool)
    top_pos = np.argsort(score.to_numpy(dtype=float))[-n:]
    mask[top_pos] = True
    return mask


def build_summary(config: TopDecileTwoStageConfig, results: dict, paths: dict[str, Path]) -> dict:
    top10 = results["confidence_slices"]
    top10 = top10[top10["slice"] == "top_10pct_predicted_probability"].copy()
    return {
        "experiment": "experiment_16_top_decile_two_stage_ensemble",
        "design": (
            "Forecast-safe top-decile-focused ensemble. Tests a sample-weighted top-decile stacker and two-stage candidate-filter "
            "rerankers using only prior forecast years to train meta-models."
        ),
        "config": asdict(config),
        "models_by_top10_precision": top10.sort_values("actual_outperform_rate", ascending=False).to_dict(orient="records"),
        "metrics_by_model": results["metrics_by_model"].to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_16_top_decile_two_stage_ensemble"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp16_{path.name}")
