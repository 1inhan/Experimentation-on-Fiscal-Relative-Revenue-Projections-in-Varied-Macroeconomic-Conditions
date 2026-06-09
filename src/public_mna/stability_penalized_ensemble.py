from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .diverse_model_ensemble import build_diverse_component_frame
from .forecast_safe_ensemble import make_prediction_frame, weight_row
from .pooled_macro_experiment import summarize_confidence_slices, summarize_group_metrics


COMPONENT_COLUMNS = [
    "full_history_boosted_tree",
    "conservative_boosted_tree",
    "random_forest",
    "extra_trees",
    "linear_logistic",
    "neural_network",
]


@dataclass(frozen=True)
class StabilityPenalizedEnsembleConfig:
    output_dir: str = "experiments/experiment_17_stability_penalized_ensemble"
    export_dir: str = "export"
    full_history_predictions: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    model_zoo_predictions: str = "experiments/experiment_6_temporal_model_zoo/classification_predictions.csv"
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_meta_train_years: int = 2
    n_random_weight_vectors: int = 3000
    stability_penalty: float = 0.75
    worst_year_penalty: float = 0.75
    random_seed: int = 2026


def run_stability_penalized_ensemble(
    config: StabilityPenalizedEnsembleConfig = StabilityPenalizedEnsembleConfig(),
) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aligned = build_diverse_component_frame(config)
    candidates = build_weight_candidates(len(COMPONENT_COLUMNS), config)
    result = run_panel(aligned, candidates, config)

    paths = {
        "aligned_components": output_dir / "aligned_components.csv",
        "weight_candidates": output_dir / "weight_candidates.csv",
        "ensemble_predictions": output_dir / "ensemble_predictions.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "selected_weights_by_year": output_dir / "selected_weights_by_year.csv",
        "candidate_scores_by_year": output_dir / "candidate_scores_by_year.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    aligned.to_csv(paths["aligned_components"], index=False)
    candidates.to_csv(paths["weight_candidates"], index=False)
    result["predictions"].to_csv(paths["ensemble_predictions"], index=False)
    result["metrics_by_model"].to_csv(paths["metrics_by_model"], index=False)
    result["metrics_by_year"].to_csv(paths["metrics_by_year"], index=False)
    result["confidence_slices"].to_csv(paths["confidence_slices"], index=False)
    result["selected_weights"].to_csv(paths["selected_weights_by_year"], index=False)
    result["candidate_scores"].to_csv(paths["candidate_scores_by_year"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = build_summary(config, result, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def build_weight_candidates(n_components: int, config: StabilityPenalizedEnsembleConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    rows = []
    rows.append(("equal_weight", np.repeat(1 / n_components, n_components)))
    for idx in range(n_components):
        vector = np.zeros(n_components)
        vector[idx] = 1
        rows.append((f"single_{COMPONENT_COLUMNS[idx]}", vector))
    for alpha_name, alpha in [("sparse", 0.35), ("moderate", 1.0), ("smooth", 4.0)]:
        for i in range(config.n_random_weight_vectors // 3):
            rows.append((f"dirichlet_{alpha_name}_{i}", rng.dirichlet(np.repeat(alpha, n_components))))
    return pd.DataFrame(
        [
            {"candidate_id": candidate_id, **{component: float(weight) for component, weight in zip(COMPONENT_COLUMNS, weights, strict=False)}}
            for candidate_id, weights in rows
        ]
    )


def run_panel(
    aligned: pd.DataFrame,
    candidates: pd.DataFrame,
    config: StabilityPenalizedEnsembleConfig,
) -> dict:
    predictions = []
    selected_weights = []
    candidate_scores = []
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
        scores = score_candidates(prior, candidates, year, config)
        candidate_scores.append(scores)
        best = scores.sort_values("stability_objective", ascending=False).iloc[0]
        weights = best[COMPONENT_COLUMNS].to_numpy(dtype=float)
        probability = np.dot(test[COMPONENT_COLUMNS].to_numpy(dtype=float), weights)
        predictions.extend(
            [
                make_prediction_frame(test, "stability_penalized", component, test[component].to_numpy(dtype=float))
                for component in COMPONENT_COLUMNS
            ]
        )
        predictions.append(make_prediction_frame(test, "stability_penalized", "stability_penalized_ensemble", probability))
        selected_weights.extend(
            weight_row(
                "stability_penalized",
                year,
                "stability_penalized_ensemble",
                COMPONENT_COLUMNS,
                weights,
            )
        )
        selected_weights.append(
            {
                "panel": "stability_penalized",
                "prediction_year": int(year),
                "ensemble_method": "selected_candidate",
                "component": str(best["candidate_id"]),
                "weight_or_coefficient": np.nan,
                "prior_score_basis": float(best["stability_objective"]),
            }
        )
    predictions_df = pd.concat(predictions, ignore_index=True)
    return {
        "predictions": predictions_df,
        "metrics_by_model": summarize_group_metrics(predictions_df, ["model"]),
        "metrics_by_year": summarize_group_metrics(predictions_df, ["model", "prediction_year"]),
        "confidence_slices": summarize_confidence_slices(predictions_df, by=["model"]),
        "selected_weights": pd.DataFrame(selected_weights),
        "candidate_scores": pd.concat(candidate_scores, ignore_index=True),
    }


def score_candidates(
    prior: pd.DataFrame,
    candidates: pd.DataFrame,
    test_year: int,
    config: StabilityPenalizedEnsembleConfig,
) -> pd.DataFrame:
    x = prior[COMPONENT_COLUMNS].to_numpy(dtype=float)
    y = prior["actual_outperform"].to_numpy(dtype=bool)
    years = prior["prediction_year"].to_numpy(dtype=int)
    rows = []
    for _, candidate in candidates.iterrows():
        weights = candidate[COMPONENT_COLUMNS].to_numpy(dtype=float)
        probability = np.dot(x, weights)
        yearly_scores = []
        for year in sorted(np.unique(years)):
            mask = years == year
            yearly_scores.append(top10_precision(probability[mask], y[mask]))
        mean_score = float(np.mean(yearly_scores))
        std_score = float(np.std(yearly_scores))
        worst_score = float(np.min(yearly_scores))
        objective = (
            mean_score
            - config.stability_penalty * std_score
            - config.worst_year_penalty * max(0.0, mean_score - worst_score)
        )
        rows.append(
            {
                "test_year": int(test_year),
                "candidate_id": candidate["candidate_id"],
                "mean_prior_top10_precision": mean_score,
                "std_prior_top10_precision": std_score,
                "worst_prior_top10_precision": worst_score,
                "stability_objective": float(objective),
                **{component: float(candidate[component]) for component in COMPONENT_COLUMNS},
            }
        )
    return pd.DataFrame(rows)


def top10_precision(probability: np.ndarray, y: np.ndarray) -> float:
    n = max(1, int(math.ceil(len(probability) * 0.10)))
    selected = np.argsort(probability)[-n:]
    return float(np.mean(y[selected]))


def build_summary(config: StabilityPenalizedEnsembleConfig, result: dict, paths: dict[str, Path]) -> dict:
    top10 = result["confidence_slices"]
    top10 = top10[top10["slice"] == "top_10pct_predicted_probability"].copy()
    return {
        "experiment": "experiment_17_stability_penalized_ensemble",
        "design": (
            "Forecast-safe ensemble weights selected by prior-year top-decile precision with penalties for year-to-year instability "
            "and worst-year drops. This directly tests whether punishing prior forecast collapses reduces future drops."
        ),
        "config": asdict(config),
        "models_by_top10_precision": top10.sort_values("actual_outperform_rate", ascending=False).to_dict(orient="records"),
        "metrics_by_model": result["metrics_by_model"].to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_17_stability_penalized_ensemble"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp17_{path.name}")
