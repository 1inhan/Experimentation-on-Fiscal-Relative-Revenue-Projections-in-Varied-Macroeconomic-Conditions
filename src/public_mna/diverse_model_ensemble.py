from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .forecast_safe_ensemble import (
    load_component,
    inner_join_components,
    run_panel,
)


@dataclass(frozen=True)
class DiverseModelEnsembleConfig:
    output_dir: str = "experiments/experiment_14_diverse_model_ensemble"
    export_dir: str = "export"
    full_history_predictions: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    model_zoo_predictions: str = "experiments/experiment_6_temporal_model_zoo/classification_predictions.csv"
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_meta_train_years: int = 2
    random_seed: int = 2026


def run_diverse_model_ensemble(config: DiverseModelEnsembleConfig = DiverseModelEnsembleConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aligned = build_diverse_component_frame(config)
    component_columns = [
        "full_history_boosted_tree",
        "conservative_boosted_tree",
        "random_forest",
        "extra_trees",
        "linear_logistic",
        "neural_network",
    ]
    results = run_panel(
        aligned,
        component_columns=component_columns,
        panel_name="diverse_forecast_models_2016_2024",
        config=config,
        start_year=config.start_test_year,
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
    aligned.to_csv(paths["aligned_components"], index=False)
    results["predictions"].to_csv(paths["ensemble_predictions"], index=False)
    results["metrics_by_model"].to_csv(paths["metrics_by_model"], index=False)
    results["metrics_by_year"].to_csv(paths["metrics_by_year"], index=False)
    results["confidence_slices"].to_csv(paths["confidence_slices"], index=False)
    results["weights_by_year"].to_csv(paths["weights_by_year"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, results, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def build_diverse_component_frame(config: DiverseModelEnsembleConfig) -> pd.DataFrame:
    frames = [
        load_component(config.full_history_predictions, "full_history_boosted_tree"),
        load_component(
            config.model_zoo_predictions,
            "conservative_boosted_tree",
            method="expanding_window",
            model="hgb_conservative",
        ),
        load_component(
            config.model_zoo_predictions,
            "random_forest",
            method="expanding_window",
            model="random_forest",
        ),
        load_component(
            config.model_zoo_predictions,
            "extra_trees",
            method="expanding_window",
            model="extra_trees",
        ),
        load_component(
            config.model_zoo_predictions,
            "linear_logistic",
            method="expanding_window",
            model="logistic_l2",
        ),
        load_component(
            config.model_zoo_predictions,
            "neural_network",
            method="expanding_window",
            model="mlp_neural_net",
        ),
    ]
    return inner_join_components(frames)


def build_summary(config: DiverseModelEnsembleConfig, results: dict, paths: dict[str, Path]) -> dict:
    top10 = results["confidence_slices"]
    top10 = top10[top10["slice"] == "top_10pct_predicted_probability"].copy()
    return {
        "experiment": "experiment_14_diverse_model_ensemble",
        "design": (
            "Forecast-safe ensemble over conceptually distinct model classes. "
            "Each base model uses all prior years and the same SEC/FRED feature universe; "
            "only the learning algorithm differs. Ensemble weights are learned only from earlier forecast years."
        ),
        "config": asdict(config),
        "models_by_top10_precision": top10.sort_values("actual_outperform_rate", ascending=False).to_dict(orient="records"),
        "metrics_by_model": results["metrics_by_model"].to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_14_diverse_model_ensemble"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp14_{path.name}")
