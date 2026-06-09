from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .diverse_model_ensemble import build_diverse_component_frame
from .forecast_safe_ensemble import BASE_COLUMNS, make_prediction_frame, top_slice_precision, weight_row
from .pooled_macro_experiment import summarize_confidence_slices, summarize_group_metrics


@dataclass(frozen=True)
class RegimeDynamicEnsembleConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_15_regime_dynamic_ensemble"
    export_dir: str = "export"
    full_history_predictions: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    model_zoo_predictions: str = "experiments/experiment_6_temporal_model_zoo/classification_predictions.csv"
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_meta_train_years: int = 2
    similarity_bandwidth: float = 1.5
    random_seed: int = 2026


def run_regime_dynamic_ensemble(config: RegimeDynamicEnsembleConfig = RegimeDynamicEnsembleConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aligned = build_diverse_component_frame(config)
    macro_by_year = build_macro_year_frame(config.dataset_path)
    component_columns = [
        "full_history_boosted_tree",
        "conservative_boosted_tree",
        "random_forest",
        "extra_trees",
        "linear_logistic",
        "neural_network",
    ]
    results = run_dynamic_panel(aligned, macro_by_year, component_columns, config)

    paths = {
        "aligned_components": output_dir / "aligned_components.csv",
        "macro_year_features": output_dir / "macro_year_features.csv",
        "ensemble_predictions": output_dir / "ensemble_predictions.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "weights_by_year": output_dir / "weights_by_year.csv",
        "macro_similarity_by_test_year": output_dir / "macro_similarity_by_test_year.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    aligned.to_csv(paths["aligned_components"], index=False)
    macro_by_year.to_csv(paths["macro_year_features"], index=False)
    results["predictions"].to_csv(paths["ensemble_predictions"], index=False)
    results["metrics_by_model"].to_csv(paths["metrics_by_model"], index=False)
    results["metrics_by_year"].to_csv(paths["metrics_by_year"], index=False)
    results["confidence_slices"].to_csv(paths["confidence_slices"], index=False)
    results["weights_by_year"].to_csv(paths["weights_by_year"], index=False)
    results["macro_similarity"].to_csv(paths["macro_similarity_by_test_year"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, results, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def build_macro_year_frame(dataset_path: str) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    macro_columns = [column for column in df.columns if column.startswith("macro_")]
    macro = df[["prediction_year", "feature_year", *macro_columns]].drop_duplicates(["prediction_year", "feature_year"]).copy()
    macro = macro.sort_values("prediction_year").reset_index(drop=True)
    macro_columns = [column for column in macro_columns if macro[column].notna().sum() >= 3 and macro[column].nunique(dropna=True) > 1]
    macro[macro_columns] = macro[macro_columns].replace([np.inf, -np.inf], np.nan)
    macro[macro_columns] = macro[macro_columns].fillna(macro[macro_columns].median(numeric_only=True))
    return macro[["prediction_year", "feature_year", *macro_columns]]


def run_dynamic_panel(
    aligned: pd.DataFrame,
    macro_by_year: pd.DataFrame,
    component_columns: list[str],
    config: RegimeDynamicEnsembleConfig,
) -> dict:
    predictions = []
    weights = []
    similarities = []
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
        sim = macro_similarity_rows(macro_by_year, year, prior["prediction_year"].unique(), config.similarity_bandwidth)
        similarities.extend(sim.to_dict(orient="records"))
        year_predictions, year_weights = predict_dynamic_year(prior, test, sim, component_columns, year, config)
        predictions.append(year_predictions)
        weights.extend(year_weights)
    predictions_df = pd.concat(predictions, ignore_index=True)
    return {
        "predictions": predictions_df,
        "metrics_by_model": summarize_group_metrics(predictions_df, ["model"]),
        "metrics_by_year": summarize_group_metrics(predictions_df, ["model", "prediction_year"]),
        "confidence_slices": summarize_confidence_slices(predictions_df, by=["model"]),
        "weights_by_year": pd.DataFrame(weights),
        "macro_similarity": pd.DataFrame(similarities),
    }


def macro_similarity_rows(
    macro_by_year: pd.DataFrame,
    test_year: int,
    prior_years: np.ndarray,
    bandwidth: float,
) -> pd.DataFrame:
    macro_columns = [column for column in macro_by_year.columns if column.startswith("macro_")]
    eligible = macro_by_year[macro_by_year["prediction_year"].isin([*prior_years, test_year])].copy()
    scaler = StandardScaler()
    x = scaler.fit_transform(eligible[macro_columns])
    scaled = pd.DataFrame(x, columns=macro_columns, index=eligible.index)
    test_vec = scaled.loc[eligible["prediction_year"].eq(test_year)].iloc[0].to_numpy(dtype=float)
    rows = []
    for idx, row in eligible[eligible["prediction_year"].isin(prior_years)].iterrows():
        vec = scaled.loc[idx].to_numpy(dtype=float)
        distance = float(np.linalg.norm(vec - test_vec) / math.sqrt(len(macro_columns)))
        similarity = math.exp(-(distance**2) / (2 * bandwidth**2))
        rows.append(
            {
                "test_year": int(test_year),
                "prior_year": int(row["prediction_year"]),
                "prior_feature_year": int(row["feature_year"]),
                "macro_distance": distance,
                "macro_similarity_weight": similarity,
            }
        )
    out = pd.DataFrame(rows)
    out["macro_similarity_weight"] = out["macro_similarity_weight"] / out["macro_similarity_weight"].mean()
    return out


def predict_dynamic_year(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    similarity: pd.DataFrame,
    component_columns: list[str],
    year: int,
    config: RegimeDynamicEnsembleConfig,
) -> tuple[pd.DataFrame, list[dict]]:
    rows = [make_prediction_frame(test, "regime_dynamic_ensemble", component, test[component].to_numpy(dtype=float)) for component in component_columns]
    weight_rows = []
    sim_map = similarity.set_index("prior_year")["macro_similarity_weight"].to_dict()
    row_weights = prior["prediction_year"].map(sim_map).fillna(1.0).to_numpy(dtype=float)

    weighted_scores = np.array(
        [weighted_top_precision(prior[column].to_numpy(dtype=float), prior["actual_outperform"].to_numpy(dtype=bool), row_weights) for column in component_columns]
    )
    dynamic_weights = positive_skill_weights(weighted_scores)
    rows.append(make_prediction_frame(test, "regime_dynamic_ensemble", "dynamic_similarity_top10_weighted", np.dot(test[component_columns], dynamic_weights)))
    weight_rows.extend(weight_row("regime_dynamic_ensemble", year, "dynamic_similarity_top10_weighted", component_columns, dynamic_weights, weighted_scores))

    nearest_years = similarity.sort_values("macro_distance").head(max(config.min_meta_train_years, 3))["prior_year"].to_list()
    nearest_prior = prior[prior["prediction_year"].isin(nearest_years)].copy()
    nearest_scores = np.array(
        [top_slice_precision(nearest_prior[column].to_numpy(dtype=float), nearest_prior["actual_outperform"].to_numpy(dtype=bool), 0.10) for column in component_columns]
    )
    gated_weights = positive_skill_weights(nearest_scores)
    rows.append(make_prediction_frame(test, "regime_dynamic_ensemble", "regime_gated_nearest_years_weighted", np.dot(test[component_columns], gated_weights)))
    weight_rows.extend(weight_row("regime_dynamic_ensemble", year, "regime_gated_nearest_years_weighted", component_columns, gated_weights, nearest_scores))

    stack_probability, stack_coefficients = weighted_logistic_stack(prior, test, component_columns, row_weights, year, config)
    rows.append(make_prediction_frame(test, "regime_dynamic_ensemble", "dynamic_similarity_logistic_stacker", stack_probability))
    weight_rows.extend(weight_row("regime_dynamic_ensemble", year, "dynamic_similarity_logistic_stacker", component_columns, stack_coefficients))

    return pd.concat(rows, ignore_index=True), weight_rows


def weighted_top_precision(probability: np.ndarray, y: np.ndarray, row_weights: np.ndarray) -> float:
    n = max(1, int(math.ceil(len(probability) * 0.10)))
    selected = np.argsort(probability)[-n:]
    return float(np.average(y[selected], weights=row_weights[selected]))


def positive_skill_weights(scores: np.ndarray) -> np.ndarray:
    skill = np.clip(scores - 0.5, 0, None) + 0.01
    return skill / skill.sum()


def weighted_logistic_stack(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    component_columns: list[str],
    row_weights: np.ndarray,
    year: int,
    config: RegimeDynamicEnsembleConfig,
) -> tuple[np.ndarray, np.ndarray]:
    model = LogisticRegression(
        C=0.5,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=5_000,
        random_state=config.random_seed + int(year),
    )
    model.fit(prior[component_columns], prior["actual_outperform"].to_numpy(dtype=bool), sample_weight=row_weights)
    return model.predict_proba(test[component_columns])[:, 1], model.coef_[0].astype(float)


def build_summary(config: RegimeDynamicEnsembleConfig, results: dict, paths: dict[str, Path]) -> dict:
    top10 = results["confidence_slices"]
    top10 = top10[top10["slice"] == "top_10pct_predicted_probability"].copy()
    return {
        "experiment": "experiment_15_regime_dynamic_ensemble",
        "design": (
            "Forecast-safe dynamic ensemble. For each holdout year, prior forecast years are weighted by macro similarity "
            "to the holdout feature year, then model weights/stacking are fit only on those prior outcomes."
        ),
        "config": asdict(config),
        "models_by_top10_precision": top10.sort_values("actual_outperform_rate", ascending=False).to_dict(orient="records"),
        "metrics_by_model": results["metrics_by_model"].to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_15_regime_dynamic_ensemble"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.exists():
            continue
        shutil.copy2(path, experiments_dir / path.name)
        if path.suffix == ".csv":
            shutil.copy2(path, tables_dir / f"exp15_{path.name}")
