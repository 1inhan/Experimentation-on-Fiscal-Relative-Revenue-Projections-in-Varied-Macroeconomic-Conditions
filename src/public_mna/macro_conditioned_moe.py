from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .diverse_model_ensemble import build_diverse_component_frame
from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .regime_dynamic_ensemble import build_macro_year_frame


@dataclass(frozen=True)
class MacroConditionedMoeConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_25_macro_conditioned_moe"
    export_dir: str = "export"
    full_history_predictions: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    model_zoo_predictions: str = "experiments/experiment_6_temporal_model_zoo/classification_predictions.csv"
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_meta_train_years: int = 2
    random_seed: int = 2026
    temperature: float = 0.08


EXPERT_COLUMNS = [
    "full_history_boosted_tree",
    "conservative_boosted_tree",
    "random_forest",
    "extra_trees",
    "linear_logistic",
    "neural_network",
]


def run_macro_conditioned_moe(config: MacroConditionedMoeConfig = MacroConditionedMoeConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    aligned = build_diverse_component_frame(config)
    macro = build_macro_year_frame(config.dataset_path)
    years = [
        int(year)
        for year in sorted(aligned["prediction_year"].unique())
        if config.start_test_year <= int(year) <= config.end_test_year
        and len([prior for prior in aligned["prediction_year"].unique() if int(prior) < int(year)]) >= config.min_meta_train_years
    ]

    predictions = []
    gates = []
    for year in years:
        result = predict_year(aligned, macro, year, config)
        predictions.append(result["predictions"])
        gates.extend(result["gates"])

    pred = pd.concat(predictions, ignore_index=True)
    gate_df = pd.DataFrame(gates)
    metrics_by_model = summarize_group_metrics(pred, ["model"])
    metrics_by_year = summarize_group_metrics(pred, ["model", "prediction_year"])
    confidence = summarize_confidence_slices(pred, by=["model"])
    confidence_by_year = summarize_confidence_slices(pred, by=["model", "prediction_year"])
    paths = {
        "aligned_components": output_dir / "aligned_components.csv",
        "macro_year_features": output_dir / "macro_year_features.csv",
        "moe_predictions": output_dir / "moe_predictions.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "gates_by_year": output_dir / "gates_by_year.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    aligned.to_csv(paths["aligned_components"], index=False)
    macro.to_csv(paths["macro_year_features"], index=False)
    pred.to_csv(paths["moe_predictions"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    confidence.to_csv(paths["confidence_slices"], index=False)
    confidence_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    gate_df.to_csv(paths["gates_by_year"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = build_summary(config, confidence, metrics_by_model, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def predict_year(aligned: pd.DataFrame, macro: pd.DataFrame, year: int, config: MacroConditionedMoeConfig) -> dict:
    prior = aligned[aligned["prediction_year"] < year].copy()
    test = aligned[aligned["prediction_year"] == year].copy()
    prior_years = sorted(int(y) for y in prior["prediction_year"].unique())
    rows = [make_frame(test, column, test[column].to_numpy(dtype=float)) for column in EXPERT_COLUMNS]
    gates = []

    skill_weights, skill_scores = prior_skill_gate(prior, EXPERT_COLUMNS)
    rows.append(make_frame(test, "moe_global_prior_skill_gate", np.dot(test[EXPERT_COLUMNS], skill_weights)))
    gates.extend(gate_rows(year, "moe_global_prior_skill_gate", skill_weights, skill_scores))

    regime_weights, regime_scores = macro_nearest_skill_gate(prior, macro, year, EXPERT_COLUMNS, config)
    rows.append(make_frame(test, "moe_macro_nearest_skill_gate", np.dot(test[EXPERT_COLUMNS], regime_weights)))
    gates.extend(gate_rows(year, "moe_macro_nearest_skill_gate", regime_weights, regime_scores))

    stack_prob, stack_coef = macro_logistic_gate(prior, test, macro, year, EXPERT_COLUMNS, config)
    rows.append(make_frame(test, "moe_macro_logistic_gate", stack_prob))
    gates.extend(gate_rows(year, "moe_macro_logistic_gate", normalized_abs(stack_coef), stack_coef))

    hybrid_weights = 0.5 * regime_weights + 0.5 * skill_weights
    hybrid_weights = hybrid_weights / hybrid_weights.sum()
    rows.append(make_frame(test, "moe_hybrid_skill_regime_gate", np.dot(test[EXPERT_COLUMNS], hybrid_weights)))
    gates.extend(gate_rows(year, "moe_hybrid_skill_regime_gate", hybrid_weights, 0.5 * regime_scores + 0.5 * skill_scores))
    return {"predictions": pd.concat(rows, ignore_index=True), "gates": gates}


def prior_skill_gate(prior: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    scores = np.array([top_precision(prior[column], prior["actual_outperform"]) for column in columns], dtype=float)
    return softmax_skill(scores), scores


def macro_nearest_skill_gate(
    prior: pd.DataFrame,
    macro: pd.DataFrame,
    year: int,
    columns: list[str],
    config: MacroConditionedMoeConfig,
) -> tuple[np.ndarray, np.ndarray]:
    nearest_years = nearest_macro_years(macro, year, prior["prediction_year"].unique(), min_count=max(3, config.min_meta_train_years))
    sub = prior[prior["prediction_year"].isin(nearest_years)].copy()
    scores = np.array([top_precision(sub[column], sub["actual_outperform"]) for column in columns], dtype=float)
    return softmax_skill(scores, temperature=config.temperature), scores


def macro_logistic_gate(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    macro: pd.DataFrame,
    year: int,
    columns: list[str],
    config: MacroConditionedMoeConfig,
) -> tuple[np.ndarray, np.ndarray]:
    row_weight = year_similarity_weights(macro, year, prior["prediction_year"].to_numpy(dtype=int))
    x_train = add_macro_context(prior[columns].copy(), prior["prediction_year"], macro)
    x_test = add_macro_context(test[columns].copy(), test["prediction_year"], macro)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train)
    test_scaled = scaler.transform(x_test)
    model = LogisticRegression(C=0.4, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=5_000, random_state=config.random_seed + year)
    model.fit(train_scaled, prior["actual_outperform"].to_numpy(dtype=bool), sample_weight=row_weight)
    return model.predict_proba(test_scaled)[:, 1], model.coef_[0][: len(columns)]


def add_macro_context(x: pd.DataFrame, years: pd.Series, macro: pd.DataFrame) -> pd.DataFrame:
    macro_cols = [column for column in macro.columns if column.startswith("macro_")]
    year_macro = macro.set_index("prediction_year")[macro_cols]
    macro_rows = years.map(year_macro.to_dict(orient="index")).apply(pd.Series)
    macro_rows = macro_rows.add_prefix("gate_context_")
    out = pd.concat([x.reset_index(drop=True), macro_rows.reset_index(drop=True)], axis=1)
    return out.replace([np.inf, -np.inf], np.nan).fillna(out.median(numeric_only=True)).fillna(0.0)


def nearest_macro_years(macro: pd.DataFrame, year: int, prior_years: np.ndarray, min_count: int) -> list[int]:
    macro_cols = [column for column in macro.columns if column.startswith("macro_")]
    eligible = macro[macro["prediction_year"].isin([year, *prior_years])].copy()
    scaler = StandardScaler()
    z = scaler.fit_transform(eligible[macro_cols])
    zdf = pd.DataFrame(z, index=eligible["prediction_year"])
    test_vec = zdf.loc[year].to_numpy(dtype=float)
    distances = {}
    for prior_year in prior_years:
        if prior_year not in zdf.index:
            continue
        distances[int(prior_year)] = float(np.linalg.norm(zdf.loc[prior_year].to_numpy(dtype=float) - test_vec))
    return [year for year, _ in sorted(distances.items(), key=lambda item: item[1])[:min_count]]


def year_similarity_weights(macro: pd.DataFrame, year: int, years: np.ndarray) -> np.ndarray:
    macro_cols = [column for column in macro.columns if column.startswith("macro_")]
    unique_years = sorted(set(int(y) for y in years) | {int(year)})
    eligible = macro[macro["prediction_year"].isin(unique_years)].copy()
    scaler = StandardScaler()
    z = scaler.fit_transform(eligible[macro_cols])
    zdf = pd.DataFrame(z, index=eligible["prediction_year"])
    test_vec = zdf.loc[year].to_numpy(dtype=float)
    distances = np.array([np.linalg.norm(zdf.loc[int(y)].to_numpy(dtype=float) - test_vec) for y in years], dtype=float)
    weights = np.exp(-(distances**2) / (2 * np.nanmedian(distances[distances > 0]) ** 2)) if np.any(distances > 0) else np.ones_like(distances)
    return weights / np.mean(weights)


def top_precision(probability: pd.Series, actual: pd.Series, share: float = 0.10) -> float:
    frame = pd.DataFrame({"p": probability.to_numpy(dtype=float), "y": actual.to_numpy(dtype=bool)})
    n = max(1, int(np.ceil(len(frame) * share)))
    return float(frame.nlargest(n, "p")["y"].mean())


def softmax_skill(scores: np.ndarray, temperature: float = 0.08) -> np.ndarray:
    centered = scores - np.nanmax(scores)
    raw = np.exp(centered / temperature)
    raw = np.where(np.isfinite(raw), raw, 1.0)
    return raw / raw.sum()


def normalized_abs(values: np.ndarray) -> np.ndarray:
    raw = np.abs(values).astype(float) + 1e-6
    return raw / raw.sum()


def make_frame(test: pd.DataFrame, model_name: str, probability: np.ndarray) -> pd.DataFrame:
    base_cols = ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    base = test[base_cols].copy()
    base["target_primary_industry_relative_growth"] = test["target_primary_industry_relative_growth"].to_numpy(dtype=float)
    return prediction_frame(base, model_name, test["actual_outperform"].to_numpy(dtype=bool), np.clip(probability, 0.001, 0.999))


def gate_rows(year: int, model: str, weights: np.ndarray, scores: np.ndarray) -> list[dict]:
    return [
        {
            "prediction_year": int(year),
            "model": model,
            "expert": expert,
            "gate_weight": float(weight),
            "skill_score": float(score),
        }
        for expert, weight, score in zip(EXPERT_COLUMNS, weights, scores, strict=False)
    ]


def build_summary(config: MacroConditionedMoeConfig, confidence: pd.DataFrame, metrics_by_model: pd.DataFrame, paths: dict[str, Path]) -> dict:
    top10 = confidence[confidence["slice"].eq("top_10pct_predicted_probability")].copy()
    return {
        "experiment": "experiment_25_macro_conditioned_moe",
        "design": (
            "Forecast-safe macro-conditioned mixture-of-experts. "
            "Expert predictions come from heterogeneous base learners; gating weights are learned from prior forecast years and macro-regime similarity."
        ),
        "config": asdict(config),
        "models_by_top10_precision": top10.sort_values("actual_outperform_rate", ascending=False).to_dict(orient="records"),
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_25_macro_conditioned_moe"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if path.exists():
            (experiments_dir / path.name).write_bytes(path.read_bytes())
            if path.suffix == ".csv":
                (tables_dir / f"exp25_{path.name}").write_bytes(path.read_bytes())
