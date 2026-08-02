from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score

from .model_sequence import preprocess_features
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame


@dataclass(frozen=True)
class MacroBlockMonteCarloConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    exp7_predictions_path: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    output_dir: str = "experiments/experiment_48_macro_block_monte_carlo_ensemble"
    target_column: str = TARGET
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_train_years: int = 3
    monte_carlo_worlds: int = 18
    dirichlet_strength: float = 8.0
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    hgb_max_iter: int = 180
    hgb_learning_rate: float = 0.05
    hgb_l2_regularization: float = 0.1


def run_macro_block_monte_carlo(config: MacroBlockMonteCarloConfig = MacroBlockMonteCarloConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0

    years = sorted(int(y) for y in df["prediction_year"].unique())
    test_years = [
        y
        for y in years
        if config.start_test_year <= y <= config.end_test_year and len([p for p in years if p < y]) >= config.min_train_years
    ]
    predictions = []
    world_rows = []
    for test_year in test_years:
        result = run_one_test_year(df, test_year, config)
        predictions.append(result["predictions"])
        world_rows.extend(result["worlds"])

    mc_predictions = pd.concat(predictions, ignore_index=True)
    exp7_predictions = build_exp7_same_rows(mc_predictions, config)
    all_predictions = pd.concat([mc_predictions, exp7_predictions], ignore_index=True)
    metrics_by_model = aggregate_metrics(all_predictions, ["model"])
    metrics_by_year = aggregate_metrics(all_predictions, ["model", "prediction_year"])
    top10_overall = top_fraction_precision(all_predictions, ["model"], 0.10)
    top10_by_year = top_fraction_precision(all_predictions, ["model", "prediction_year"], 0.10)
    world_diagnostics = pd.DataFrame(world_rows)

    mc_predictions.to_csv(output_dir / "mc_ensemble_predictions.csv", index=False)
    exp7_predictions.to_csv(output_dir / "exp7_same_rows_predictions.csv", index=False)
    all_predictions.to_csv(output_dir / "all_model_predictions.csv", index=False)
    metrics_by_model.to_csv(output_dir / "metrics_by_model.csv", index=False)
    metrics_by_year.to_csv(output_dir / "metrics_by_year.csv", index=False)
    top10_overall.to_csv(output_dir / "top_decile_precision_overall.csv", index=False)
    top10_by_year.to_csv(output_dir / "top_decile_precision_by_year.csv", index=False)
    world_diagnostics.to_csv(output_dir / "monte_carlo_world_weights.csv", index=False)
    (output_dir / "experiment_config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = {
        "experiment": "experiment_48_macro_block_monte_carlo_ensemble",
        "method": "All historical rows are retained. Monte Carlo worlds change year-block sample weights only; each holdout year is excluded from training.",
        "test_years": test_years,
        "metrics_by_model": metrics_by_model.sort_values("accuracy", ascending=False).to_dict(orient="records"),
        "top10_precision": top10_overall.sort_values("precision", ascending=False).to_dict(orient="records"),
        "outputs": {
            "predictions": str(output_dir / "mc_ensemble_predictions.csv"),
            "metrics": str(output_dir / "metrics_by_model.csv"),
            "world_weights": str(output_dir / "monte_carlo_world_weights.csv"),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def run_one_test_year(df: pd.DataFrame, test_year: int, config: MacroBlockMonteCarloConfig) -> dict:
    train_idx = np.flatnonzero((df["prediction_year"] < test_year).to_numpy())
    test_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
    train_years = sorted(int(y) for y in df.iloc[train_idx]["prediction_year"].unique())
    temporal_config = TemporalExperimentConfig(
        dataset_path=config.dataset_path,
        output_dir=config.output_dir,
        target_column=config.target_column,
        min_train_years=config.min_train_years,
        rolling_windows=(),
        random_seed=config.random_seed,
        winsorize_lower=config.winsorize_lower,
        winsorize_upper=config.winsorize_upper,
        hgb_max_iter=config.hgb_max_iter,
    )
    feature_frame, feature_columns, _ = build_temporal_feature_frame(df, train_idx, temporal_config)
    x_train_raw = feature_frame.iloc[train_idx][feature_columns]
    x_test_raw = feature_frame.iloc[test_idx][feature_columns]
    x_train, x_test, _ = preprocess_features(x_train_raw, x_test_raw, temporal_config, scale=False)
    y_train = df.iloc[train_idx]["actual_outperform"].to_numpy(dtype=bool)
    y_test = df.iloc[test_idx]["actual_outperform"].to_numpy(dtype=bool)

    rng = np.random.default_rng(config.random_seed + test_year * 1009)
    year_weight_sets = build_year_weight_sets(train_years, config, rng)
    world_probabilities = []
    world_rows = []
    train_year_array = df.iloc[train_idx]["prediction_year"].to_numpy(dtype=int)
    for world_id, year_weights in enumerate(year_weight_sets):
        sample_weight = np.array([year_weights[int(year)] for year in train_year_array], dtype=float)
        sample_weight = sample_weight / np.mean(sample_weight)
        model = HistGradientBoostingClassifier(
            learning_rate=config.hgb_learning_rate,
            max_iter=config.hgb_max_iter,
            max_leaf_nodes=31,
            l2_regularization=config.hgb_l2_regularization,
            early_stopping=True,
            random_state=config.random_seed + test_year * 10_000 + world_id,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight)
        p = model.predict_proba(x_test)[:, 1]
        world_probabilities.append(p)
        row = {
            "prediction_year": int(test_year),
            "world_id": int(world_id),
            "train_start_year": int(min(train_years)),
            "train_end_year": int(max(train_years)),
            "effective_year_count": float(1.0 / np.sum(np.square(np.array(list(year_weights.values())) / sum(year_weights.values())))),
        }
        for year in train_years:
            row[f"weight_year_{year}"] = float(year_weights[year])
        world_rows.append(row)

    probs = np.vstack(world_probabilities)
    mean_probability = probs.mean(axis=0)
    stability = 1.0 - np.std(probs, axis=0) * 2.0
    consistency = np.mean(probs >= 0.5, axis=0)

    base = df.iloc[test_idx][["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]].copy()
    base["target_primary_industry_relative_growth"] = df.iloc[test_idx][config.target_column].to_numpy(dtype=float)
    base["actual_outperform"] = y_test
    base["model"] = "macro_block_mc_hgb_mean_probability"
    base["predicted_probability_outperform"] = mean_probability
    base["predicted_outperform"] = mean_probability >= 0.5
    base["mc_probability_std"] = probs.std(axis=0)
    base["mc_stability_score"] = stability
    base["mc_outperform_vote_share"] = consistency
    base["mc_world_count"] = int(config.monte_carlo_worlds)
    return {"predictions": base, "worlds": world_rows}


def build_year_weight_sets(train_years: list[int], config: MacroBlockMonteCarloConfig, rng: np.random.Generator) -> list[dict[int, float]]:
    n = len(train_years)
    weights = []
    weights.append({year: 1.0 for year in train_years})
    if n >= 2:
        recent = np.linspace(0.5, 1.5, n)
        weights.append({year: float(w) for year, w in zip(train_years, recent, strict=True)})
        older = recent[::-1]
        weights.append({year: float(w) for year, w in zip(train_years, older, strict=True)})
    while len(weights) < config.monte_carlo_worlds:
        draw = rng.dirichlet(np.ones(n) * config.dirichlet_strength)
        draw = draw * n
        weights.append({year: float(w) for year, w in zip(train_years, draw, strict=True)})
    return weights[: config.monte_carlo_worlds]


def build_exp7_same_rows(predictions: pd.DataFrame, config: MacroBlockMonteCarloConfig) -> pd.DataFrame:
    exp7 = pd.read_csv(config.exp7_predictions_path, dtype={"firm_id": str})
    exp7 = exp7[exp7["prediction_kind"].eq("future_holdout")][["firm_id", "prediction_year", "predicted_probability_outperform"]]
    out = predictions.drop(
        columns=[
            "model",
            "predicted_probability_outperform",
            "predicted_outperform",
            "mc_probability_std",
            "mc_stability_score",
            "mc_outperform_vote_share",
            "mc_world_count",
        ]
    ).merge(
        exp7.rename(columns={"predicted_probability_outperform": "exp7_probability"}),
        on=["firm_id", "prediction_year"],
        how="inner",
        validate="one_to_one",
    )
    out["model"] = "exp7_hgb_benchmark_same_rows"
    out["predicted_probability_outperform"] = out["exp7_probability"].astype(float)
    out["predicted_outperform"] = out["predicted_probability_outperform"] >= 0.5
    return out.drop(columns=["exp7_probability"])


def aggregate_metrics(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in predictions.groupby(by, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        y = group["actual_outperform"].to_numpy(dtype=bool)
        p = group["predicted_probability_outperform"].to_numpy(dtype=float)
        pred = p >= 0.5
        auc = np.nan
        if len(np.unique(y)) == 2 and np.nanstd(p) > 1e-12:
            auc = float(roc_auc_score(y, p))
        row = {column: value for column, value in zip(by, keys, strict=True)}
        row.update(
            {
                "rows": int(len(group)),
                "accuracy": float(accuracy_score(y, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "precision_outperform": float(precision_score(y, pred, zero_division=0)),
                "recall_outperform": float(recall_score(y, pred, zero_division=0)),
                "auc": auc,
                "actual_outperform_rate": float(np.mean(y)),
                "predicted_positive_rate": float(np.mean(pred)),
                "mean_confidence": float(np.mean(np.maximum(p, 1.0 - p))),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def top_fraction_precision(predictions: pd.DataFrame, by: list[str], fraction: float) -> pd.DataFrame:
    rows = []
    for keys, group in predictions.groupby(by, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        selected_n = max(1, int(np.ceil(len(group) * fraction)))
        top = group.sort_values("predicted_probability_outperform", ascending=False).head(selected_n)
        row = {column: value for column, value in zip(by, keys, strict=True)}
        row["rows"] = int(len(group))
        row["selected_rows"] = int(len(top))
        row["actual_outperformers_selected"] = int(top["actual_outperform"].sum())
        row["precision"] = float(top["actual_outperform"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(json.dumps(run_macro_block_monte_carlo(), indent=2, sort_keys=True))
