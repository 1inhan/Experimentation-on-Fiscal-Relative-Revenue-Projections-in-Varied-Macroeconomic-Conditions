from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import FIRM_INTERACTION_CANDIDATES, prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame, build_temporal_splits


@dataclass(frozen=True)
class EmaDirichletConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_10_ema_dirichlet"
    target_column: str = TARGET
    start_test_year: int = 2021
    end_test_year: int = 2024
    min_train_years: int = 3
    max_history_years: int = 5
    alphas: tuple[float, ...] = (0.25, 0.40, 0.55, 0.70)
    perturbations_per_alpha: int = 6
    dirichlet_strength: float = 80.0
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    hgb_max_iter: int = 220
    selection_metric: str = "top10_precision"


def run_ema_dirichlet_experiment(config: EmaDirichletConfig = EmaDirichletConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0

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
    splits = [
        split
        for split in build_temporal_splits(df, temporal_config)
        if split["method"] == "expanding_window"
        and config.start_test_year <= int(split["test_year"]) <= config.end_test_year
    ]
    if not splits:
        raise ValueError("No eligible EMA-Dirichlet test years.")
    candidates = build_weight_candidates(config)
    ts_columns = select_time_series_columns(df)

    predictions = []
    metrics = []
    selected_rows = []
    search_rows = []
    feature_metadata = []
    for split in splits:
        result = fit_ema_dirichlet_split(df, split, candidates, ts_columns, config, temporal_config)
        predictions.append(result["predictions"])
        metrics.append(result["metrics"])
        selected_rows.append(result["selected_candidate"])
        search_rows.extend(result["candidate_search"])
        feature_metadata.append(result["feature_metadata"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_by_split = pd.DataFrame(metrics)
    selected_candidates = pd.DataFrame(selected_rows)
    candidate_search = pd.DataFrame(search_rows)
    metrics_by_model = summarize_group_metrics(predictions_df, ["model", "method"])
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "method", "prediction_year"])
    metrics_by_industry = summarize_group_metrics(predictions_df, ["model", "method", "industry_id"])
    confidence_slices = summarize_confidence_slices(predictions_df, by=["model", "method"])
    confidence_slices_by_year = summarize_confidence_slices(predictions_df, by=["model", "method", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "metrics_by_split": output_dir / "metrics_by_split.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "metrics_by_industry": output_dir / "metrics_by_industry.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "selected_candidates": output_dir / "selected_candidates_by_year.csv",
        "candidate_search": output_dir / "candidate_search_by_year.csv",
        "feature_metadata_by_split": output_dir / "feature_metadata_by_split.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_by_split.to_csv(paths["metrics_by_split"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    metrics_by_industry.to_csv(paths["metrics_by_industry"], index=False)
    confidence_slices.to_csv(paths["confidence_slices"], index=False)
    confidence_slices_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    selected_candidates.to_csv(paths["selected_candidates"], index=False)
    candidate_search.to_csv(paths["candidate_search"], index=False)
    paths["feature_metadata_by_split"].write_text(json.dumps(feature_metadata, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, df, splits, ts_columns, candidates, metrics_by_model, confidence_slices, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def build_weight_candidates(config: EmaDirichletConfig) -> list[dict]:
    rng = np.random.default_rng(config.random_seed)
    candidates = []
    seen = set()
    current_only = np.zeros(config.max_history_years, dtype=float)
    current_only[0] = 1.0
    candidates.append(candidate_row(1.0, "current_only_original_feature_equivalent", len(candidates), current_only))
    seen.add(tuple(np.round(current_only, 6)))
    for alpha in config.alphas:
        base = np.array([alpha * ((1.0 - alpha) ** lag) for lag in range(config.max_history_years)], dtype=float)
        base = base / base.sum()
        for kind, weights in [("base", base)]:
            key = tuple(np.round(weights, 6))
            if key not in seen:
                candidates.append(candidate_row(alpha, kind, len(candidates), weights))
                seen.add(key)
        concentration = np.maximum(base * config.dirichlet_strength, 0.05)
        for _ in range(config.perturbations_per_alpha):
            weights = rng.dirichlet(concentration)
            key = tuple(np.round(weights, 6))
            if key in seen:
                continue
            candidates.append(candidate_row(alpha, "dirichlet_perturbation", len(candidates), weights))
            seen.add(key)
    return candidates


def candidate_row(alpha: float, kind: str, candidate_id: int, weights: np.ndarray) -> dict:
    row = {
        "candidate_id": int(candidate_id),
        "source_alpha": float(alpha),
        "candidate_kind": kind,
        "weights_recent_to_oldest": [float(x) for x in weights],
    }
    for i, weight in enumerate(weights):
        row[f"weight_lag_{i}"] = float(weight)
    return row


def select_time_series_columns(df: pd.DataFrame) -> list[str]:
    leakage_fragments = [
        "prediction_year",
        "target",
        "accession",
        "revenue_prediction_year",
        "growth_prediction_year",
        "industry_median_growth_prediction_year",
    ]
    return [
        column
        for column in df.columns
        if column.startswith("firm_")
        and column != "firm_id"
        and pd.api.types.is_numeric_dtype(df[column])
        and not any(fragment in column for fragment in leakage_fragments)
    ]


def fit_ema_dirichlet_split(
    df: pd.DataFrame,
    split: dict,
    candidates: list[dict],
    ts_columns: list[str],
    config: EmaDirichletConfig,
    temporal_config: TemporalExperimentConfig,
) -> dict:
    test_year = int(split["test_year"])
    train_years = sorted(int(year) for year in split["train_years"])
    inner_valid_year = train_years[-1]
    inner_train_years = train_years[:-1]
    if not inner_train_years:
        inner_train_years = train_years
        inner_valid_year = train_years[-1]

    train_idx = np.flatnonzero(df["prediction_year"].isin(train_years).to_numpy())
    test_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
    inner_train_idx = np.flatnonzero(df["prediction_year"].isin(inner_train_years).to_numpy())
    inner_valid_idx = np.flatnonzero((df["prediction_year"] == inner_valid_year).to_numpy())
    y_all = df["actual_outperform"].to_numpy(dtype=bool)

    base_frame, base_columns, metadata = build_temporal_feature_frame(df, train_idx, temporal_config)
    candidate_search = []
    best_candidate = None
    best_score = -np.inf
    for candidate in candidates:
        augmented = add_ema_features(base_frame, df, ts_columns, candidate["weights_recent_to_oldest"])
        probability, y_valid = train_predict_selector_with_labels(
            augmented,
            inner_train_idx,
            inner_valid_idx,
            y_all,
            inner_valid_year,
            config,
        )
        row = score_candidate(probability, y_valid, candidate)
        row["test_year"] = test_year
        row["inner_train_start_year"] = int(min(inner_train_years))
        row["inner_train_end_year"] = int(max(inner_train_years))
        row["inner_valid_year"] = int(inner_valid_year)
        candidate_search.append(row)
        score = float(row[config.selection_metric])
        if score > best_score:
            best_score = score
            best_candidate = candidate

    if best_candidate is None:
        raise RuntimeError(f"No EMA candidate selected for test_year={test_year}.")
    augmented = add_ema_features(base_frame, df, ts_columns, best_candidate["weights_recent_to_oldest"])
    probability, y_test = train_predict_hgb_with_labels(augmented, train_idx, test_idx, y_all, test_year, config)

    valid_df = df.iloc[test_idx].copy()
    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["method"] = "expanding_walk_forward_ema_dirichlet"
    base["train_start_year"] = int(min(train_years))
    base["train_end_year"] = int(max(train_years))
    base["train_year_count"] = int(len(train_years))
    base["selected_candidate_id"] = int(best_candidate["candidate_id"])
    base["selected_source_alpha"] = float(best_candidate["source_alpha"])
    base["repetition"] = 0
    base["fold"] = test_year
    predictions = prediction_frame(base, "hgb_ema_dirichlet_macro", y_test, probability)
    metrics = score_classification(
        y_test,
        probability,
        probability >= 0.5,
        "hgb_ema_dirichlet_macro",
        year=test_year,
        repetition=0,
        fold=test_year,
    )
    metrics["method"] = "expanding_walk_forward_ema_dirichlet"
    metrics["train_start_year"] = int(min(train_years))
    metrics["train_end_year"] = int(max(train_years))
    metrics["train_year_count"] = int(len(train_years))
    metrics["selected_candidate_id"] = int(best_candidate["candidate_id"])
    metrics["selected_source_alpha"] = float(best_candidate["source_alpha"])
    selected = {k: v for k, v in best_candidate.items() if k != "weights_recent_to_oldest"}
    selected["weights_recent_to_oldest_json"] = json.dumps(best_candidate["weights_recent_to_oldest"])
    selected["test_year"] = test_year
    selected["selection_metric"] = config.selection_metric
    selected["selection_score"] = best_score
    feature_metadata = {
        "test_year": test_year,
        "base_feature_count_before_replacement": len(base_columns),
        "ema_source_feature_count": len(ts_columns),
        "ema_replacement_feature_count": len(ts_columns),
        "ema_source_features": ts_columns,
        "selected_candidate": selected,
        **metadata,
    }
    return {
        "predictions": predictions,
        "metrics": metrics,
        "selected_candidate": selected,
        "candidate_search": candidate_search,
        "feature_metadata": feature_metadata,
    }


def add_ema_features(
    base_frame: pd.DataFrame,
    df: pd.DataFrame,
    ts_columns: list[str],
    weights_recent_to_oldest: list[float],
) -> pd.DataFrame:
    replaced_columns = [column for column in ts_columns if column in base_frame.columns]
    out = base_frame.drop(columns=replaced_columns, errors="ignore").copy()
    values = df[ts_columns].apply(pd.to_numeric, errors="coerce")
    history_by_cik: dict[str, list[int]] = {}
    years = df["prediction_year"].to_numpy(dtype=int)
    for idx, cik in enumerate(df["cik"].astype(str)):
        history_by_cik.setdefault(cik, []).append(idx)
    for indices in history_by_cik.values():
        indices.sort(key=lambda idx: years[idx])
    weights = np.array(weights_recent_to_oldest, dtype=float)
    weights = weights / weights.sum()
    ema = np.full((len(df), len(ts_columns)), np.nan, dtype=float)
    raw = values.to_numpy(dtype=float)
    for indices in history_by_cik.values():
        for idx in indices:
            hist = [prior for prior in indices if years[prior] <= years[idx]][-len(weights) :]
            recent_first = list(reversed(hist))
            hist_values = raw[recent_first, :]
            valid = np.isfinite(hist_values)
            weighted = np.where(valid, hist_values * weights[: len(recent_first), None], 0.0)
            denom = np.where(valid, weights[: len(recent_first), None], 0.0).sum(axis=0)
            ema[idx, :] = np.divide(weighted.sum(axis=0), denom, out=np.full(len(ts_columns), np.nan), where=denom > 0)
    ema_frame = pd.DataFrame({f"ts_ema__{col}": ema[:, i] for i, col in enumerate(ts_columns)}, index=df.index)
    return pd.concat([out, ema_frame], axis=1)


def train_predict_hgb_with_labels(
    feature_frame: pd.DataFrame,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    y_all: np.ndarray,
    year: int,
    config: EmaDirichletConfig,
) -> tuple[np.ndarray, np.ndarray]:
    feature_columns = feature_frame.columns.tolist()
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    train_tree, valid_tree, _ = preprocess_features(x_train, x_valid, config, scale=False)
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=config.hgb_max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + int(year),
    )
    model.fit(train_tree, y_all[train_idx])
    return model.predict_proba(valid_tree)[:, 1], y_all[valid_idx]


def train_predict_selector_with_labels(
    feature_frame: pd.DataFrame,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    y_all: np.ndarray,
    year: int,
    config: EmaDirichletConfig,
) -> tuple[np.ndarray, np.ndarray]:
    feature_columns = feature_frame.columns.tolist()
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    train_linear, valid_linear, _ = preprocess_features(x_train, x_valid, config, scale=True)
    model = LogisticRegression(
        C=0.5,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=1_000,
        random_state=config.random_seed + int(year),
    )
    model.fit(train_linear, y_all[train_idx])
    return model.predict_proba(valid_linear)[:, 1], y_all[valid_idx]


def score_candidate(probability: np.ndarray, y_valid: np.ndarray, candidate: dict) -> dict:
    n = max(1, int(np.ceil(len(probability) * 0.10)))
    top_idx = np.argsort(probability)[-n:]
    top10_precision = float(np.mean(y_valid[top_idx]))
    auc = np.nan
    if len(np.unique(y_valid)) == 2 and np.nanstd(probability) > 1e-12:
        auc = float(roc_auc_score(y_valid, probability))
    row = {k: v for k, v in candidate.items() if k != "weights_recent_to_oldest"}
    row["weights_recent_to_oldest_json"] = json.dumps(candidate["weights_recent_to_oldest"])
    row["top10_precision"] = top10_precision
    row["auc"] = auc
    row["accuracy"] = float(np.mean((probability >= 0.5) == y_valid))
    return row


def build_summary(
    config: EmaDirichletConfig,
    df: pd.DataFrame,
    splits: list[dict],
    ts_columns: list[str],
    candidates: list[dict],
    metrics_by_model: pd.DataFrame,
    confidence_slices: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    top10 = confidence_slices[confidence_slices["slice"] == "top_10pct_predicted_probability"]
    return {
        "experiment": "experiment_10_ema_dirichlet",
        "dataset_path": config.dataset_path,
        "target_column": config.target_column,
        "output_dir": config.output_dir,
        "rows": int(len(df)),
        "unique_ciks": int(df["cik"].nunique()),
        "test_years": [int(split["test_year"]) for split in splits],
        "design": {
            "model": "Exp7-style HGB plus optimized same-company EMA trajectory features",
            "weight_search": "Dirichlet perturbations around exponential EMA decay candidates",
            "candidate_count": len(candidates),
            "selection_rule": f"choose best candidate by inner historical {config.selection_metric}",
            "max_history_years": config.max_history_years,
        },
        "time_series_source_features": ts_columns,
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "top10_confidence": top10.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
