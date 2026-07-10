from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics


@dataclass(frozen=True)
class RegimeResidualCorrectorConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    exp7_predictions: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    output_dir: str = "experiments/experiment_24_regime_residual_corrector"
    export_dir: str = "export"
    start_test_year: int = 2018
    end_test_year: int = 2024
    min_meta_train_years: int = 2
    random_seed: int = 2026
    max_correction: float = 0.18
    macro_distance_bandwidth: float = 3.0


def run_regime_residual_corrector(
    config: RegimeResidualCorrectorConfig = RegimeResidualCorrectorConfig(),
) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aligned = build_meta_frame(config)
    macro = build_macro_frame(config.dataset_path)
    years = [
        int(year)
        for year in sorted(aligned["prediction_year"].unique())
        if config.start_test_year <= int(year) <= config.end_test_year
        and len([prior for prior in aligned["prediction_year"].unique() if int(prior) < int(year)]) >= config.min_meta_train_years
    ]

    predictions = []
    diagnostics = []
    for year in years:
        result = predict_year(aligned, macro, year, config)
        predictions.append(result["predictions"])
        diagnostics.append(result["diagnostics"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    diagnostics_df = pd.DataFrame(diagnostics)
    metrics_by_model = summarize_group_metrics(predictions_df, ["model"])
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "prediction_year"])
    confidence = summarize_confidence_slices(predictions_df, by=["model"])
    confidence_by_year = summarize_confidence_slices(predictions_df, by=["model", "prediction_year"])

    paths = {
        "meta_frame": output_dir / "meta_frame.csv",
        "macro_year_features": output_dir / "macro_year_features.csv",
        "predictions": output_dir / "ensemble_predictions.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "diagnostics": output_dir / "residual_corrector_diagnostics.csv",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    aligned.to_csv(paths["meta_frame"], index=False)
    macro.to_csv(paths["macro_year_features"], index=False)
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    confidence.to_csv(paths["confidence_slices"], index=False)
    confidence_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    diagnostics_df.to_csv(paths["diagnostics"], index=False)
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, confidence, metrics_by_model, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    export_outputs(paths, Path(config.export_dir))
    return summary


def build_meta_frame(config: RegimeResidualCorrectorConfig) -> pd.DataFrame:
    pred = pd.read_csv(config.exp7_predictions, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    firm_cols = [
        "firm_log_revenue_lag1",
        "firm_log_assets_lag1",
        "firm_revenue_growth_t_lag1",
        "firm_gross_margin_lag1",
        "firm_operating_margin_lag1",
        "firm_net_margin_lag1",
        "firm_debt_to_assets_lag1",
        "firm_cash_to_assets_lag1",
        "firm_asset_turnover_lag1",
        "firm_rd_intensity_lag1",
        "firm_free_cash_flow_margin_lag1",
    ]
    firm_cols = [column for column in firm_cols if column in df.columns]
    merged = pred.merge(df[["firm_id", "prediction_year", *firm_cols]], on=["firm_id", "prediction_year"], how="left")
    merged["residual"] = merged["actual_outperform"].astype(float) - merged["predicted_probability_outperform"].astype(float)
    merged["base_logit"] = logit(merged["predicted_probability_outperform"].to_numpy(dtype=float))
    return merged


def build_macro_frame(dataset_path: str) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    macro_cols = [column for column in df.columns if column.startswith("macro_")]
    macro = df[["prediction_year", *macro_cols]].drop_duplicates("prediction_year").sort_values("prediction_year").reset_index(drop=True)
    usable = [
        column
        for column in macro_cols
        if macro[column].notna().sum() >= 5 and pd.to_numeric(macro[column], errors="coerce").nunique(dropna=True) > 1
    ]
    macro[usable] = macro[usable].replace([np.inf, -np.inf], np.nan)
    macro[usable] = macro[usable].fillna(macro[usable].median(numeric_only=True)).fillna(0.0)
    return macro[["prediction_year", *usable]]


def predict_year(
    aligned: pd.DataFrame,
    macro: pd.DataFrame,
    year: int,
    config: RegimeResidualCorrectorConfig,
) -> dict:
    prior = aligned[aligned["prediction_year"] < year].copy()
    test = aligned[aligned["prediction_year"] == year].copy()
    prior_years = sorted(int(y) for y in prior["prediction_year"].unique())
    if len(prior_years) < config.min_meta_train_years:
        raise ValueError(f"Not enough prior years for {year}.")

    meta_train, meta_test, feature_columns = build_residual_features(prior, test, macro, year, config)
    y_resid = prior["residual"].to_numpy(dtype=float)
    row_weight = macro_similarity_weights(macro, year, prior["prediction_year"].to_numpy(dtype=int), config)

    models = {
        "residual_ridge": Ridge(alpha=5.0),
        "residual_hgb": HistGradientBoostingRegressor(
            learning_rate=0.04,
            max_iter=120,
            max_leaf_nodes=15,
            l2_regularization=0.5,
            early_stopping=True,
            random_state=config.random_seed + year,
        ),
        "residual_random_forest": RandomForestRegressor(
            n_estimators=160,
            max_depth=5,
            min_samples_leaf=30,
            random_state=config.random_seed + year,
            n_jobs=-1,
        ),
    }
    frames = [base_frame(test, "exp7_base_hgb", test["predicted_probability_outperform"].to_numpy(dtype=float))]
    diagnostics = {
        "prediction_year": int(year),
        "prior_years": ",".join(str(y) for y in prior_years),
        "meta_train_rows": int(len(prior)),
        "test_rows": int(len(test)),
        "feature_count": int(len(feature_columns)),
        "macro_similarity_weight_min": float(np.min(row_weight)),
        "macro_similarity_weight_max": float(np.max(row_weight)),
    }
    corrected_probs = []
    corrected_names = []
    for name, model in models.items():
        if name == "residual_ridge":
            scaler = StandardScaler()
            x_train = scaler.fit_transform(meta_train)
            x_test = scaler.transform(meta_test)
            model.fit(x_train, y_resid, sample_weight=row_weight)
            correction = model.predict(x_test)
        else:
            model.fit(meta_train, y_resid, sample_weight=row_weight)
            correction = model.predict(meta_test)
        correction = np.clip(correction, -config.max_correction, config.max_correction)
        gate = regime_gate(macro, year, prior_years, config)
        probability = np.clip(test["predicted_probability_outperform"].to_numpy(dtype=float) + gate * correction, 0.001, 0.999)
        frames.append(base_frame(test, f"regime_residual_corrector_{name}", probability))
        diagnostics[f"{name}_mean_abs_correction"] = float(np.mean(np.abs(correction)))
        diagnostics[f"{name}_gate"] = float(gate)
        corrected_probs.append(probability)
        corrected_names.append(name)

    if corrected_probs:
        ensemble_probability = np.mean(np.vstack(corrected_probs), axis=0)
        frames.append(base_frame(test, "regime_residual_corrector_mean_ensemble", ensemble_probability))
    return {"predictions": pd.concat(frames, ignore_index=True), "diagnostics": diagnostics}


def build_residual_features(
    prior: pd.DataFrame,
    test: pd.DataFrame,
    macro: pd.DataFrame,
    test_year: int,
    config: RegimeResidualCorrectorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    firm_cols = [column for column in prior.columns if column.startswith("firm_") and column != "firm_id"]
    base_cols = ["predicted_probability_outperform", "base_logit", "confidence_distance_from_50", *firm_cols]
    train = prior[base_cols].copy()
    valid = test[base_cols].copy()
    macro_aug = macro_distance_features(macro, test_year, config)
    train = train.join(prior["prediction_year"].map(macro_aug).apply(pd.Series).add_prefix("macro_distance_"))
    valid = valid.join(test["prediction_year"].map(macro_aug).apply(pd.Series).add_prefix("macro_distance_"))
    train = train.replace([np.inf, -np.inf], np.nan)
    valid = valid.replace([np.inf, -np.inf], np.nan)
    med = train.median(numeric_only=True).fillna(0.0)
    train = train.fillna(med).fillna(0.0)
    valid = valid.fillna(med).fillna(0.0)
    return train, valid, train.columns.tolist()


def macro_distance_features(macro: pd.DataFrame, test_year: int, config: RegimeResidualCorrectorConfig) -> dict[int, dict[str, float]]:
    macro_cols = [column for column in macro.columns if column.startswith("macro_")]
    eligible = macro[macro["prediction_year"] <= test_year].copy()
    scaler = StandardScaler()
    z = scaler.fit_transform(eligible[macro_cols])
    zdf = pd.DataFrame(z, columns=macro_cols, index=eligible.index)
    test_vec = zdf.loc[eligible["prediction_year"].eq(test_year)].iloc[0].to_numpy(dtype=float)
    out = {}
    for idx, row in eligible.iterrows():
        vec = zdf.loc[idx].to_numpy(dtype=float)
        distance = float(np.linalg.norm(vec - test_vec) / np.sqrt(len(macro_cols)))
        out[int(row["prediction_year"])] = {
            "to_test_year": distance,
            "similarity_to_test_year": float(np.exp(-(distance**2) / (2 * config.macro_distance_bandwidth**2))),
        }
    return out


def macro_similarity_weights(macro: pd.DataFrame, test_year: int, years: np.ndarray, config: RegimeResidualCorrectorConfig) -> np.ndarray:
    distance = macro_distance_features(macro, test_year, config)
    weights = np.array([distance[int(year)]["similarity_to_test_year"] for year in years], dtype=float)
    weights = weights / np.mean(weights)
    return weights


def regime_gate(macro: pd.DataFrame, test_year: int, prior_years: list[int], config: RegimeResidualCorrectorConfig) -> float:
    distances = macro_distance_features(macro, test_year, config)
    prior_distances = [distances[year]["to_test_year"] for year in prior_years if year in distances]
    if not prior_distances:
        return 0.5
    nearest = min(prior_distances)
    return float(np.clip(nearest / config.macro_distance_bandwidth, 0.25, 1.0))


def base_frame(test: pd.DataFrame, model_name: str, probability: np.ndarray) -> pd.DataFrame:
    base_cols = ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    base = test[base_cols].copy()
    base["target_primary_industry_relative_growth"] = test["target_primary_industry_relative_growth"].to_numpy(dtype=float)
    return prediction_frame(base, model_name, test["actual_outperform"].to_numpy(dtype=bool), probability)


def logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 0.001, 0.999)
    return np.log(p / (1 - p))


def build_summary(
    config: RegimeResidualCorrectorConfig,
    confidence: pd.DataFrame,
    metrics_by_model: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    top10 = confidence[confidence["slice"].eq("top_10pct_predicted_probability")].copy()
    return {
        "experiment": "experiment_24_regime_residual_corrector",
        "design": (
            "Forecast-safe residual-correction ensemble on top of Exp7 HGB. "
            "For each future year, residual models are trained only on prior forecast-year errors and gated by macro-regime distance."
        ),
        "config": asdict(config),
        "models_by_top10_precision": top10.sort_values("actual_outperform_rate", ascending=False).to_dict(orient="records"),
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }


def export_outputs(paths: dict[str, Path], export_dir: Path) -> None:
    tables_dir = export_dir / "tables"
    experiments_dir = export_dir / "experiments" / "experiment_24_regime_residual_corrector"
    tables_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.exists():
            continue
        target = experiments_dir / path.name
        target.write_bytes(path.read_bytes())
        if path.suffix == ".csv":
            (tables_dir / f"exp24_{path.name}").write_bytes(path.read_bytes())
