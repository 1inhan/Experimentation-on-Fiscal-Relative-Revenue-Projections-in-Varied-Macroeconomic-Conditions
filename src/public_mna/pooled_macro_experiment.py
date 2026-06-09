from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .model_sequence import preprocess_features, score_classification
from .ridge_experiment import TARGET, select_feature_columns


FIRM_INTERACTION_CANDIDATES = (
    "firm_revenue_growth_t_lag1",
    "firm_gross_margin_lag1",
    "firm_operating_margin_lag1",
    "firm_net_margin_lag1",
    "firm_free_cash_flow_margin_lag1",
    "firm_current_ratio_lag1",
    "firm_cash_to_assets_lag1",
    "firm_debt_to_assets_lag1",
    "firm_liabilities_to_assets_lag1",
    "firm_asset_turnover_lag1",
    "firm_rd_intensity_lag1",
    "firm_capex_intensity_lag1",
    "firm_log_revenue_lag1",
    "firm_log_assets_lag1",
)

MACRO_INTERACTION_CANDIDATES = (
    "macro_real_gdp_yoy_growth_lag1",
    "macro_cpi_yoy_growth_lag1",
    "macro_unemployment_rate_avg_lag1",
    "macro_fed_funds_rate_avg_lag1",
    "macro_ten_year_two_year_spread_avg_lag1",
    "macro_recession_any_lag1",
)

REGIME_SPECS = (
    ("regime_high_inflation", "macro_cpi_yoy_growth_lag1", "above_median"),
    ("regime_high_rates", "macro_fed_funds_rate_avg_lag1", "above_median"),
    ("regime_high_unemployment", "macro_unemployment_rate_avg_lag1", "above_median"),
    ("regime_weak_gdp", "macro_real_gdp_yoy_growth_lag1", "below_median"),
    ("regime_inverted_yield_curve", "macro_ten_year_two_year_spread_avg_lag1", "below_zero"),
    ("regime_recession_year", "macro_recession_any_lag1", "above_zero"),
)


@dataclass(frozen=True)
class PooledMacroExperimentConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_4_pooled_macro_interactions"
    target_column: str = TARGET
    k_folds: int = 5
    repetitions: int = 3
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    logistic_c: float = 1.0
    hgb_max_iter: int = 300


def run_pooled_macro_experiment(config: PooledMacroExperimentConfig = PooledMacroExperimentConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0

    feature_frame, feature_columns, metadata = build_pooled_feature_frame(df, config)
    fold_assignments = build_pooled_folds(df, config)

    predictions = []
    metrics = []
    coefficients = []

    for repetition in sorted(fold_assignments["repetition"].unique()):
        rep_assignments = fold_assignments[fold_assignments["repetition"] == repetition]
        for fold in sorted(rep_assignments["fold"].unique()):
            valid_idx = rep_assignments.loc[rep_assignments["fold"] == fold, "row_index"].to_numpy(dtype=int)
            train_idx = rep_assignments.loc[rep_assignments["fold"] != fold, "row_index"].to_numpy(dtype=int)
            result = fit_pooled_fold(
                df=df,
                feature_frame=feature_frame,
                feature_columns=feature_columns,
                train_idx=train_idx,
                valid_idx=valid_idx,
                repetition=int(repetition),
                fold=int(fold),
                config=config,
            )
            predictions.append(result["predictions"])
            metrics.extend(result["metrics"])
            coefficients.extend(result["coefficients"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_df = pd.DataFrame(metrics)
    coefficients_df = pd.DataFrame(coefficients)
    feature_summary = summarize_logistic_features(coefficients_df)
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "prediction_year"])
    metrics_by_industry = summarize_group_metrics(predictions_df, ["model", "industry_id"])
    metrics_by_regime = summarize_regime_metrics(predictions_df, metadata["regime_columns"])
    metrics_by_industry_regime = summarize_industry_regime_metrics(predictions_df, metadata["regime_columns"])
    confidence_slices = summarize_confidence_slices(predictions_df)
    confidence_slices_by_year = summarize_confidence_slices(predictions_df, by=["model", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "fold_assignments": output_dir / "pooled_cv_fold_assignments.csv",
        "metrics_by_fold": output_dir / "metrics_by_fold.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "metrics_by_industry": output_dir / "metrics_by_industry.csv",
        "metrics_by_regime": output_dir / "metrics_by_regime.csv",
        "metrics_by_industry_regime": output_dir / "metrics_by_industry_regime.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "logistic_coefficients_by_fold": output_dir / "logistic_coefficients_by_fold.csv",
        "logistic_feature_summary": output_dir / "logistic_feature_summary.csv",
        "feature_metadata": output_dir / "feature_metadata.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    fold_assignments.to_csv(paths["fold_assignments"], index=False)
    metrics_df.to_csv(paths["metrics_by_fold"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    metrics_by_industry.to_csv(paths["metrics_by_industry"], index=False)
    metrics_by_regime.to_csv(paths["metrics_by_regime"], index=False)
    metrics_by_industry_regime.to_csv(paths["metrics_by_industry_regime"], index=False)
    confidence_slices.to_csv(paths["confidence_slices"], index=False)
    confidence_slices_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    coefficients_df.to_csv(paths["logistic_coefficients_by_fold"], index=False)
    feature_summary.to_csv(paths["logistic_feature_summary"], index=False)
    paths["feature_metadata"].write_text(json.dumps(metadata, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, df, feature_columns, metadata, metrics_df, confidence_slices, feature_summary, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def build_pooled_feature_frame(
    df: pd.DataFrame,
    config: PooledMacroExperimentConfig,
) -> tuple[pd.DataFrame, list[str], dict]:
    base_feature_columns = select_feature_columns(df, target_column=config.target_column)
    out = df[base_feature_columns].copy()

    industry_dummies = pd.get_dummies(df["industry_id"].fillna("missing").astype(str), prefix="sic2", dtype=float)
    out = pd.concat([out, industry_dummies], axis=1)

    regime_columns = []
    regime_thresholds = {}
    for regime_name, source_column, rule in REGIME_SPECS:
        if source_column not in df.columns:
            continue
        values = pd.to_numeric(df[source_column], errors="coerce")
        if rule == "above_median":
            threshold = float(values.median(skipna=True))
            regime = (values > threshold).astype(float)
        elif rule == "below_median":
            threshold = float(values.median(skipna=True))
            regime = (values < threshold).astype(float)
        elif rule == "below_zero":
            threshold = 0.0
            regime = (values < threshold).astype(float)
        elif rule == "above_zero":
            threshold = 0.0
            regime = (values > threshold).astype(float)
        else:
            raise ValueError(f"Unknown regime rule: {rule}")
        out[regime_name] = regime.fillna(0.0)
        regime_columns.append(regime_name)
        regime_thresholds[regime_name] = {"source_column": source_column, "rule": rule, "threshold": threshold}

    firm_interaction_columns = [c for c in FIRM_INTERACTION_CANDIDATES if c in out.columns]
    macro_interaction_columns = [c for c in MACRO_INTERACTION_CANDIDATES if c in out.columns]
    firm_macro_interaction_frames = {}
    for firm_col in firm_interaction_columns:
        for macro_col in macro_interaction_columns:
            name = f"interact__{firm_col}__x__{macro_col}"
            firm_macro_interaction_frames[name] = pd.to_numeric(out[firm_col], errors="coerce") * pd.to_numeric(
                out[macro_col], errors="coerce"
            )

    industry_regime_interaction_frames = {}
    for industry_col in industry_dummies.columns:
        for regime_col in regime_columns:
            name = f"interact__{industry_col}__x__{regime_col}"
            industry_regime_interaction_frames[name] = industry_dummies[industry_col] * out[regime_col]

    interaction_frames = []
    if firm_macro_interaction_frames:
        interaction_frames.append(pd.DataFrame(firm_macro_interaction_frames, index=df.index))
    if industry_regime_interaction_frames:
        interaction_frames.append(pd.DataFrame(industry_regime_interaction_frames, index=df.index))
    if interaction_frames:
        out = pd.concat([out, *interaction_frames], axis=1).copy()

    feature_columns = out.columns.tolist()
    firm_macro_interactions = list(firm_macro_interaction_frames)
    industry_regime_interactions = list(industry_regime_interaction_frames)
    metadata = {
        "base_feature_count": len(base_feature_columns),
        "base_feature_columns": base_feature_columns,
        "industry_dummy_count": len(industry_dummies.columns),
        "industry_dummy_columns": industry_dummies.columns.tolist(),
        "regime_count": len(regime_columns),
        "regime_columns": regime_columns,
        "regime_thresholds": regime_thresholds,
        "firm_macro_interaction_count": len(firm_macro_interactions),
        "firm_macro_interaction_columns": firm_macro_interactions,
        "industry_regime_interaction_count": len(industry_regime_interactions),
        "industry_regime_interaction_columns": industry_regime_interactions,
        "total_feature_count": len(feature_columns),
    }
    return out, feature_columns, metadata


def build_pooled_folds(df: pd.DataFrame, config: PooledMacroExperimentConfig) -> pd.DataFrame:
    y = df["actual_outperform"].astype(int).to_numpy()
    strata = build_strata(df, y, config.k_folds)
    rows = []
    for repetition in range(config.repetitions):
        splitter = StratifiedKFold(
            n_splits=config.k_folds,
            shuffle=True,
            random_state=config.random_seed + repetition,
        )
        for fold, (_, valid_idx) in enumerate(splitter.split(np.zeros(len(df)), strata)):
            rows.extend(
                {
                    "row_index": int(idx),
                    "firm_id": df.at[int(idx), "firm_id"],
                    "cik": df.at[int(idx), "cik"],
                    "prediction_year": int(df.at[int(idx), "prediction_year"]),
                    "industry_id": df.at[int(idx), "industry_id"],
                    "actual_outperform": bool(df.at[int(idx), "actual_outperform"]),
                    "repetition": repetition,
                    "fold": fold,
                    "strata": str(strata[int(idx)]),
                    "method": "pooled_industry_target_stratified",
                }
                for idx in valid_idx
            )
    return pd.DataFrame(rows)


def build_strata(df: pd.DataFrame, y: np.ndarray, k_folds: int) -> np.ndarray:
    industry_counts = df["industry_id"].value_counts(dropna=False)
    common_industry = df["industry_id"].where(df["industry_id"].map(industry_counts) >= k_folds * 2, "OTHER")
    strata = common_industry.fillna("OTHER").astype(str) + "_y" + pd.Series(y, index=df.index).astype(str)
    if strata.value_counts().min() >= k_folds:
        return strata.to_numpy()
    return y


def fit_pooled_fold(
    *,
    df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    repetition: int,
    fold: int,
    config: PooledMacroExperimentConfig,
) -> dict:
    train_df = df.iloc[train_idx].copy()
    valid_df = df.iloc[valid_idx].copy()
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    y_train = train_df["actual_outperform"].to_numpy(dtype=bool)
    y_valid = valid_df["actual_outperform"].to_numpy(dtype=bool)

    train_linear, valid_linear, kept_linear_columns = preprocess_features(x_train, x_valid, config, scale=True)
    train_tree, valid_tree, kept_tree_columns = preprocess_features(x_train, x_valid, config, scale=False)
    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["repetition"] = repetition
    base["fold"] = fold
    for regime_name, _, _ in REGIME_SPECS:
        if regime_name in feature_frame.columns:
            base[regime_name] = feature_frame.iloc[valid_idx][regime_name].to_numpy(dtype=float)

    prediction_frames = []
    metrics = []
    coefficients = []

    logistic = LogisticRegression(
        C=config.logistic_c,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=5_000,
        random_state=config.random_seed + repetition * 100 + fold,
    )
    logistic.fit(train_linear, y_train)
    logistic_probability = logistic.predict_proba(valid_linear)[:, 1]
    prediction_frames.append(prediction_frame(base, "logistic_macro_interactions", y_valid, logistic_probability))
    metrics.append(
        score_classification(
            y_valid,
            logistic_probability,
            logistic_probability >= 0.5,
            "logistic_macro_interactions",
            year=0,
            repetition=repetition,
            fold=fold,
        )
    )
    coefficients.extend(logistic_coefficient_rows(logistic, kept_linear_columns, repetition, fold))

    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=config.hgb_max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + repetition * 100 + fold,
    )
    hgb.fit(train_tree, y_train)
    hgb_probability = hgb.predict_proba(valid_tree)[:, 1]
    prediction_frames.append(prediction_frame(base, "hist_gradient_boosting_macro_interactions", y_valid, hgb_probability))
    metrics.append(
        score_classification(
            y_valid,
            hgb_probability,
            hgb_probability >= 0.5,
            "hist_gradient_boosting_macro_interactions",
            year=0,
            repetition=repetition,
            fold=fold,
        )
    )

    return {
        "predictions": pd.concat(prediction_frames, ignore_index=True),
        "metrics": metrics,
        "coefficients": coefficients,
        "kept_tree_columns": kept_tree_columns,
    }


def prediction_frame(base: pd.DataFrame, model_name: str, y_true: np.ndarray, probability: np.ndarray) -> pd.DataFrame:
    out = base.copy()
    out["model"] = model_name
    out["actual_outperform"] = y_true
    out["predicted_probability_outperform"] = probability
    out["predicted_outperform"] = probability >= 0.5
    out["confidence_distance_from_50"] = np.abs(probability - 0.5)
    for regime_name, _, _ in REGIME_SPECS:
        if regime_name in base.columns:
            out[regime_name] = base[regime_name].to_numpy()
    return out


def logistic_coefficient_rows(model: LogisticRegression, columns: list[str], repetition: int, fold: int) -> list[dict]:
    return [
        {
            "repetition": repetition,
            "fold": fold,
            "model": "logistic_macro_interactions",
            "feature": feature,
            "standardized_coefficient": float(coef),
        }
        for feature, coef in zip(columns, model.coef_[0], strict=False)
    ]


def summarize_logistic_features(coefficients: pd.DataFrame) -> pd.DataFrame:
    if coefficients.empty:
        return pd.DataFrame()
    out = coefficients.groupby(["model", "feature"], as_index=False)["standardized_coefficient"].agg(
        mean_coefficient="mean",
        median_coefficient="median",
        mean_abs_coefficient=lambda x: float(np.mean(np.abs(x))),
        sign_consistency=lambda x: float(max(np.mean(x > 0), np.mean(x < 0))),
        fold_count="count",
    )
    out["feature_group"] = out["feature"].map(feature_group)
    return out.sort_values(["mean_abs_coefficient", "sign_consistency"], ascending=[False, False])


def feature_group(feature: str) -> str:
    if feature.startswith("interact__sic2_"):
        return "sic2_x_macro_regime_interaction"
    if feature.startswith("interact__firm_"):
        return "firm_x_macro_interaction"
    if feature.startswith("sic2_"):
        return "sic2_indicator"
    if feature.startswith("regime_"):
        return "macro_regime"
    if feature.startswith("macro_"):
        return "macro_base"
    if feature.startswith("firm_"):
        return "firm_base"
    return "other"


def summarize_group_metrics(predictions: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in predictions.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        metric = classification_metrics_from_frame(group)
        row = dict(zip(group_columns, keys, strict=False))
        row.update(metric)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)


def summarize_regime_metrics(predictions: pd.DataFrame, regime_columns: list[str]) -> pd.DataFrame:
    rows = []
    for model, model_df in predictions.groupby("model"):
        for regime_col in regime_columns:
            if regime_col not in model_df.columns:
                continue
            for value, group in model_df.groupby(regime_col, dropna=False):
                row = {"model": model, "regime": regime_col, "regime_value": int(value)}
                row.update(classification_metrics_from_frame(group))
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_industry_regime_metrics(predictions: pd.DataFrame, regime_columns: list[str]) -> pd.DataFrame:
    rows = []
    for (model, industry), model_df in predictions.groupby(["model", "industry_id"], dropna=False):
        for regime_col in regime_columns:
            if regime_col not in model_df.columns:
                continue
            for value, group in model_df.groupby(regime_col, dropna=False):
                row = {"model": model, "industry_id": industry, "regime": regime_col, "regime_value": int(value)}
                row.update(classification_metrics_from_frame(group))
                rows.append(row)
    return pd.DataFrame(rows)


def classification_metrics_from_frame(group: pd.DataFrame) -> dict:
    y_true = group["actual_outperform"].to_numpy(dtype=bool)
    y_pred = group["predicted_outperform"].to_numpy(dtype=bool)
    probability = group["predicted_probability_outperform"].to_numpy(dtype=float)
    tp = int(np.sum(y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    positive_recall = tp / (tp + fn) if (tp + fn) else np.nan
    negative_recall = tn / (tn + fp) if (tn + fp) else np.nan
    auc = np.nan
    if len(np.unique(y_true)) == 2 and np.nanstd(probability) > 1e-12:
        auc = float(roc_auc_score(y_true, probability))
    company_year_cols = ["firm_id", "prediction_year"]
    unique_company_years = group[company_year_cols].drop_duplicates().shape[0] if set(company_year_cols).issubset(group.columns) else np.nan
    return {
        "validation_observations": int(len(group)),
        "unique_company_years": int(unique_company_years) if not pd.isna(unique_company_years) else np.nan,
        "accuracy": float(np.mean(y_true == y_pred)) if len(group) else np.nan,
        "balanced_accuracy": float(np.nanmean([positive_recall, negative_recall])),
        "precision_outperform": tp / (tp + fp) if (tp + fp) else np.nan,
        "recall_outperform": positive_recall,
        "auc": auc,
        "actual_outperform_rate": float(np.mean(y_true)) if len(group) else np.nan,
        "predicted_outperform_rate": float(np.mean(y_pred)) if len(group) else np.nan,
    }


def summarize_confidence_slices(predictions: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    by = by or ["model"]
    rows = []
    for keys, group in predictions.groupby(by, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(by, keys, strict=False))
        for top_share in (0.10, 0.20, 0.30, 0.40, 0.50):
            n = max(1, int(np.ceil(len(group) * top_share)))
            selected = group.nlargest(n, "predicted_probability_outperform")
            row = base.copy()
            row.update(
                {
                    "slice": f"top_{int(top_share * 100)}pct_predicted_probability",
                    "selected_validation_observations": int(len(selected)),
                    "selected_unique_company_years": int(selected[["firm_id", "prediction_year"]].drop_duplicates().shape[0]),
                    "actual_outperform_rate": float(selected["actual_outperform"].mean()),
                    "mean_predicted_probability": float(selected["predicted_probability_outperform"].mean()),
                    "min_predicted_probability": float(selected["predicted_probability_outperform"].min()),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def build_summary(
    config: PooledMacroExperimentConfig,
    df: pd.DataFrame,
    feature_columns: list[str],
    metadata: dict,
    metrics: pd.DataFrame,
    confidence_slices: pd.DataFrame,
    feature_summary: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    metric_columns = ["accuracy", "balanced_accuracy", "precision_outperform", "recall_outperform", "auc"]
    overall = metrics.groupby("model")[metric_columns].mean().reset_index().to_dict(orient="records")
    top_confidence = confidence_slices.to_dict(orient="records")
    top_logistic_features = (
        feature_summary.head(25)[["feature", "feature_group", "mean_coefficient", "mean_abs_coefficient", "sign_consistency"]]
        .to_dict(orient="records")
        if not feature_summary.empty
        else []
    )
    return {
        "experiment": "experiment_4_pooled_macro_interactions",
        "dataset_path": config.dataset_path,
        "target_column": config.target_column,
        "output_dir": config.output_dir,
        "rows": int(len(df)),
        "unique_ciks": int(df["cik"].nunique()),
        "prediction_years": [int(x) for x in sorted(df["prediction_year"].unique())],
        "models": ["logistic_macro_interactions", "hist_gradient_boosting_macro_interactions"],
        "cv_design": {
            "type": "pooled repeated stratified k-fold",
            "k_folds": config.k_folds,
            "repetitions": config.repetitions,
            "stratification": "industry_id x actual_outperform where feasible, with target-only fallback",
        },
        "feature_count_total": len(feature_columns),
        "feature_metadata_counts": {
            key: value for key, value in metadata.items() if key.endswith("_count") or key == "total_feature_count"
        },
        "overall_metrics_mean": overall,
        "top_confidence_slices": top_confidence,
        "top_logistic_features_by_abs_standardized_coefficient": top_logistic_features,
        "outputs": {name: str(path) for name, path in paths.items()},
    }
