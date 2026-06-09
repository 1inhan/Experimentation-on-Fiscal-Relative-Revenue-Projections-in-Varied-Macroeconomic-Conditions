from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET


@dataclass(frozen=True)
class OneYearTransferConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_9_one_year_transfer_firm_only"
    target_column: str = TARGET
    start_test_year: int = 2012
    end_test_year: int = 2024
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    hgb_max_iter: int = 300
    include_industry_dummies: bool = True


def run_one_year_transfer_experiment(config: OneYearTransferConfig = OneYearTransferConfig()) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0

    feature_frame, feature_columns, metadata = build_firm_only_feature_frame(df, config)
    years = sorted(int(year) for year in df["prediction_year"].unique())
    test_years = [
        year
        for year in years
        if config.start_test_year <= year <= config.end_test_year and year - 1 in years
    ]
    if not test_years:
        raise ValueError("No eligible one-year transfer test years.")

    predictions = []
    metrics = []
    splits = []
    for test_year in test_years:
        train_idx = np.flatnonzero((df["prediction_year"] == test_year - 1).to_numpy())
        valid_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
        result = fit_one_year_transfer_split(df, feature_frame, feature_columns, train_idx, valid_idx, test_year, config)
        predictions.append(result["predictions"])
        metrics.append(result["metrics"])
        splits.append(
            {
                "method": "one_year_transfer_firm_only",
                "train_prediction_year": int(test_year - 1),
                "test_prediction_year": int(test_year),
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(valid_idx)),
            }
        )

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_by_split = pd.DataFrame(metrics)
    metrics_by_model = summarize_group_metrics(predictions_df, ["model", "method"])
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "method", "prediction_year"])
    metrics_by_industry = summarize_group_metrics(predictions_df, ["model", "method", "industry_id"])
    confidence_slices = summarize_confidence_slices(predictions_df, by=["model", "method"])
    confidence_slices_by_year = summarize_confidence_slices(predictions_df, by=["model", "method", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "transfer_splits": output_dir / "transfer_splits.csv",
        "metrics_by_split": output_dir / "metrics_by_split.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "metrics_by_industry": output_dir / "metrics_by_industry.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "feature_metadata": output_dir / "feature_metadata.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    pd.DataFrame(splits).to_csv(paths["transfer_splits"], index=False)
    metrics_by_split.to_csv(paths["metrics_by_split"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    metrics_by_industry.to_csv(paths["metrics_by_industry"], index=False)
    confidence_slices.to_csv(paths["confidence_slices"], index=False)
    confidence_slices_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    paths["feature_metadata"].write_text(json.dumps(metadata, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_summary(config, df, test_years, metrics_by_model, confidence_slices, metadata, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def build_firm_only_feature_frame(df: pd.DataFrame, config: OneYearTransferConfig) -> tuple[pd.DataFrame, list[str], dict]:
    firm_columns = [
        column
        for column in df.columns
        if column.startswith("firm_")
        and column != config.target_column
        and pd.api.types.is_numeric_dtype(df[column])
    ]
    leakage_fragments = [
        "prediction_year",
        "target",
        "accession",
        "revenue_prediction_year",
        "growth_prediction_year",
        "industry_median_growth_prediction_year",
    ]
    firm_columns = [column for column in firm_columns if not any(fragment in column for fragment in leakage_fragments)]
    out = df[firm_columns].copy()
    industry_dummy_columns: list[str] = []
    if config.include_industry_dummies:
        industry_dummies = pd.get_dummies(df["industry_id"].fillna("missing").astype(str), prefix="sic2", dtype=float)
        industry_dummy_columns = industry_dummies.columns.tolist()
        out = pd.concat([out, industry_dummies], axis=1)
    feature_columns = out.columns.tolist()
    metadata = {
        "firm_feature_count": len(firm_columns),
        "firm_feature_columns": firm_columns,
        "industry_dummy_count": len(industry_dummy_columns),
        "industry_dummy_columns": industry_dummy_columns,
        "macro_feature_count": 0,
        "total_feature_count": len(feature_columns),
    }
    return out, feature_columns, metadata


def fit_one_year_transfer_split(
    df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    test_year: int,
    config: OneYearTransferConfig,
) -> dict:
    train_df = df.iloc[train_idx].copy()
    valid_df = df.iloc[valid_idx].copy()
    y_train = train_df["actual_outperform"].to_numpy(dtype=bool)
    y_valid = valid_df["actual_outperform"].to_numpy(dtype=bool)
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_valid = feature_frame.iloc[valid_idx][feature_columns]
    train_tree, valid_tree, _ = preprocess_features(x_train, x_valid, config, scale=False)

    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=config.hgb_max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=config.random_seed + test_year,
    )
    model.fit(train_tree, y_train)
    probability = model.predict_proba(valid_tree)[:, 1]
    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["method"] = "one_year_transfer_firm_only"
    base["train_prediction_year"] = int(test_year - 1)
    base["test_prediction_year"] = int(test_year)
    base["train_rows"] = int(len(train_idx))
    base["repetition"] = 0
    base["fold"] = int(test_year)

    predictions = prediction_frame(base, "hgb_one_year_transfer_firm_only", y_valid, probability)
    metrics = score_classification(
        y_valid,
        probability,
        probability >= 0.5,
        "hgb_one_year_transfer_firm_only",
        year=int(test_year),
        repetition=0,
        fold=int(test_year),
    )
    metrics["method"] = "one_year_transfer_firm_only"
    metrics["train_prediction_year"] = int(test_year - 1)
    metrics["test_prediction_year"] = int(test_year)
    metrics["train_rows"] = int(len(train_idx))
    metrics["test_rows"] = int(len(valid_idx))
    return {"predictions": predictions, "metrics": metrics}


def build_summary(
    config: OneYearTransferConfig,
    df: pd.DataFrame,
    test_years: list[int],
    metrics_by_model: pd.DataFrame,
    confidence_slices: pd.DataFrame,
    metadata: dict,
    paths: dict[str, Path],
) -> dict:
    top10 = confidence_slices[confidence_slices["slice"] == "top_10pct_predicted_probability"]
    return {
        "experiment": "experiment_9_one_year_transfer_firm_only",
        "dataset_path": config.dataset_path,
        "target_column": config.target_column,
        "output_dir": config.output_dir,
        "rows": int(len(df)),
        "unique_ciks": int(df["cik"].nunique()),
        "test_years": test_years,
        "design": {
            "train_rule": "train on one prediction year and test on the following prediction year",
            "example": "train on 2015 target rows built from 2014 features, then test 2016 target rows built from 2015 features",
            "features": "firm SEC features only, plus SIC2 dummies when enabled; no FRED macro features",
            "include_industry_dummies": config.include_industry_dummies,
        },
        "feature_metadata": metadata,
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "top10_confidence": top10.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
