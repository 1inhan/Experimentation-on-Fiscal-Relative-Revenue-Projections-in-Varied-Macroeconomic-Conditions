from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model_sequence import preprocess_features
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame


@dataclass(frozen=True)
class HardCaseDeepConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    exp7_predictions_path: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    output_dir: str = "experiments/experiment_44_hard_case_deep_learning"
    target_column: str = TARGET
    start_test_year: int = 2016
    end_test_year: int = 2024
    hard_confidence_threshold: float = 0.80
    min_train_years: int = 3
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    epochs: int = 10
    batch_size: int = 1024
    learning_rate: float = 0.001
    weight_decay: float = 0.0005
    patience: int = 3


class ResidualMLP(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 384),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(384, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class GatedCrossNetwork(nn.Module):
    def __init__(self, n_features: int, hidden: int = 256, cross_layers: int = 3) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, n_features),
            nn.Sigmoid(),
        )
        self.cross_weights = nn.ParameterList([nn.Parameter(torch.empty(n_features)) for _ in range(cross_layers)])
        self.cross_biases = nn.ParameterList([nn.Parameter(torch.zeros(n_features)) for _ in range(cross_layers)])
        self.deep = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.head = nn.Sequential(
            nn.Linear(n_features + hidden // 2, 96),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(96, 1),
        )
        for weight in self.cross_weights:
            nn.init.normal_(weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = x * self.gate(x)
        crossed = gated
        for weight, bias in zip(self.cross_weights, self.cross_biases, strict=True):
            scalar = torch.matmul(crossed, weight).unsqueeze(1)
            crossed = gated * scalar + bias + crossed
        deep = self.deep(gated)
        return self.head(torch.cat([crossed, deep], dim=1)).squeeze(-1)


def run_hard_case_deep_experiment(config: HardCaseDeepConfig = HardCaseDeepConfig()) -> dict:
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0
    df["_row_id"] = np.arange(len(df))

    exp7 = pd.read_csv(config.exp7_predictions_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    exp7 = exp7[exp7["prediction_kind"].eq("future_holdout")].copy()
    exp7["exp7_probability"] = exp7["predicted_probability_outperform"].astype(float)
    exp7["exp7_confidence"] = np.maximum(exp7["exp7_probability"], 1.0 - exp7["exp7_probability"])
    exp7 = exp7[
        [
            "firm_id",
            "prediction_year",
            "exp7_probability",
            "exp7_confidence",
            "predicted_outperform",
        ]
    ].rename(columns={"predicted_outperform": "exp7_predicted_outperform"})

    merged = df.merge(exp7, on=["firm_id", "prediction_year"], how="inner", validate="one_to_one").reset_index(drop=True)
    merged["_pos"] = np.arange(len(merged))
    merged["is_hard_case"] = merged["exp7_confidence"] < config.hard_confidence_threshold

    years = [
        int(year)
        for year in sorted(merged["prediction_year"].unique())
        if config.start_test_year <= int(year) <= config.end_test_year
    ]
    predictions = []
    metrics = []
    for test_year in years:
        prior_years = [int(year) for year in sorted(merged["prediction_year"].unique()) if int(year) < test_year]
        if len(prior_years) < config.min_train_years:
            continue
        result = run_one_year(merged, test_year, config)
        predictions.append(result["predictions"])
        metrics.extend(result["metrics"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_df = pd.DataFrame(metrics)
    summary = build_summary(config, predictions_df, metrics_df)

    metrics_by_model = aggregate_metrics(predictions_df, ["model"])
    metrics_by_year = aggregate_metrics(predictions_df, ["model", "prediction_year"])
    top_decile_by_year = top_fraction_precision(predictions_df, ["model", "prediction_year"], 0.10)
    top_decile_overall = top_fraction_precision(predictions_df, ["model"], 0.10)

    predictions_df.to_csv(output_dir / "hard_case_predictions.csv", index=False)
    metrics_df.to_csv(output_dir / "metrics_by_year_raw.csv", index=False)
    metrics_by_model.to_csv(output_dir / "metrics_by_model.csv", index=False)
    metrics_by_year.to_csv(output_dir / "metrics_by_year.csv", index=False)
    top_decile_by_year.to_csv(output_dir / "top_decile_precision_by_year.csv", index=False)
    top_decile_overall.to_csv(output_dir / "top_decile_precision_overall.csv", index=False)
    (output_dir / "experiment_config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def run_one_year(df: pd.DataFrame, test_year: int, config: HardCaseDeepConfig) -> dict:
    train_mask = (df["prediction_year"] < test_year) & df["is_hard_case"]
    test_mask = (df["prediction_year"] == test_year) & df["is_hard_case"]
    train_idx = df.loc[train_mask, "_pos"].to_numpy(dtype=int)
    test_idx = df.loc[test_mask, "_pos"].to_numpy(dtype=int)

    temporal_config = TemporalExperimentConfig(
        dataset_path=config.dataset_path,
        output_dir=config.output_dir,
        target_column=config.target_column,
        min_train_years=config.min_train_years,
        rolling_windows=(),
        random_seed=config.random_seed,
        winsorize_lower=config.winsorize_lower,
        winsorize_upper=config.winsorize_upper,
    )
    source_df = df.sort_values("_pos").reset_index(drop=True)
    feature_frame, feature_columns, _ = build_temporal_feature_frame(source_df, train_idx, temporal_config)
    x_train = feature_frame.iloc[train_idx][feature_columns]
    x_test = feature_frame.iloc[test_idx][feature_columns]
    x_train_np, x_test_np, _ = preprocess_features(x_train, x_test, temporal_config, scale=True)

    y_train = source_df.iloc[train_idx]["actual_outperform"].to_numpy(dtype=np.float32)
    y_test = source_df.iloc[test_idx]["actual_outperform"].to_numpy(dtype=np.float32)
    base = source_df.iloc[test_idx][
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = source_df.iloc[test_idx][config.target_column].to_numpy(dtype=float)
    base["actual_outperform"] = y_test.astype(bool)
    base["exp7_probability"] = source_df.iloc[test_idx]["exp7_probability"].to_numpy(dtype=float)
    base["exp7_confidence"] = source_df.iloc[test_idx]["exp7_confidence"].to_numpy(dtype=float)

    probabilities = {
        "exp7_hgb_on_same_hard_cases": base["exp7_probability"].to_numpy(dtype=float),
        "always_zero_on_same_hard_cases": np.zeros(len(base), dtype=float),
    }

    train_pos, valid_pos = train_test_split(
        np.arange(len(y_train)),
        test_size=0.18,
        random_state=config.random_seed + test_year,
        stratify=y_train.astype(int),
    )
    seed = config.random_seed + test_year * 17
    probabilities["deep_residual_mlp_hard_cases"] = fit_torch_model(
        ResidualMLP(x_train_np.shape[1]),
        x_train_np,
        y_train,
        x_test_np,
        train_pos,
        valid_pos,
        config,
        seed,
    )
    probabilities["gated_cross_network_hard_cases"] = fit_torch_model(
        GatedCrossNetwork(x_train_np.shape[1]),
        x_train_np,
        y_train,
        x_test_np,
        train_pos,
        valid_pos,
        config,
        seed + 1,
    )
    probabilities["deep_average_ensemble_hard_cases"] = np.mean(
        [
            probabilities["deep_residual_mlp_hard_cases"],
            probabilities["gated_cross_network_hard_cases"],
        ],
        axis=0,
    )
    probabilities["deep_hgb_probability_blend_hard_cases"] = np.mean(
        [
            probabilities["deep_average_ensemble_hard_cases"],
            probabilities["exp7_hgb_on_same_hard_cases"],
        ],
        axis=0,
    )

    prediction_frames = []
    metrics = []
    for model_name, probability in probabilities.items():
        out = base.copy()
        out["model"] = model_name
        out["predicted_probability_outperform"] = probability
        out["predicted_outperform"] = probability >= 0.5
        prediction_frames.append(out)
        metrics.append(metric_row(y_test.astype(bool), probability, model_name, test_year, len(train_idx), len(test_idx)))
    return {"predictions": pd.concat(prediction_frames, ignore_index=True), "metrics": metrics}


def fit_torch_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    train_pos: np.ndarray,
    valid_pos: np.ndarray,
    config: HardCaseDeepConfig,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    x = torch.tensor(x_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32)
    ds = TensorDataset(x[train_pos], y[train_pos])
    loader = DataLoader(ds, batch_size=config.batch_size, shuffle=True, drop_last=False)
    x_valid = x[valid_pos].to(device)
    y_valid = y[valid_pos].to(device)
    pos = float(y[train_pos].sum().item())
    neg = float(len(train_pos) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    best_state = None
    best_loss = float("inf")
    stale = 0
    for _ in range(config.epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            valid_loss = float(loss_fn(model(x_valid), y_valid).item())
        if valid_loss < best_loss - 1e-5:
            best_loss = valid_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    probs = []
    test_tensor = torch.tensor(x_test, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(test_tensor), config.batch_size):
            logits = model(test_tensor[start : start + config.batch_size].to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def metric_row(y_true: np.ndarray, probability: np.ndarray, model_name: str, year: int, train_rows: int, test_rows: int) -> dict:
    pred = probability >= 0.5
    auc = np.nan
    if len(np.unique(y_true)) == 2 and np.nanstd(probability) > 1e-12:
        auc = float(roc_auc_score(y_true, probability))
    return {
        "prediction_year": int(year),
        "model": model_name,
        "train_hard_rows": int(train_rows),
        "test_hard_rows": int(test_rows),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision_outperform": float(precision_score(y_true, pred, zero_division=0)),
        "recall_outperform": float(recall_score(y_true, pred, zero_division=0)),
        "auc": auc,
        "actual_outperform_rate": float(np.mean(y_true)),
        "predicted_positive_rate": float(np.mean(pred)),
    }


def aggregate_metrics(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in predictions.groupby(by, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        y = group["actual_outperform"].to_numpy(dtype=bool)
        p = group["predicted_probability_outperform"].to_numpy(dtype=float)
        row = {column: value for column, value in zip(by, keys, strict=True)}
        row.update(metric_row(y, p, str(row.get("model", "group")), int(group["prediction_year"].max()), 0, len(group)))
        row["rows"] = int(len(group))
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
        row["top_fraction"] = float(fraction)
        row["precision"] = float(top["actual_outperform"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary(config: HardCaseDeepConfig, predictions: pd.DataFrame, metrics: pd.DataFrame) -> dict:
    overall = aggregate_metrics(predictions, ["model"]).sort_values("accuracy", ascending=False)
    top10 = top_fraction_precision(predictions, ["model"], 0.10).sort_values("precision", ascending=False)
    return {
        "experiment": "experiment_44_hard_case_deep_learning",
        "hard_case_definition": f"Exp7 confidence < {config.hard_confidence_threshold}",
        "test_years": [int(y) for y in sorted(predictions["prediction_year"].unique())],
        "overall_accuracy_rank": overall.to_dict(orient="records"),
        "overall_top10_precision_rank": top10.to_dict(orient="records"),
    }


if __name__ == "__main__":
    print(json.dumps(run_hard_case_deep_experiment(), indent=2, sort_keys=True))
