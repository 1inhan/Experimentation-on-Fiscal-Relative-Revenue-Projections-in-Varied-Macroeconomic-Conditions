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
from .pooled_macro_experiment import REGIME_SPECS
from .ridge_experiment import TARGET, select_feature_columns


@dataclass(frozen=True)
class RewardMarginPolicyConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    exp7_predictions_path: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    output_dir: str = "experiments/experiment_46_reward_margin_policy_net"
    target_column: str = TARGET
    start_test_year: int = 2016
    end_test_year: int = 2024
    min_train_years: int = 3
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99
    epochs: int = 18
    batch_size: int = 1024
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    patience: int = 4
    wrong_penalty: float = 3.0
    middle_penalty: float = 1.5
    confidence_reward: float = 0.25


class RewardMarginPolicyNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 256) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.22),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(hidden, 96),
            nn.SiLU(),
            nn.Dropout(0.10),
        )
        self.logit = nn.Linear(96, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit(self.body(x)).squeeze(-1)


def reward_margin_loss(logits: torch.Tensor, y: torch.Tensor, config: RewardMarginPolicyConfig) -> torch.Tensor:
    signed_y = y * 2.0 - 1.0
    margin = signed_y * logits
    wrong_or_weak = torch.nn.functional.softplus(-margin)
    p = torch.sigmoid(logits)
    middle = 1.0 - torch.abs(p - 0.5) * 2.0
    wrong_prob = torch.sigmoid(-margin)
    loss = config.wrong_penalty * wrong_or_weak
    loss = loss + config.middle_penalty * middle * (0.25 + wrong_prob)
    loss = loss - config.confidence_reward * torch.abs(p - 0.5) * (1.0 - wrong_prob)
    return loss.mean()


def run_reward_margin_policy_experiment(config: RewardMarginPolicyConfig = RewardMarginPolicyConfig()) -> dict:
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0
    predictions = []
    for test_year in eligible_years(df, config):
        predictions.append(run_one_year(df, test_year, config))
    pred_df = pd.concat(predictions, ignore_index=True)
    exp7 = build_exp7_comparison(pred_df, config)
    all_pred = pd.concat([pred_df, exp7], ignore_index=True)
    metrics_by_model = aggregate_metrics(all_pred, ["model"])
    metrics_by_year = aggregate_metrics(all_pred, ["model", "prediction_year"])
    top10 = top_fraction_precision(all_pred, ["model"], 0.10)
    top10_by_year = top_fraction_precision(all_pred, ["model", "prediction_year"], 0.10)

    pred_df.to_csv(output_dir / "reward_policy_predictions.csv", index=False)
    exp7.to_csv(output_dir / "exp7_same_rows_predictions.csv", index=False)
    metrics_by_model.to_csv(output_dir / "metrics_by_model.csv", index=False)
    metrics_by_year.to_csv(output_dir / "metrics_by_year.csv", index=False)
    top10.to_csv(output_dir / "top_decile_precision_overall.csv", index=False)
    top10_by_year.to_csv(output_dir / "top_decile_precision_by_year.csv", index=False)
    (output_dir / "experiment_config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = {
        "experiment": "experiment_46_reward_margin_policy_net",
        "objective": "custom reward/margin neural policy: heavy wrong-prediction penalty plus extra penalty for indecisive middle outputs",
        "metrics_by_model": metrics_by_model.sort_values("accuracy", ascending=False).to_dict(orient="records"),
        "top10_precision": top10.sort_values("precision", ascending=False).to_dict(orient="records"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def eligible_years(df: pd.DataFrame, config: RewardMarginPolicyConfig) -> list[int]:
    years = sorted(int(y) for y in df["prediction_year"].unique())
    return [
        y
        for y in years
        if config.start_test_year <= y <= config.end_test_year and len([p for p in years if p < y]) >= config.min_train_years
    ]


def build_feature_matrix(df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, config: RewardMarginPolicyConfig) -> tuple[np.ndarray, np.ndarray]:
    feature_columns = select_feature_columns(df, target_column=config.target_column)
    regime_frame = df.copy()
    train_df = df.iloc[train_idx]
    for regime_name, source_column, rule in REGIME_SPECS:
        if source_column not in df.columns:
            continue
        values = pd.to_numeric(df[source_column], errors="coerce")
        train_values = pd.to_numeric(train_df[source_column], errors="coerce")
        if rule == "above_median":
            regime = values > float(train_values.median(skipna=True))
        elif rule == "below_median":
            regime = values < float(train_values.median(skipna=True))
        elif rule == "below_zero":
            regime = values < 0.0
        elif rule == "above_zero":
            regime = values > 0.0
        else:
            raise ValueError(rule)
        regime_frame[regime_name] = regime.astype(float).fillna(0.0)
        feature_columns.append(regime_name)
    industry_dummies = pd.get_dummies(regime_frame["industry_id"].fillna("missing").astype(str), prefix="sic2", dtype=float)
    x = pd.concat([regime_frame[feature_columns], industry_dummies], axis=1)
    return preprocess_features(x.iloc[train_idx], x.iloc[test_idx], config, scale=True)[:2]


def run_one_year(df: pd.DataFrame, test_year: int, config: RewardMarginPolicyConfig) -> pd.DataFrame:
    train_idx = np.flatnonzero((df["prediction_year"] < test_year).to_numpy())
    test_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
    x_train, x_test = build_feature_matrix(df, train_idx, test_idx, config)
    y_train = df.iloc[train_idx]["actual_outperform"].to_numpy(dtype=np.float32)
    y_test = df.iloc[test_idx]["actual_outperform"].to_numpy(dtype=bool)
    train_pos, valid_pos = train_test_split(
        np.arange(len(y_train)),
        test_size=0.16,
        random_state=config.random_seed + test_year,
        stratify=y_train.astype(int),
    )
    probability = fit_model(x_train, y_train, x_test, train_pos, valid_pos, config, test_year)
    base = df.iloc[test_idx][["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]].copy()
    base["target_primary_industry_relative_growth"] = df.iloc[test_idx][config.target_column].to_numpy(dtype=float)
    base["actual_outperform"] = y_test
    base["model"] = "reward_margin_policy_net"
    base["predicted_probability_outperform"] = probability
    base["predicted_outperform"] = probability >= 0.5
    return base


def fit_model(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, train_pos: np.ndarray, valid_pos: np.ndarray, config: RewardMarginPolicyConfig, test_year: int) -> np.ndarray:
    torch.manual_seed(config.random_seed + test_year * 97)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RewardMarginPolicyNet(x_train.shape[1]).to(device)
    x = torch.tensor(x_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x[train_pos], y[train_pos]), batch_size=config.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    xv = x[valid_pos].to(device)
    yv = y[valid_pos].to(device)
    best_score = -float("inf")
    best_state = None
    stale = 0
    for _ in range(config.epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = reward_margin_loss(model(xb.to(device)), yb.to(device), config)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(xv)).cpu().numpy()
        pred = p >= 0.5
        score = accuracy_score(yv.cpu().numpy().astype(bool), pred) - 0.15 * np.mean(1.0 - np.abs(p - 0.5) * 2.0)
        if score > best_score + 1e-5:
            best_score = float(score)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    xt = torch.tensor(x_test, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for start in range(0, len(xt), config.batch_size):
            out.append(torch.sigmoid(model(xt[start:start + config.batch_size].to(device))).cpu().numpy())
    return np.concatenate(out)


def build_exp7_comparison(predictions: pd.DataFrame, config: RewardMarginPolicyConfig) -> pd.DataFrame:
    exp7 = pd.read_csv(config.exp7_predictions_path, dtype={"firm_id": str})
    exp7 = exp7[exp7["prediction_kind"].eq("future_holdout")][["firm_id", "prediction_year", "predicted_probability_outperform"]]
    out = predictions.drop(columns=["model", "predicted_probability_outperform", "predicted_outperform"]).merge(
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
    print(json.dumps(run_reward_margin_policy_experiment(), indent=2, sort_keys=True))
