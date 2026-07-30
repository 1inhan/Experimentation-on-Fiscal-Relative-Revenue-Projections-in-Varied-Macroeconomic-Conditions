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
from .ridge_experiment import TARGET


@dataclass(frozen=True)
class IndustryMacroFiLMConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    exp7_predictions_path: str = "experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"
    output_dir: str = "experiments/experiment_45_industry_macro_film_net"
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


class IndustryMacroFiLMNet(nn.Module):
    """Custom architecture for macro-conditioned, industry-relative firm outperformance."""

    def __init__(self, n_firm: int, n_macro: int, n_industries: int, industry_dim: int = 16, hidden: int = 128) -> None:
        super().__init__()
        self.industry_embedding = nn.Embedding(n_industries, industry_dim)
        self.firm_encoder = nn.Sequential(
            nn.Linear(n_firm, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.macro_encoder = nn.Sequential(
            nn.Linear(n_macro, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
        )
        condition_dim = 48 + industry_dim
        self.gamma = nn.Linear(condition_dim, hidden)
        self.beta = nn.Linear(condition_dim, hidden)
        self.base_head = nn.Linear(hidden, 1)
        self.industry_residual = nn.Linear(industry_dim, 1)
        self.macro_residual = nn.Linear(48, 1)
        self.interaction_head = nn.Sequential(
            nn.Linear(hidden + 48 + industry_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden, 1),
        )

    def forward(self, firm_x: torch.Tensor, macro_x: torch.Tensor, industry_id: torch.Tensor) -> torch.Tensor:
        firm = self.firm_encoder(firm_x)
        macro = self.macro_encoder(macro_x)
        industry = self.industry_embedding(industry_id)
        condition = torch.cat([macro, industry], dim=1)
        modulated = firm * (1.0 + 0.25 * torch.tanh(self.gamma(condition))) + 0.25 * self.beta(condition)
        logit = (
            self.base_head(modulated)
            + self.industry_residual(industry)
            + self.macro_residual(macro)
            + self.interaction_head(torch.cat([modulated, macro, industry], dim=1))
        )
        return logit.squeeze(-1)


def run_industry_macro_film_experiment(config: IndustryMacroFiLMConfig = IndustryMacroFiLMConfig()) -> dict:
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str})
    df = df[df[config.target_column].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[config.target_column].to_numpy(dtype=float) > 0
    firm_columns = [c for c in df.columns if c.startswith("firm_") and c.endswith("_lag1")]
    macro_columns = [c for c in df.columns if c.startswith("macro_") and c.endswith("_lag1")]
    for regime_name, source_column, _ in REGIME_SPECS:
        if source_column in df.columns:
            macro_columns.append(regime_name)
    macro_columns = sorted(set(macro_columns))

    predictions = []
    metrics = []
    years = [
        int(y)
        for y in sorted(df["prediction_year"].unique())
        if config.start_test_year <= int(y) <= config.end_test_year
        and len([p for p in sorted(df["prediction_year"].unique()) if int(p) < int(y)]) >= config.min_train_years
    ]
    for test_year in years:
        result = run_one_year(df, firm_columns, macro_columns, test_year, config)
        predictions.append(result["predictions"])
        metrics.append(result["metrics"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_df = pd.DataFrame(metrics)
    exp7_compare = build_exp7_comparison(predictions_df, config)
    metrics_by_model = aggregate_metrics(pd.concat([predictions_df, exp7_compare], ignore_index=True), ["model"])
    metrics_by_year = aggregate_metrics(pd.concat([predictions_df, exp7_compare], ignore_index=True), ["model", "prediction_year"])
    top10_overall = top_fraction_precision(pd.concat([predictions_df, exp7_compare], ignore_index=True), ["model"], 0.10)
    top10_by_year = top_fraction_precision(pd.concat([predictions_df, exp7_compare], ignore_index=True), ["model", "prediction_year"], 0.10)

    predictions_df.to_csv(output_dir / "film_net_predictions.csv", index=False)
    exp7_compare.to_csv(output_dir / "exp7_same_rows_predictions.csv", index=False)
    metrics_df.to_csv(output_dir / "metrics_by_year_raw.csv", index=False)
    metrics_by_model.to_csv(output_dir / "metrics_by_model.csv", index=False)
    metrics_by_year.to_csv(output_dir / "metrics_by_year.csv", index=False)
    top10_overall.to_csv(output_dir / "top_decile_precision_overall.csv", index=False)
    top10_by_year.to_csv(output_dir / "top_decile_precision_by_year.csv", index=False)
    (output_dir / "feature_groups.json").write_text(
        json.dumps({"firm_columns": firm_columns, "macro_columns": macro_columns}, indent=2, sort_keys=True)
    )
    (output_dir / "experiment_config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = {
        "experiment": "experiment_45_industry_macro_film_net",
        "architecture": "custom industry-macro FiLM residual neural network",
        "test_years": years,
        "feature_counts": {"firm": len(firm_columns), "macro_and_regime": len(macro_columns)},
        "metrics_by_model": metrics_by_model.sort_values("accuracy", ascending=False).to_dict(orient="records"),
        "top10_precision": top10_overall.sort_values("precision", ascending=False).to_dict(orient="records"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def add_regimes(train_df: pd.DataFrame, all_df: pd.DataFrame) -> pd.DataFrame:
    out = all_df.copy()
    for regime_name, source_column, rule in REGIME_SPECS:
        if source_column not in out.columns:
            continue
        values = pd.to_numeric(out[source_column], errors="coerce")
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
        out[regime_name] = regime.astype(float).fillna(0.0)
    return out


def run_one_year(df: pd.DataFrame, firm_columns: list[str], macro_columns: list[str], test_year: int, config: IndustryMacroFiLMConfig) -> dict:
    train_mask = df["prediction_year"] < test_year
    test_mask = df["prediction_year"] == test_year
    train_df_raw = df.loc[train_mask].copy()
    test_df_raw = df.loc[test_mask].copy()
    transformed = add_regimes(train_df_raw, pd.concat([train_df_raw, test_df_raw], ignore_index=True))
    train_df = transformed.iloc[: len(train_df_raw)].copy()
    test_df = transformed.iloc[len(train_df_raw) :].copy()

    firm_train, firm_test, kept_firm = preprocess_features(train_df[firm_columns], test_df[firm_columns], config, scale=True)
    macro_train, macro_test, kept_macro = preprocess_features(train_df[macro_columns], test_df[macro_columns], config, scale=True)

    industries = sorted(train_df["industry_id"].fillna("missing").astype(str).unique())
    industry_map = {industry: i for i, industry in enumerate(industries)}
    missing_id = len(industry_map)
    train_industry = train_df["industry_id"].fillna("missing").astype(str).map(industry_map).fillna(missing_id).to_numpy(dtype=np.int64)
    test_industry = test_df["industry_id"].fillna("missing").astype(str).map(industry_map).fillna(missing_id).to_numpy(dtype=np.int64)

    y_train = train_df["actual_outperform"].to_numpy(dtype=np.float32)
    y_test = test_df["actual_outperform"].to_numpy(dtype=bool)
    train_pos, valid_pos = train_test_split(
        np.arange(len(y_train)),
        test_size=0.16,
        random_state=config.random_seed + test_year,
        stratify=y_train.astype(int),
    )
    model = IndustryMacroFiLMNet(
        n_firm=len(kept_firm),
        n_macro=len(kept_macro),
        n_industries=len(industry_map) + 1,
    )
    probability = fit_model(model, firm_train, macro_train, train_industry, y_train, firm_test, macro_test, test_industry, train_pos, valid_pos, config, test_year)

    base = test_df[["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]].copy()
    base["target_primary_industry_relative_growth"] = test_df[config.target_column].to_numpy(dtype=float)
    base["actual_outperform"] = y_test
    base["model"] = "industry_macro_film_net"
    base["predicted_probability_outperform"] = probability
    base["predicted_outperform"] = probability >= 0.5
    return {"predictions": base, "metrics": metric_row(y_test, probability, "industry_macro_film_net", test_year)}


def fit_model(
    model: IndustryMacroFiLMNet,
    firm_train: np.ndarray,
    macro_train: np.ndarray,
    industry_train: np.ndarray,
    y_train: np.ndarray,
    firm_test: np.ndarray,
    macro_test: np.ndarray,
    industry_test: np.ndarray,
    train_pos: np.ndarray,
    valid_pos: np.ndarray,
    config: IndustryMacroFiLMConfig,
    test_year: int,
) -> np.ndarray:
    torch.manual_seed(config.random_seed + test_year * 101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    f = torch.tensor(firm_train, dtype=torch.float32)
    m = torch.tensor(macro_train, dtype=torch.float32)
    ind = torch.tensor(industry_train, dtype=torch.long)
    y = torch.tensor(y_train, dtype=torch.float32)
    ds = TensorDataset(f[train_pos], m[train_pos], ind[train_pos], y[train_pos])
    loader = DataLoader(ds, batch_size=config.batch_size, shuffle=True)
    pos = float(y[train_pos].sum().item())
    neg = float(len(train_pos) - pos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    valid = (
        f[valid_pos].to(device),
        m[valid_pos].to(device),
        ind[valid_pos].to(device),
        y[valid_pos].to(device),
    )
    best_state = None
    best_loss = float("inf")
    stale = 0
    for _ in range(config.epochs):
        model.train()
        for fb, mb, ib, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(fb.to(device), mb.to(device), ib.to(device)), yb.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            valid_loss = float(loss_fn(model(valid[0], valid[1], valid[2]), valid[3]).item())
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
    out = []
    ft = torch.tensor(firm_test, dtype=torch.float32)
    mt = torch.tensor(macro_test, dtype=torch.float32)
    it = torch.tensor(industry_test, dtype=torch.long)
    with torch.no_grad():
        for start in range(0, len(ft), config.batch_size):
            logits = model(ft[start:start + config.batch_size].to(device), mt[start:start + config.batch_size].to(device), it[start:start + config.batch_size].to(device))
            out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


def build_exp7_comparison(predictions: pd.DataFrame, config: IndustryMacroFiLMConfig) -> pd.DataFrame:
    exp7 = pd.read_csv(config.exp7_predictions_path, dtype={"firm_id": str})
    exp7 = exp7[exp7["prediction_kind"].eq("future_holdout")].copy()
    exp7 = exp7[["firm_id", "prediction_year", "predicted_probability_outperform"]].rename(
        columns={"predicted_probability_outperform": "exp7_probability"}
    )
    out = predictions.drop(columns=["model", "predicted_probability_outperform", "predicted_outperform"]).merge(
        exp7, on=["firm_id", "prediction_year"], how="inner", validate="one_to_one"
    )
    out["model"] = "exp7_hgb_benchmark_same_rows"
    out["predicted_probability_outperform"] = out["exp7_probability"].astype(float)
    out["predicted_outperform"] = out["predicted_probability_outperform"] >= 0.5
    return out.drop(columns=["exp7_probability"])


def metric_row(y_true: np.ndarray, probability: np.ndarray, model: str, year: int) -> dict:
    pred = probability >= 0.5
    auc = np.nan
    if len(np.unique(y_true)) == 2 and np.nanstd(probability) > 1e-12:
        auc = float(roc_auc_score(y_true, probability))
    return {
        "prediction_year": int(year),
        "model": model,
        "rows": int(len(y_true)),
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
        row.update(metric_row(y, p, str(row.get("model", "group")), int(group["prediction_year"].max())))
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
    print(json.dumps(run_industry_macro_film_experiment(), indent=2, sort_keys=True))
