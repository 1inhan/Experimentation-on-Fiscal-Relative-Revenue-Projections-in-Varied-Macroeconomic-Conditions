from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame, build_temporal_splits


@dataclass(frozen=True)
class AttentionSequenceConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_8_attention_sequences"
    target_column: str = TARGET
    min_train_years: int = 3
    max_sequence_length: int = 5
    d_model: int = 64
    hidden_dim: int = 64
    dropout: float = 0.15
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 256
    epochs: int = 35
    patience: int = 6
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99


class TemporalAttentionClassifier(nn.Module):
    def __init__(self, input_dim: int, d_model: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attention_score = nn.Linear(d_model, 1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.input_projection(x)
        scores = self.attention_score(hidden).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(hidden * weights.unsqueeze(-1), dim=1)
        last_hidden = hidden[:, -1, :]
        logits = self.classifier(torch.cat([pooled, last_hidden], dim=1)).squeeze(-1)
        return logits, weights


def run_attention_sequence_experiment(
    config: AttentionSequenceConfig = AttentionSequenceConfig(),
) -> dict:
    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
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
    )
    splits = [split for split in build_temporal_splits(df, temporal_config) if split["method"] == "expanding_window"]
    if not splits:
        raise ValueError("No eligible attention sequence splits.")

    prediction_frames = []
    metric_rows = []
    attention_rows = []
    metadata_rows = []
    for split in splits:
        result = fit_attention_split(df, split, config, temporal_config)
        prediction_frames.append(result["predictions"])
        metric_rows.append(result["metrics"])
        attention_rows.extend(result["attention_summary"])
        metadata_rows.append(result["feature_metadata"])

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics_by_split = pd.DataFrame(metric_rows)
    metrics_by_year = summarize_group_metrics(predictions, ["model", "method", "prediction_year"])
    metrics_by_model = summarize_group_metrics(predictions, ["model", "method"])
    metrics_by_industry = summarize_group_metrics(predictions, ["model", "method", "industry_id"])
    confidence_slices = summarize_confidence_slices(predictions, by=["model", "method"])
    confidence_slices_by_year = summarize_confidence_slices(predictions, by=["model", "method", "prediction_year"])
    attention_summary = pd.DataFrame(attention_rows)

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "metrics_by_split": output_dir / "metrics_by_split.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_industry": output_dir / "metrics_by_industry.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "attention_weight_summary": output_dir / "attention_weight_summary.csv",
        "feature_metadata_by_split": output_dir / "feature_metadata_by_split.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions.to_csv(paths["predictions"], index=False)
    metrics_by_split.to_csv(paths["metrics_by_split"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_industry.to_csv(paths["metrics_by_industry"], index=False)
    confidence_slices.to_csv(paths["confidence_slices"], index=False)
    confidence_slices_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    attention_summary.to_csv(paths["attention_weight_summary"], index=False)
    paths["feature_metadata_by_split"].write_text(json.dumps(metadata_rows, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    summary = build_attention_summary(config, df, splits, metrics_by_model, confidence_slices, paths)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def fit_attention_split(
    df: pd.DataFrame,
    split: dict,
    config: AttentionSequenceConfig,
    temporal_config: TemporalExperimentConfig,
) -> dict:
    train_mask = df["prediction_year"].isin(split["train_years"])
    valid_mask = df["prediction_year"] == split["test_year"]
    train_idx = np.flatnonzero(train_mask.to_numpy())
    valid_idx = np.flatnonzero(valid_mask.to_numpy())

    feature_frame, feature_columns, metadata = build_temporal_feature_frame(df, train_idx, temporal_config)
    train_scaled, valid_scaled, kept_columns = preprocess_features(
        feature_frame.iloc[train_idx][feature_columns],
        feature_frame.iloc[valid_idx][feature_columns],
        temporal_config,
        scale=True,
    )

    scaled_frame = pd.DataFrame(index=df.index, columns=kept_columns, dtype=float)
    scaled_frame.iloc[train_idx, :] = train_scaled
    scaled_frame.iloc[valid_idx, :] = valid_scaled
    scaled_frame = scaled_frame.fillna(0.0)

    train_sequences, train_mask_tensor, train_y, train_lengths = build_sequence_tensors(df, scaled_frame, train_idx, config)
    valid_sequences, valid_mask_tensor, valid_y, valid_lengths = build_sequence_tensors(df, scaled_frame, valid_idx, config)

    rng = np.random.default_rng(config.random_seed + int(split["test_year"]))
    inner_train, inner_valid = stratified_inner_split(train_y, rng)
    model = train_attention_model(
        train_sequences,
        train_mask_tensor,
        train_y,
        inner_train,
        inner_valid,
        input_dim=len(kept_columns),
        config=config,
        seed=config.random_seed + int(split["test_year"]),
    )

    probability, attention_weights = predict_attention(model, valid_sequences, valid_mask_tensor, config.batch_size)
    y_valid = valid_y.astype(bool)
    valid_df = df.iloc[valid_idx].copy()
    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["method"] = "expanding_company_sequence"
    base["train_start_year"] = split["train_start_year"]
    base["train_end_year"] = split["train_end_year"]
    base["train_year_count"] = split["train_year_count"]
    base["sequence_length"] = valid_lengths
    base["repetition"] = 0
    base["fold"] = int(split["test_year"])

    predictions = prediction_frame(base, "temporal_attention_sequence", y_valid, probability)
    metrics = score_classification(
        y_valid,
        probability,
        probability >= 0.5,
        "temporal_attention_sequence",
        year=int(split["test_year"]),
        repetition=0,
        fold=int(split["test_year"]),
    )
    metrics["method"] = "expanding_company_sequence"
    metrics["test_year"] = int(split["test_year"])
    metrics["train_start_year"] = int(split["train_start_year"])
    metrics["train_end_year"] = int(split["train_end_year"])
    metrics["train_year_count"] = int(split["train_year_count"])
    metrics["train_rows"] = int(len(train_idx))
    metrics["test_rows"] = int(len(valid_idx))
    metrics["mean_sequence_length"] = float(np.mean(valid_lengths))

    attention_summary = summarize_attention_weights(attention_weights, valid_mask_tensor.numpy(), split)
    metadata = {
        "test_year": int(split["test_year"]),
        "train_start_year": int(split["train_start_year"]),
        "train_end_year": int(split["train_end_year"]),
        "input_feature_count": len(kept_columns),
        "kept_feature_columns": kept_columns,
        "max_sequence_length": config.max_sequence_length,
        "mean_train_sequence_length": float(np.mean(train_lengths)),
        "mean_valid_sequence_length": float(np.mean(valid_lengths)),
        **metadata,
    }
    return {
        "predictions": predictions,
        "metrics": metrics,
        "attention_summary": attention_summary,
        "feature_metadata": metadata,
    }


def build_sequence_tensors(
    df: pd.DataFrame,
    scaled_frame: pd.DataFrame,
    row_idx: np.ndarray,
    config: AttentionSequenceConfig,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    years = df["prediction_year"].to_numpy(dtype=int)
    ciks = df["cik"].astype(str).to_numpy()
    values = scaled_frame.to_numpy(dtype=np.float32)
    by_cik: dict[str, list[int]] = {}
    for idx, cik in enumerate(ciks):
        by_cik.setdefault(cik, []).append(idx)
    for cik, indices in by_cik.items():
        indices.sort(key=lambda i: years[i])

    seq = np.zeros((len(row_idx), config.max_sequence_length, values.shape[1]), dtype=np.float32)
    mask = np.zeros((len(row_idx), config.max_sequence_length), dtype=bool)
    labels = df.iloc[row_idx]["actual_outperform"].astype(int).to_numpy(dtype=np.float32)
    lengths = np.zeros(len(row_idx), dtype=int)
    for out_pos, idx in enumerate(row_idx):
        history = [i for i in by_cik[ciks[idx]] if years[i] <= years[idx]]
        history = history[-config.max_sequence_length :]
        start = config.max_sequence_length - len(history)
        seq[out_pos, start:, :] = values[history]
        mask[out_pos, start:] = True
        lengths[out_pos] = len(history)
    return torch.from_numpy(seq), torch.from_numpy(mask), labels, lengths


def stratified_inner_split(y: np.ndarray, rng: np.random.Generator, validation_share: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    train_parts = []
    valid_parts = []
    for label in [0.0, 1.0]:
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        valid_count = max(1, int(round(len(indices) * validation_share)))
        valid_parts.append(indices[:valid_count])
        train_parts.append(indices[valid_count:])
    train_idx = np.concatenate(train_parts)
    valid_idx = np.concatenate(valid_parts)
    rng.shuffle(train_idx)
    rng.shuffle(valid_idx)
    return train_idx, valid_idx


def train_attention_model(
    x: torch.Tensor,
    mask: torch.Tensor,
    y: np.ndarray,
    inner_train: np.ndarray,
    inner_valid: np.ndarray,
    input_dim: int,
    config: AttentionSequenceConfig,
    seed: int,
) -> TemporalAttentionClassifier:
    torch.manual_seed(seed)
    model = TemporalAttentionClassifier(input_dim, config.d_model, config.hidden_dim, config.dropout)
    y_tensor = torch.from_numpy(y.astype(np.float32))
    train_loader = DataLoader(
        TensorDataset(x[inner_train], mask[inner_train], y_tensor[inner_train]),
        batch_size=config.batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    pos = float(y[inner_train].sum())
    neg = float(len(inner_train) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc = -np.inf
    best_state = None
    stale_epochs = 0
    for _ in range(config.epochs):
        model.train()
        for batch_x, batch_mask, batch_y in train_loader:
            optimizer.zero_grad()
            logits, _ = model(batch_x, batch_mask)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        valid_prob, _ = predict_attention(model, x[inner_valid], mask[inner_valid], config.batch_size)
        try:
            valid_auc = roc_auc_score(y[inner_valid].astype(bool), valid_prob)
        except ValueError:
            valid_auc = 0.5
        if valid_auc > best_auc:
            best_auc = valid_auc
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_attention(
    model: TemporalAttentionClassifier,
    x: torch.Tensor,
    mask: torch.Tensor,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities = []
    weights = []
    loader = DataLoader(TensorDataset(x, mask), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for batch_x, batch_mask in loader:
            logits, batch_weights = model(batch_x, batch_mask)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            weights.append(batch_weights.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(weights)


def summarize_attention_weights(attention_weights: np.ndarray, mask: np.ndarray, split: dict) -> list[dict]:
    rows = []
    seq_len = attention_weights.shape[1]
    for position in range(seq_len):
        valid = mask[:, position]
        rows.append(
            {
                "test_year": int(split["test_year"]),
                "method": "expanding_company_sequence",
                "position_from_oldest_padded": int(position),
                "relative_year_from_prediction": int(position - seq_len + 1),
                "valid_observations": int(valid.sum()),
                "mean_attention_weight": float(attention_weights[valid, position].mean()) if valid.any() else 0.0,
            }
        )
    return rows


def build_attention_summary(
    config: AttentionSequenceConfig,
    df: pd.DataFrame,
    splits: list[dict],
    metrics_by_model: pd.DataFrame,
    confidence_slices: pd.DataFrame,
    paths: dict[str, Path],
) -> dict:
    top_confidence = confidence_slices[confidence_slices["slice"] == "top_10pct_predicted_probability"]
    return {
        "experiment": "experiment_8_attention_sequences",
        "dataset_path": config.dataset_path,
        "target_column": config.target_column,
        "output_dir": config.output_dir,
        "rows": int(len(df)),
        "unique_ciks": int(df["cik"].nunique()),
        "prediction_years": [int(year) for year in sorted(df["prediction_year"].unique())],
        "test_years": [int(split["test_year"]) for split in splits],
        "design": {
            "unit": "one company-year prediction row with a padded sequence of prior same-CIK feature rows",
            "history_rule": "sequence includes same-CIK rows with prediction_year <= the row prediction_year, capped at max_sequence_length",
            "validation": "expanding walk-forward; each test year is predicted from earlier prediction years only",
            "model": "single-head learned temporal attention pooling followed by a neural classifier",
            "latest_state_skip": "classifier receives both attention-pooled history and latest available company-year representation",
            "max_sequence_length": config.max_sequence_length,
        },
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "top10_confidence": top_confidence.to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
