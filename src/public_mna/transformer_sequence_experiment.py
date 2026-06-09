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

from .attention_sequence_experiment import build_sequence_tensors, stratified_inner_split
from .model_sequence import preprocess_features, score_classification
from .pooled_macro_experiment import prediction_frame, summarize_confidence_slices, summarize_group_metrics
from .ridge_experiment import TARGET
from .temporal_experiment import TemporalExperimentConfig, build_temporal_feature_frame, build_temporal_splits


@dataclass(frozen=True)
class TransformerSequenceConfig:
    dataset_path: str = "data/processed/independent_year_primary_dataset.csv"
    output_dir: str = "experiments/experiment_11_transformer_sequences"
    target_column: str = TARGET
    start_test_year: int = 2021
    end_test_year: int = 2024
    min_train_years: int = 3
    max_sequence_length: int = 8
    d_model: int = 64
    n_heads: int = 4
    num_layers: int = 2
    ff_dim: int = 128
    dropout: float = 0.15
    fft_bins: int = 3
    run_fft_variant: bool = True
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 256
    epochs: int = 28
    patience: int = 6
    random_seed: int = 2026
    winsorize_lower: float = 0.01
    winsorize_upper: float = 0.99


class CompanyTransformerClassifier(nn.Module):
    def __init__(self, input_dim: int, config: TransformerSequenceConfig, use_fft: bool) -> None:
        super().__init__()
        self.use_fft = use_fft
        self.fft_bins = config.fft_bins
        self.input_projection = nn.Linear(input_dim, config.d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.position_embedding = nn.Parameter(torch.zeros(1, config.max_sequence_length + 1, config.d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.num_layers)
        fft_dim = config.fft_bins * 2 if use_fft else 0
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.d_model + fft_dim),
            nn.Linear(config.d_model + fft_dim, config.ff_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ff_dim, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch = x.size(0)
        projected = self.input_projection(x)
        cls = self.cls_token.expand(batch, -1, -1)
        encoded_input = torch.cat([cls, projected], dim=1) + self.position_embedding[:, : projected.size(1) + 1, :]
        cls_mask = torch.ones((batch, 1), dtype=torch.bool, device=mask.device)
        full_mask = torch.cat([cls_mask, mask], dim=1)
        encoded = self.encoder(encoded_input, src_key_padding_mask=~full_mask)
        pooled = encoded[:, 0, :]
        if self.use_fft:
            pooled = torch.cat([pooled, fft_summary(x, mask, self.fft_bins)], dim=1)
        return self.classifier(pooled).squeeze(-1)


def fft_summary(x: torch.Tensor, mask: torch.Tensor, bins: int) -> torch.Tensor:
    clean = x * mask.unsqueeze(-1).float()
    spectrum = torch.fft.rfft(clean, dim=1)
    magnitude = torch.abs(spectrum[:, 1 : bins + 1, :])
    if magnitude.size(1) < bins:
        pad = torch.zeros((x.size(0), bins - magnitude.size(1), x.size(2)), device=x.device, dtype=x.dtype)
        magnitude = torch.cat([magnitude, pad], dim=1)
    mean_mag = magnitude.mean(dim=2)
    max_mag = magnitude.amax(dim=2)
    return torch.cat([mean_mag, max_mag], dim=1)


def run_transformer_sequence_experiment(config: TransformerSequenceConfig = TransformerSequenceConfig()) -> dict:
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
    splits = [
        split
        for split in build_temporal_splits(df, temporal_config)
        if split["method"] == "expanding_window"
        and config.start_test_year <= int(split["test_year"]) <= config.end_test_year
    ]
    predictions = []
    metrics = []
    metadata = []
    for split in splits:
        result = fit_transformer_split(df, split, config, temporal_config)
        predictions.append(result["predictions"])
        metrics.extend(result["metrics"])
        metadata.append(result["metadata"])

    predictions_df = pd.concat(predictions, ignore_index=True)
    metrics_by_split = pd.DataFrame(metrics)
    metrics_by_model = summarize_group_metrics(predictions_df, ["model", "method"])
    metrics_by_year = summarize_group_metrics(predictions_df, ["model", "method", "prediction_year"])
    confidence = summarize_confidence_slices(predictions_df, by=["model", "method"])
    confidence_by_year = summarize_confidence_slices(predictions_df, by=["model", "method", "prediction_year"])

    paths = {
        "predictions": output_dir / "classification_predictions.csv",
        "metrics_by_split": output_dir / "metrics_by_split.csv",
        "metrics_by_model": output_dir / "metrics_by_model.csv",
        "metrics_by_year": output_dir / "metrics_by_year.csv",
        "confidence_slices": output_dir / "confidence_slices.csv",
        "confidence_slices_by_year": output_dir / "confidence_slices_by_year.csv",
        "feature_metadata": output_dir / "feature_metadata_by_split.json",
        "experiment_config": output_dir / "experiment_config.json",
        "summary": output_dir / "summary.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    metrics_by_split.to_csv(paths["metrics_by_split"], index=False)
    metrics_by_model.to_csv(paths["metrics_by_model"], index=False)
    metrics_by_year.to_csv(paths["metrics_by_year"], index=False)
    confidence.to_csv(paths["confidence_slices"], index=False)
    confidence_by_year.to_csv(paths["confidence_slices_by_year"], index=False)
    paths["feature_metadata"].write_text(json.dumps(metadata, indent=2, sort_keys=True))
    paths["experiment_config"].write_text(json.dumps(asdict(config), indent=2, sort_keys=True))
    summary = {
        "experiment": "experiment_11_transformer_sequences",
        "design": "company-history TransformerEncoder with CLS token; second model adds FFT magnitude summaries",
        "test_years": [int(split["test_year"]) for split in splits],
        "metrics_by_model": metrics_by_model.to_dict(orient="records"),
        "top10_confidence": confidence[confidence["slice"] == "top_10pct_predicted_probability"].to_dict(orient="records"),
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def fit_transformer_split(
    df: pd.DataFrame,
    split: dict,
    config: TransformerSequenceConfig,
    temporal_config: TemporalExperimentConfig,
) -> dict:
    train_idx = np.flatnonzero(df["prediction_year"].isin(split["train_years"]).to_numpy())
    valid_idx = np.flatnonzero((df["prediction_year"] == split["test_year"]).to_numpy())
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

    train_x, train_mask, train_y, train_lengths = build_sequence_tensors(df, scaled_frame, train_idx, config)
    valid_x, valid_mask, valid_y, valid_lengths = build_sequence_tensors(df, scaled_frame, valid_idx, config)
    rng = np.random.default_rng(config.random_seed + int(split["test_year"]))
    inner_train, inner_valid = stratified_inner_split(train_y, rng)

    valid_df = df.iloc[valid_idx].copy()
    base = valid_df[
        ["firm_id", "cik", "company_name", "prediction_year", "feature_year", "industry_id", "sic", "sic_2", "sic_3"]
    ].copy()
    base["target_primary_industry_relative_growth"] = valid_df[config.target_column].to_numpy(dtype=float)
    base["method"] = "expanding_company_transformer"
    base["train_start_year"] = split["train_start_year"]
    base["train_end_year"] = split["train_end_year"]
    base["train_year_count"] = split["train_year_count"]
    base["sequence_length"] = valid_lengths
    base["repetition"] = 0
    base["fold"] = int(split["test_year"])

    frames = []
    metrics = []
    model_specs = [("transformer_encoder_sequence", False)]
    if config.run_fft_variant:
        model_specs.append(("transformer_encoder_fft_sequence", True))
    for model_name, use_fft in model_specs:
        model = train_transformer_model(
            train_x,
            train_mask,
            train_y,
            inner_train,
            inner_valid,
            input_dim=len(kept_columns),
            config=config,
            use_fft=use_fft,
            seed=config.random_seed + int(split["test_year"]) + (1000 if use_fft else 0),
        )
        prob = predict_transformer(model, valid_x, valid_mask, config.batch_size)
        y_valid = valid_y.astype(bool)
        frames.append(prediction_frame(base, model_name, y_valid, prob))
        row = score_classification(y_valid, prob, prob >= 0.5, model_name, int(split["test_year"]), 0, int(split["test_year"]))
        row["method"] = "expanding_company_transformer"
        row["train_start_year"] = int(split["train_start_year"])
        row["train_end_year"] = int(split["train_end_year"])
        row["train_year_count"] = int(split["train_year_count"])
        metrics.append(row)

    metadata.update(
        {
            "test_year": int(split["test_year"]),
            "input_feature_count": len(kept_columns),
            "max_sequence_length": config.max_sequence_length,
            "mean_train_sequence_length": float(np.mean(train_lengths)),
            "mean_valid_sequence_length": float(np.mean(valid_lengths)),
        }
    )
    return {"predictions": pd.concat(frames, ignore_index=True), "metrics": metrics, "metadata": metadata}


def train_transformer_model(
    x: torch.Tensor,
    mask: torch.Tensor,
    y: np.ndarray,
    inner_train: np.ndarray,
    inner_valid: np.ndarray,
    input_dim: int,
    config: TransformerSequenceConfig,
    use_fft: bool,
    seed: int,
) -> CompanyTransformerClassifier:
    torch.manual_seed(seed)
    model = CompanyTransformerClassifier(input_dim, config, use_fft)
    y_tensor = torch.from_numpy(y.astype(np.float32))
    loader = DataLoader(TensorDataset(x[inner_train], mask[inner_train], y_tensor[inner_train]), batch_size=config.batch_size, shuffle=True)
    pos = float(y[inner_train].sum())
    neg = float(len(inner_train) - pos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_auc = -np.inf
    best_state = None
    stale = 0
    for _ in range(config.epochs):
        model.train()
        for bx, bm, by in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(bx, bm), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
        prob = predict_transformer(model, x[inner_valid], mask[inner_valid], config.batch_size)
        try:
            score = roc_auc_score(y[inner_valid].astype(bool), prob)
        except ValueError:
            score = 0.5
        if score > best_auc:
            best_auc = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_transformer(model: CompanyTransformerClassifier, x: torch.Tensor, mask: torch.Tensor, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for bx, bm in DataLoader(TensorDataset(x, mask), batch_size=batch_size):
            out.append(torch.sigmoid(model(bx, bm)).numpy())
    return np.concatenate(out)
