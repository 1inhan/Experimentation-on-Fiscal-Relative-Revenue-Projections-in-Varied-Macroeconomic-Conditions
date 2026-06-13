"""Two-stage banded reranking.

Stage 1 ranks the whole cross-section. Stage 2 is trained only on rows that
stage 1 placed in a given percentile band, so it never spends capacity on the
easy extremes and sees a much more homogeneous problem.

The band on the training pool is defined from OUT-OF-FOLD stage-1 scores. Using
in-sample stage-1 scores would pick a band that reflects what stage 1 memorized
rather than what it actually finds ambiguous, and stage 2 would inherit that.

Two uses:
  --band 0.0 0.3   rerank the top 30% to sharpen the top decile
  --band 0.4 0.6   try to separate the ambiguous middle
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from public_mna.model_sequence import preprocess_features
from public_mna.temporal_experiment import build_temporal_feature_frame
from public_mna.walk_forward_pooled_cv import WalkForwardPooledCVConfig

from bench import apply_feature_transform
from histfeat import add_history_features
from indfeat import add_industry_features

TARGET = "target_primary_industry_relative_growth"
SEED = 2026
STAGE_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=10,
    subsample=0.8,
    colsample_bytree=0.6,
    reg_lambda=5.0,
    reg_alpha=0.5,
)
STAGE2_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.5,
    reg_lambda=10.0,
)


def _fit(x, y, params, seed):
    from xgboost import XGBClassifier

    m = XGBClassifier(
        n_jobs=-1, random_state=seed, eval_metric="logloss", tree_method="hist", **params
    )
    m.fit(x, y)
    return m


def _band_mask(scores: np.ndarray, years: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Percentile band computed within each year (0.0 = highest score)."""
    mask = np.zeros(len(scores), dtype=bool)
    for year in np.unique(years):
        sel = years == year
        s = pd.Series(scores[sel])
        pct = 1.0 - s.rank(pct=True).to_numpy()
        mask[np.flatnonzero(sel)] = (pct >= lo) & (pct < hi)
    return mask


def run(dataset: str, out_dir: Path, lo: float, hi: float, start: int, end: int, folds: int) -> None:
    cfg = WalkForwardPooledCVConfig(dataset_path=dataset)
    df = pd.read_csv(
        dataset, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str}
    )
    df = df[df[TARGET].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[TARGET].to_numpy(dtype=float) > 0
    df = add_history_features(df).reset_index(drop=True)
    df = add_industry_features(df).reset_index(drop=True)
    df = apply_feature_transform(df, "both")

    preds = []
    for test_year in range(start, end + 1):
        tr = np.flatnonzero((df["prediction_year"] < test_year).to_numpy())
        te = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
        if not len(tr) or not len(te):
            continue

        frame, cols, _ = build_temporal_feature_frame(df, tr, cfg)
        x_tr, x_te, _ = preprocess_features(
            frame.iloc[tr][cols], frame.iloc[te][cols], cfg, scale=False
        )
        y_tr = df.iloc[tr]["actual_outperform"].to_numpy(int)
        y_te = df.iloc[te]["actual_outperform"].to_numpy(int)
        yr_tr = df.iloc[tr]["prediction_year"].to_numpy()

        # ---- stage 1, plus out-of-fold scores over the pool ---------------
        s1 = _fit(x_tr, y_tr, STAGE_PARAMS, SEED + test_year)
        p_te_s1 = s1.predict_proba(x_te)[:, 1]

        oof = np.zeros(len(y_tr))
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED + test_year)
        for a, b in skf.split(x_tr, y_tr):
            f = _fit(x_tr[a], y_tr[a], STAGE_PARAMS, SEED + test_year)
            oof[b] = f.predict_proba(x_tr[b])[:, 1]

        # ---- stage 2, trained only inside the band ------------------------
        in_band_tr = _band_mask(oof, yr_tr, lo, hi)
        in_band_te = _band_mask(p_te_s1, df.iloc[te]["prediction_year"].to_numpy(), lo, hi)
        s2 = _fit(x_tr[in_band_tr], y_tr[in_band_tr], STAGE2_PARAMS, SEED + test_year)
        p_te_s2 = s2.predict_proba(x_te)[:, 1]

        base = pd.DataFrame(
            {
                "firm_id": df.iloc[te]["firm_id"].to_numpy(),
                "prediction_year": test_year,
                "industry_id": df.iloc[te]["industry_id"].to_numpy(),
                "actual_outperform": y_te,
                "stage1": p_te_s1,
                "stage2": p_te_s2,
                "in_band": in_band_te,
            }
        )
        preds.append(base)
        print(
            f"  {test_year}: pool={len(tr):,} band_train={in_band_tr.sum():,} "
            f"test_band={in_band_te.sum():,}",
            flush=True,
        )

    out = pd.concat(preds, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "stage2_predictions.parquet", index=False)
    print(f"wrote {out_dir / 'stage2_predictions.parquet'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="revenue_growth_export_full_20260802_1319/export/data/processed/independent_year_primary_dataset.csv",
    )
    ap.add_argument("--band", nargs=2, type=float, required=True)
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    run(a.dataset, a.out_dir, a.band[0], a.band[1], a.start_year, a.end_year, a.folds)
