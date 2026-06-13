"""Is |relative growth| predictable where the *direction* is not?

For firms the classifier parks in the ambiguous middle, direction is close to a
coin flip. Magnitude is a different question: some of those firms sit on a knife
edge and will land within a point of the industry median, others will swing
wide in one direction or the other. If that is predictable it is a usable
signal for the same rows -- a volatility/conviction score rather than a
direction call.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from public_mna.model_sequence import preprocess_features
from public_mna.temporal_experiment import build_temporal_feature_frame
from public_mna.walk_forward_pooled_cv import WalkForwardPooledCVConfig

from bench import apply_feature_transform
from histfeat import add_history_features
from indfeat import add_industry_features

TARGET = "target_primary_industry_relative_growth"
SEED = 2026


def run(dataset: str, out_dir: Path, start: int, end: int) -> None:
    from xgboost import XGBRegressor

    cfg = WalkForwardPooledCVConfig(dataset_path=dataset)
    df = pd.read_csv(
        dataset, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str}
    )
    df = df[df[TARGET].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[TARGET].to_numpy(float) > 0
    # winsorized magnitude: raw |relative growth| has a brutal right tail
    mag = df[TARGET].abs()
    df["abs_dev"] = np.log1p(mag.clip(upper=mag.quantile(0.99)))
    df = add_history_features(df).reset_index(drop=True)
    df = add_industry_features(df).reset_index(drop=True)
    df = apply_feature_transform(df, "both")

    preds = []
    for year in range(start, end + 1):
        tr = np.flatnonzero((df["prediction_year"] < year).to_numpy())
        te = np.flatnonzero((df["prediction_year"] == year).to_numpy())
        if not len(tr) or not len(te):
            continue
        frame, cols, _ = build_temporal_feature_frame(df, tr, cfg)
        x_tr, x_te, _ = preprocess_features(
            frame.iloc[tr][cols], frame.iloc[te][cols], cfg, scale=False
        )
        m = XGBRegressor(
            n_jobs=-1,
            random_state=SEED + year,
            tree_method="hist",
            n_estimators=600,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_lambda=5.0,
        )
        m.fit(x_tr, df.iloc[tr]["abs_dev"].to_numpy())
        preds.append(
            pd.DataFrame(
                {
                    "firm_id": df.iloc[te]["firm_id"].to_numpy(),
                    "prediction_year": year,
                    "industry_id": df.iloc[te]["industry_id"].to_numpy(),
                    "actual_outperform": df.iloc[te]["actual_outperform"].to_numpy(int),
                    "abs_dev_true": df.iloc[te]["abs_dev"].to_numpy(),
                    "rel_growth": df.iloc[te][TARGET].to_numpy(),
                    "abs_dev_pred": m.predict(x_te),
                }
            )
        )
        print(f"  {year}: train={len(tr):,} test={len(te):,}", flush=True)

    out = pd.concat(preds, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "magnitude_predictions.parquet", index=False)
    rho = spearmanr(out["abs_dev_pred"], out["abs_dev_true"]).statistic
    print(f"overall spearman(pred, true |dev|) = {rho:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="revenue_growth_export_full_20260802_1319/export/data/processed/independent_year_primary_dataset.csv",
    )
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    run(a.dataset, a.out_dir, a.start_year, a.end_year)
