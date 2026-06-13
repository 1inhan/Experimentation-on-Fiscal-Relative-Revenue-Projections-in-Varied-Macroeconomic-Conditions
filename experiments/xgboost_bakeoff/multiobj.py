"""Attack full-universe top-decile precision directly.

Top-10% precision is a property of the HEAD of the ranking, but a logloss
classifier on `target > 0` spends most of its capacity on the boundary, where
half the mass sits. Four alternative training objectives that each put pressure
on the head instead:

  strongN   train on `target > Nth percentile of the year`. A firm confidently
            predicted to be a BIG winner is a safer bet to merely beat the
            median than one predicted to squeak past it.
  qregA     quantile regression at alpha A. Ranks by a pessimistic estimate of
            relative growth, so firms whose downside still clears zero rise --
            which is exactly what precision rewards.
  reg       plain regression on relative growth, ranked by predicted value.
  corrector stage-2 fit on the full feature set PLUS the incumbent HGB's own
            out-of-fold score, so it can learn where HGB is wrong rather than
            rediscovering what it already gets right.

Everything is evaluated on the ORIGINAL binary label over the FULL universe --
no industry gating, no coverage reduction.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from public_mna.model_sequence import preprocess_features
from public_mna.temporal_experiment import build_temporal_feature_frame
from public_mna.walk_forward_pooled_cv import WalkForwardPooledCVConfig

from bench import apply_feature_transform
from histfeat import add_history_features

TARGET = "target_primary_industry_relative_growth"
SEED = 2026

XGB_BASE = dict(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=10,
    subsample=0.8,
    colsample_bytree=0.6,
    reg_lambda=5.0,
)


def _clf(x, y, seed, **over):
    from xgboost import XGBClassifier

    p = {**XGB_BASE, **over}
    m = XGBClassifier(
        n_jobs=-1, random_state=seed, eval_metric="logloss", tree_method="hist", **p
    )
    m.fit(x, y)
    return m


def _reg(x, y, seed, objective="reg:squarederror", **over):
    from xgboost import XGBRegressor

    p = {**XGB_BASE, **over}
    m = XGBRegressor(
        n_jobs=-1, random_state=seed, tree_method="hist", objective=objective, **p
    )
    m.fit(x, y)
    return m


def year_percentile_label(df: pd.DataFrame, idx: np.ndarray, pct: float) -> np.ndarray:
    """target > that year's `pct` percentile -- a within-year threshold so the
    label stays comparable as the growth distribution shifts."""
    sub = df.iloc[idx]
    thr = sub.groupby("prediction_year")[TARGET].transform(lambda s: s.quantile(pct))
    return (sub[TARGET].to_numpy() > thr.to_numpy()).astype(int)


def run(dataset: str, out_dir: Path, start: int, end: int, folds: int) -> None:
    cfg = WalkForwardPooledCVConfig(dataset_path=dataset)
    df = pd.read_csv(
        dataset, dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str}
    )
    df = df[df[TARGET].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[TARGET].to_numpy(float) > 0
    df = add_history_features(df).reset_index(drop=True)
    df = apply_feature_transform(df, "both")

    # winsorized target for the regression objectives; the raw tail is brutal
    ycap = df[TARGET].clip(df[TARGET].quantile(0.01), df[TARGET].quantile(0.99))

    out = []
    for year in range(start, end + 1):
        tr = np.flatnonzero((df["prediction_year"] < year).to_numpy())
        te = np.flatnonzero((df["prediction_year"] == year).to_numpy())
        if not len(tr) or not len(te):
            continue

        frame, cols, _ = build_temporal_feature_frame(df, tr, cfg)
        x_tr, x_te, _ = preprocess_features(
            frame.iloc[tr][cols], frame.iloc[te][cols], cfg, scale=False
        )
        y_tr = df.iloc[tr]["actual_outperform"].to_numpy(int)
        seed = SEED + year

        scores: dict[str, np.ndarray] = {}

        # --- baseline objective for reference ---------------------------
        scores["binary"] = _clf(x_tr, y_tr, seed).predict_proba(x_te)[:, 1]

        # --- head-focused classification labels -------------------------
        for pct, name in ((0.60, "strong60"), (0.70, "strong70"), (0.80, "strong80")):
            ys = year_percentile_label(df, tr, pct)
            scores[name] = _clf(x_tr, ys, seed).predict_proba(x_te)[:, 1]

        # --- regression / quantile objectives ---------------------------
        scores["reg"] = _reg(x_tr, ycap.to_numpy()[tr], seed).predict(x_te)
        for alpha in (0.3, 0.4):
            scores[f"qreg{int(alpha * 100)}"] = _reg(
                x_tr,
                ycap.to_numpy()[tr],
                seed,
                objective="reg:quantileerror",
                quantile_alpha=alpha,
            ).predict(x_te)

        # --- corrector stacked on the incumbent's own score --------------
        hgb_kw = dict(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            early_stopping=True,
        )
        oof = np.zeros(len(y_tr))
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for a, b in skf.split(x_tr, y_tr):
            h = HistGradientBoostingClassifier(random_state=seed, **hgb_kw)
            h.fit(x_tr[a], y_tr[a])
            oof[b] = h.predict_proba(x_tr[b])[:, 1]
        h_full = HistGradientBoostingClassifier(random_state=seed, **hgb_kw)
        h_full.fit(x_tr, y_tr)
        hgb_te = h_full.predict_proba(x_te)[:, 1]
        scores["hgb_stage1"] = hgb_te

        x_tr2 = np.hstack([x_tr, oof.reshape(-1, 1)])
        x_te2 = np.hstack([x_te, hgb_te.reshape(-1, 1)])
        scores["corrector"] = _clf(x_tr2, y_tr, seed).predict_proba(x_te2)[:, 1]
        # corrector trained on the head-focused label as well
        scores["corrector_strong70"] = _clf(
            x_tr2, year_percentile_label(df, tr, 0.70), seed
        ).predict_proba(x_te2)[:, 1]

        base = pd.DataFrame(
            {
                "firm_id": df.iloc[te]["firm_id"].to_numpy(),
                "prediction_year": year,
                "industry_id": df.iloc[te]["industry_id"].to_numpy(),
                "actual_outperform": df.iloc[te]["actual_outperform"].to_numpy(int),
            }
        )
        for k, v in scores.items():
            base[k] = v
        out.append(base)
        print(f"  {year}: train={len(tr):,} test={len(te):,}", flush=True)

    res = pd.concat(out, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out_dir / "multiobj_predictions.parquet", index=False)
    print(f"wrote {out_dir / 'multiobj_predictions.parquet'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="revenue_growth_export_full_20260802_1319/export/data/processed/independent_year_primary_dataset.csv",
    )
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    run(a.dataset, a.out_dir, a.start_year, a.end_year, a.folds)
