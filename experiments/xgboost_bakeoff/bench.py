"""Walk-forward model bake-off under the exact Exp7 protocol.

Protocol (identical to experiment_7_walk_forward_pooled_cv holdout arm):
  for each test year t: train on every row with prediction_year < t, test on t.
Features and preprocessing are the repo's own build_temporal_feature_frame +
preprocess_features, so every model sees a byte-identical design matrix.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from public_mna.model_sequence import preprocess_features
from public_mna.temporal_experiment import build_temporal_feature_frame
from public_mna.walk_forward_pooled_cv import WalkForwardPooledCVConfig

TARGET = "target_primary_industry_relative_growth"
SEED = 2026


# --------------------------------------------------------------------------
# model registry: name -> callable(x_train, y_train, x_valid, test_year) -> proba
# --------------------------------------------------------------------------

def _hgb_exp7(x_tr, y_tr, x_va, year, seed_offset=0, sample_weight=None, **kw):
    from sklearn.ensemble import HistGradientBoostingClassifier

    m = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=True,
        # exp7 holdout arm: seed + test_year*1000 + repetition*10 + fold, with
        # repetition=0 and fold=test_year
        random_state=SEED + year * 1000 + year + seed_offset,
    )
    m.fit(x_tr, y_tr, sample_weight=sample_weight)
    return m.predict_proba(x_va)[:, 1]


def _xgb(params):
    def fit(x_tr, y_tr, x_va, year, seed_offset=0, sample_weight=None, **kw):
        from xgboost import XGBClassifier

        m = XGBClassifier(
            n_jobs=-1,
            random_state=SEED + year * 1000 + year + seed_offset,
            eval_metric="logloss",
            tree_method="hist",
            **params,
        )
        m.fit(x_tr, y_tr, sample_weight=sample_weight)
        return m.predict_proba(x_va)[:, 1]

    return fit


def _lgbm(params):
    def fit(x_tr, y_tr, x_va, year, seed_offset=0, sample_weight=None, **kw):
        from lightgbm import LGBMClassifier

        m = LGBMClassifier(
            n_jobs=-1,
            random_state=SEED + year * 1000 + year + seed_offset,
            verbose=-1,
            **params,
        )
        m.fit(x_tr, y_tr, sample_weight=sample_weight)
        return m.predict_proba(x_va)[:, 1]

    return fit


def _xgb_ranker(params):
    """Pairwise learning-to-rank. top-10% precision is a ranking metric, so
    optimizing a ranking loss instead of logloss is the natural match. Groups
    are industry-year peer sets, which is exactly how the target is defined."""

    def fit(x_tr, y_tr, x_va, year, seed_offset=0, groups_tr=None, **kw):
        from xgboost import XGBRanker

        order = np.argsort(groups_tr, kind="stable")
        _, sizes = np.unique(groups_tr[order], return_counts=True)
        m = XGBRanker(
            n_jobs=-1,
            random_state=SEED + year * 1000 + year + seed_offset,
            objective="rank:pairwise",
            tree_method="hist",
            **params,
        )
        m.fit(x_tr[order], y_tr[order], group=sizes)
        return m.predict(x_va)

    return fit


def _xgb_industry_weighted(params, weight: float = 4.0):
    """Pooled fit, but rows from the target industry count `weight` times more.

    For industries the pooled model handles badly (SIC 62/35/13) the usual
    options are a thin industry-only model or nothing; upweighting keeps the
    full sample while letting the fit bend toward the industry in question.
    Applied per-industry at scoring time by the caller."""

    def fit(x_tr, y_tr, x_va, year, seed_offset=0, sample_weight=None, **kw):
        from xgboost import XGBClassifier

        m = XGBClassifier(
            n_jobs=-1,
            random_state=SEED + year * 1000 + year + seed_offset,
            eval_metric="logloss",
            tree_method="hist",
            **params,
        )
        m.fit(x_tr, y_tr, sample_weight=sample_weight)
        return m.predict_proba(x_va)[:, 1]

    return fit


def _catboost(params):
    def fit(x_tr, y_tr, x_va, year, seed_offset=0, sample_weight=None, **kw):
        from catboost import CatBoostClassifier

        m = CatBoostClassifier(
            random_seed=SEED + year * 1000 + year + seed_offset,
            verbose=0,
            allow_writing_files=False,
            **params,
        )
        m.fit(x_tr, y_tr, sample_weight=sample_weight)
        return m.predict_proba(x_va)[:, 1]

    return fit


def _forest(cls, params):
    def fit(x_tr, y_tr, x_va, year, seed_offset=0, sample_weight=None, **kw):
        m = cls(n_jobs=-1, random_state=SEED + year * 1000 + year + seed_offset, **params)
        m.fit(x_tr, y_tr, sample_weight=sample_weight)
        return m.predict_proba(x_va)[:, 1]

    return fit


MODELS = {
    # the incumbent
    "hgb_exp7": _hgb_exp7,
    # xgboost: library default-ish, then a lightly regularized variant
    "xgb_default": _xgb(dict(n_estimators=300, learning_rate=0.05, max_depth=6)),
    "xgb_reg": _xgb(
        dict(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_lambda=5.0,
            reg_alpha=0.5,
        )
    ),
    "lgbm_default": _lgbm(dict(n_estimators=300, learning_rate=0.05, num_leaves=31)),
    "lgbm_reg": _lgbm(
        dict(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_lambda=5.0,
        )
    ),
    "cat_reg": _catboost(
        dict(iterations=800, learning_rate=0.03, depth=6, l2_leaf_reg=6.0, subsample=0.8)
    ),
    "et": _forest(
        __import__("sklearn.ensemble", fromlist=["ExtraTreesClassifier"]).ExtraTreesClassifier,
        dict(n_estimators=600, min_samples_leaf=8, max_features="sqrt"),
    ),
    "rf": _forest(
        __import__("sklearn.ensemble", fromlist=["RandomForestClassifier"]).RandomForestClassifier,
        dict(n_estimators=600, min_samples_leaf=8, max_features="sqrt"),
    ),
    "xgb_ranker": _xgb_ranker(
        dict(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_lambda=5.0,
        )
    ),
}


# --------------------------------------------------------------------------
# feature transforms
#
# The target is defined RELATIVE to industry peers within a year, but the raw
# features are absolute levels whose distributions drift with the macro cycle.
# Replacing each firm feature with its cross-sectional percentile rank makes the
# design matrix stationary across years, which is what the walk-forward transfer
# gap is really about. No leakage: every firm_* column is already lag1, so the
# whole cross-section is known before the prediction year starts.
# --------------------------------------------------------------------------


def apply_feature_transform(df: pd.DataFrame, transform: str) -> pd.DataFrame:
    if transform == "none":
        return df

    firm_cols = [
        c
        for c in df.columns
        if c.startswith("firm_") and c != "firm_id" and pd.api.types.is_numeric_dtype(df[c])
    ]
    out = df.copy()

    if transform in {"year_rank", "both"}:
        ranked = out.groupby("prediction_year")[firm_cols].rank(pct=True)
        if transform == "year_rank":
            out[firm_cols] = ranked
        else:
            out[[f"{c}__yrank" for c in firm_cols]] = ranked

    if transform in {"ind_rank", "both"}:
        grp = out.groupby(["prediction_year", "industry_id"], dropna=False)
        ranked = grp[firm_cols].rank(pct=True)
        # tiny peer groups produce degenerate ranks; blank them out
        big_enough = grp["prediction_year"].transform("size").to_numpy() >= 5
        ranked = ranked.mask(~pd.Series(big_enough, index=ranked.index), np.nan)
        if transform == "ind_rank":
            out[firm_cols] = ranked
        else:
            out[[f"{c}__irank" for c in firm_cols]] = ranked

    return out


def boundary_weights(df: pd.DataFrame, idx: np.ndarray, scheme: str) -> np.ndarray | None:
    """Rows whose relative growth lands right at the industry median are close to
    label noise -- their sign is decided by rounding. Downweighting them lets the
    fit spend capacity on separations that are actually real, which is what the
    head of the ranking depends on."""
    if scheme == "none":
        return None
    sub = df.iloc[idx]
    pct = sub.groupby("prediction_year")[TARGET].rank(pct=True).to_numpy()
    dist = np.abs(2 * pct - 1)  # 0 at the median, 1 at either extreme
    if scheme == "mild":
        return 0.4 + 0.6 * dist
    if scheme == "strong":
        return 0.15 + 0.85 * dist
    raise ValueError(scheme)


def run(
    dataset_path: str,
    start_year: int,
    end_year: int,
    models: list[str],
    out_dir: Path,
    seed_offsets: list[int],
    transform: str = "none",
    tag: str = "",
    history: bool = False,
    industry: bool = False,
    weight_scheme: str = "none",
    quality: bool = False,
) -> None:
    cfg = WalkForwardPooledCVConfig(dataset_path=dataset_path)
    df = pd.read_csv(
        dataset_path,
        dtype={"firm_id": str, "cik": str, "industry_id": str, "sic_2": str},
    )
    df = df[df[TARGET].notna()].copy().reset_index(drop=True)
    df["actual_outperform"] = df[TARGET].to_numpy(dtype=float) > 0
    if history:
        from histfeat import add_history_features

        df = add_history_features(df).reset_index(drop=True)
    if industry:
        from indfeat import add_industry_features

        df = add_industry_features(df).reset_index(drop=True)
    if quality:
        from qualfeat import add_quality_features

        df = add_quality_features(df).reset_index(drop=True)
    df = apply_feature_transform(df, transform)
    print(
        f"rows={len(df):,}  ciks={df['cik'].nunique():,}  "
        f"transform={transform}  history={history}  industry={industry}",
        flush=True,
    )

    all_preds = []
    for test_year in range(start_year, end_year + 1):
        t0 = time.time()
        train_idx = np.flatnonzero((df["prediction_year"] < test_year).to_numpy())
        test_idx = np.flatnonzero((df["prediction_year"] == test_year).to_numpy())
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        feature_frame, feature_columns, _meta = build_temporal_feature_frame(df, train_idx, cfg)
        x_tr, x_va, kept = preprocess_features(
            feature_frame.iloc[train_idx][feature_columns],
            feature_frame.iloc[test_idx][feature_columns],
            cfg,
            scale=False,
        )
        y_tr = df.iloc[train_idx]["actual_outperform"].to_numpy(dtype=int)
        y_va = df.iloc[test_idx]["actual_outperform"].to_numpy(dtype=int)
        w_tr = boundary_weights(df, train_idx, weight_scheme)
        groups_tr = (
            df.iloc[train_idx]["prediction_year"].astype(str)
            + "_"
            + df.iloc[train_idx]["industry_id"].astype(str)
        ).to_numpy()

        base = pd.DataFrame(
            {
                "firm_id": df.iloc[test_idx]["firm_id"].to_numpy(),
                "cik": df.iloc[test_idx]["cik"].to_numpy(),
                "prediction_year": test_year,
                "industry_id": df.iloc[test_idx]["industry_id"].to_numpy(),
                "actual_outperform": y_va,
                "target": df.iloc[test_idx][TARGET].to_numpy(dtype=float),
            }
        )

        for name in models:
            for offset in seed_offsets:
                p = MODELS[name](
                    x_tr,
                    y_tr,
                    x_va,
                    test_year,
                    seed_offset=offset,
                    groups_tr=groups_tr,
                    sample_weight=w_tr,
                )
                frame = base.copy()
                frame["model"] = f"{name}{tag}"
                frame["seed_offset"] = offset
                frame["predicted_probability_outperform"] = p
                all_preds.append(frame)

        print(
            f"  {test_year}: train={len(train_idx):,} test={len(test_idx):,} "
            f"feats={len(kept):,}  {time.time() - t0:.1f}s",
            flush=True,
        )

    preds = pd.concat(all_preds, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out_dir / "holdout_predictions.parquet", index=False)
    print(f"wrote {out_dir / 'holdout_predictions.parquet'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="revenue_growth_export_full_20260802_1319/export/data/processed/independent_year_primary_dataset.csv",
    )
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--seed-offsets", nargs="+", type=int, default=[0])
    ap.add_argument("--transform", default="none", choices=["none", "year_rank", "ind_rank", "both"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--industry", action="store_true")
    ap.add_argument("--weight-scheme", default="none", choices=["none", "mild", "strong"])
    ap.add_argument("--quality", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    run(
        a.dataset,
        a.start_year,
        a.end_year,
        a.models,
        a.out_dir,
        a.seed_offsets,
        transform=a.transform,
        tag=a.tag,
        history=a.history,
        industry=a.industry,
        weight_scheme=a.weight_scheme,
        quality=a.quality,
    )
