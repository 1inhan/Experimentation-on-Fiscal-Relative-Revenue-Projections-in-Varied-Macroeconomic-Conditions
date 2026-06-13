"""Score walk-forward holdout predictions the way the Exp7 report does.

accuracy / auc : pooled over every holdout row in the window
top10_precision: top decile taken WITHIN each holdout year, then pooled
                 (this is how exp1_vs_exp7_full_history_yearly.csv computes it)

When several seed_offsets are present, each seed is scored separately and the
table reports mean +/- sd across seeds, so model gaps can be read against the
run-to-run noise floor.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def top_decile_counts(group: pd.DataFrame, share: float = 0.10) -> tuple[int, int]:
    n = max(1, int(np.ceil(len(group) * share)))
    sel = group.nlargest(n, "predicted_probability_outperform")
    return int(sel["actual_outperform"].sum()), int(len(sel))


def _score_one(g: pd.DataFrame, share: float) -> dict:
    y = g["actual_outperform"].to_numpy(dtype=int)
    p = g["predicted_probability_outperform"].to_numpy(dtype=float)
    correct, n_sel, yearly_auc = 0, 0, []
    for _year, yg in g.groupby("prediction_year"):
        c, n = top_decile_counts(yg, share)
        correct += c
        n_sel += n
        yearly_auc.append(
            roc_auc_score(
                yg["actual_outperform"].to_numpy(dtype=int),
                yg["predicted_probability_outperform"].to_numpy(dtype=float),
            )
        )
    return {
        "rows": len(g),
        "accuracy": float(np.mean((p >= 0.5).astype(int) == y)),
        "auc_pooled": float(roc_auc_score(y, p)),
        "auc_mean_yearly": float(np.mean(yearly_auc)),
        "top10_correct": correct,
        "top10_n": n_sel,
        "top10_precision": correct / n_sel,
    }


def score(preds: pd.DataFrame, share: float = 0.10) -> pd.DataFrame:
    has_seed = "seed_offset" in preds.columns and preds["seed_offset"].nunique() > 1
    per_seed = []
    keys = ["model", "seed_offset"] if has_seed else ["model"]
    for k, g in preds.groupby(keys):
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row.update(_score_one(g, share))
        per_seed.append(row)
    df = pd.DataFrame(per_seed)
    if not has_seed:
        return df.sort_values("auc_pooled", ascending=False).reset_index(drop=True)

    agg = df.groupby("model").agg(
        seeds=("seed_offset", "count"),
        rows=("rows", "first"),
        accuracy=("accuracy", "mean"),
        acc_sd=("accuracy", "std"),
        auc_pooled=("auc_pooled", "mean"),
        auc_sd=("auc_pooled", "std"),
        top10_precision=("top10_precision", "mean"),
        top10_sd=("top10_precision", "std"),
    )
    return agg.sort_values("auc_pooled", ascending=False).reset_index()


def score_by_year(preds: pd.DataFrame, share: float = 0.10) -> pd.DataFrame:
    rows = []
    for (model, year), g in preds.groupby(["model", "prediction_year"]):
        y = g["actual_outperform"].to_numpy(dtype=int)
        p = g["predicted_probability_outperform"].to_numpy(dtype=float)
        c, n = top_decile_counts(g, share)
        rows.append(
            {
                "model": model,
                "year": int(year),
                "rows": len(g),
                "accuracy": float(np.mean((p >= 0.5).astype(int) == y)),
                "auc": float(roc_auc_score(y, p)),
                "top10_precision": c / n,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--start-year", type=int, default=None)
    ap.add_argument("--by-year", action="store_true")
    ap.add_argument("--metric", default="auc")
    a = ap.parse_args()

    preds = pd.concat([pd.read_parquet(p) for p in a.paths], ignore_index=True)
    if a.start_year:
        preds = preds[preds["prediction_year"] >= a.start_year]
    years = sorted(preds["prediction_year"].unique())
    print(f"window {years[0]}-{years[-1]}\n")
    print(score(preds).round(4).to_string(index=False))
    if a.by_year:
        print()
        by = score_by_year(preds)
        print(by.pivot_table(index="year", columns="model", values=a.metric).round(4).to_string())


if __name__ == "__main__":
    main()
