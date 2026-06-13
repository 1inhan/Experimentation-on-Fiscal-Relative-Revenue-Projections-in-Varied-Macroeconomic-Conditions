"""Full head-to-head: incumbent Exp7 HGB vs the rank-feature ensemble."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, "/private/tmp/claude-501/-Users-alin08-Downloads-revenue-data-calculations/385106f4-86eb-4e05-b5a0-fe0a2f4147da/scratchpad")
from ensemble import rank_average, seed_bag  # noqa: E402

SP = "/private/tmp/claude-501/-Users-alin08-Downloads-revenue-data-calculations/385106f4-86eb-4e05-b5a0-fe0a2f4147da/scratchpad"
P = "predicted_probability_outperform"


def load() -> pd.DataFrame:
    raw = pd.concat(
        [
            pd.read_parquet(f"{SP}/final_both/holdout_predictions.parquet"),
            pd.read_parquet(f"{SP}/run_seeds/holdout_predictions.parquet"),
        ],
        ignore_index=True,
    )
    bag = seed_bag(raw)
    pool = pd.concat([raw, bag], ignore_index=True)
    members = ["xgb_reg__both_bag", "lgbm_reg__both_bag", "hgb_exp7__both_bag"]
    ens = rank_average(pool, members, "ENS_rank")

    # probability-averaged twin, so calibration can be judged on a like scale
    prob = (
        pool[pool["model"].isin(members)]
        .groupby(["firm_id", "prediction_year"], as_index=False)
        .agg(
            **{P: (P, "mean")},
            actual_outperform=("actual_outperform", "first"),
            industry_id=("industry_id", "first"),
        )
    )
    prob["model"] = "ENS_prob"
    prob["seed_offset"] = -1
    return pd.concat([pool, ens, prob], ignore_index=True)


def topk(g: pd.DataFrame, share: float) -> tuple[int, int]:
    n = max(1, int(np.ceil(len(g) * share)))
    sel = g.nlargest(n, P)
    return int(sel["actual_outperform"].sum()), n


def headline(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        g = df[df["model"] == m]
        y = g["actual_outperform"].to_numpy(int)
        p = g[P].to_numpy(float)
        pred = (p >= 0.5).astype(int)
        tp = int(((y == 1) & (pred == 1)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        rows.append(
            {
                "model": m,
                "accuracy": (tp + tn) / len(y),
                "bal_acc": 0.5 * (rec + tn / (tn + fp)),
                "precision": prec,
                "recall": rec,
                "f1": 2 * prec * rec / (prec + rec),
                "auc": roc_auc_score(y, p),
                "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
                "brier": brier_score_loss(y, np.clip(p, 0, 1)),
            }
        )
    return pd.DataFrame(rows)


def depth_curve(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        g = df[df["model"] == m]
        row = {"model": m}
        for share in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
            c = n = 0
            for _y, yg in g.groupby("prediction_year"):
                a, b = topk(yg, share)
                c += a
                n += b
            row[f"top{int(share * 100)}%"] = c / n
        rows.append(row)
    return pd.DataFrame(rows)


def calibration(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        g = df[df["model"] == m].copy()
        g["bin"] = pd.cut(g[P], [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for b, bg in g.groupby("bin", observed=True):
            rows.append(
                {
                    "model": m,
                    "bin": str(b),
                    "n": len(bg),
                    "mean_pred": bg[P].mean(),
                    "actual": bg["actual_outperform"].mean(),
                }
            )
    return pd.DataFrame(rows)


def by_industry(df: pd.DataFrame, a: str, b: str, min_rows: int = 300) -> pd.DataFrame:
    rows = []
    ga, gb = _single(df, a), _single(df, b)
    for ind, sub in ga.groupby("industry_id"):
        if len(sub) < min_rows or sub["actual_outperform"].nunique() < 2:
            continue
        other = gb[gb["industry_id"] == ind]
        rows.append(
            {
                "industry": ind,
                "rows": len(sub),
                f"auc_{a}": roc_auc_score(sub["actual_outperform"], sub[P]),
                f"auc_{b}": roc_auc_score(other["actual_outperform"], other[P]),
            }
        )
    out = pd.DataFrame(rows)
    out["delta"] = out[f"auc_{b}"] - out[f"auc_{a}"]
    return out.sort_values("delta")


def _single(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """One row per firm-year: multi-seed models collapse to their first seed."""
    g = df[df["model"] == model]
    if g["seed_offset"].nunique() > 1:
        g = g[g["seed_offset"] == g["seed_offset"].min()]
    return g


def head_to_head(df: pd.DataFrame, a: str, b: str) -> None:
    ga = _single(df, a).set_index(["firm_id", "prediction_year"]).sort_index()
    gb = _single(df, b).set_index(["firm_id", "prediction_year"]).sort_index()
    common = ga.index.intersection(gb.index)
    ga, gb = ga.loc[common], gb.loc[common]
    y = ga["actual_outperform"].to_numpy(int)
    pa = (ga[P].to_numpy() >= 0.5).astype(int)
    pb = (gb[P].to_numpy() >= 0.5).astype(int)
    dis = pa != pb
    print(f"rows compared            : {len(y):,}")
    print(f"classifications disagree : {dis.sum():,} ({dis.mean():.1%})")
    print(f"  on those, {b} right    : {(pb[dis] == y[dis]).mean():.1%}")
    print(f"  on those, {a} right    : {(pa[dis] == y[dis]).mean():.1%}")

    # overlap of the actual screening output
    ov, na, nb = [], 0, 0
    for year in sorted(ga.index.get_level_values(1).unique()):
        ya = ga[ga.index.get_level_values(1) == year]
        yb = gb[gb.index.get_level_values(1) == year]
        n = max(1, int(np.ceil(len(ya) * 0.10)))
        sa = set(ya.nlargest(n, P).index)
        sb = set(yb.nlargest(n, P).index)
        ov.append(len(sa & sb) / n)
        na += n
        nb += n
    print(f"top-10% pick overlap     : {np.mean(ov):.1%} (mean across years)")


if __name__ == "__main__":
    df = load()
    A, B = "hgb_exp7", "ENS_rank"
    models = [A, "xgb_reg", "hgb_exp7__both_bag", "ENS_prob", B]

    print("=" * 78, "\nHEADLINE (2016-2024, 25,249 holdout rows)\n")
    print(headline(df, models).round(4).to_string(index=False))
    print("\n" + "=" * 78, "\nSCREENING DEPTH CURVE (precision at top-k%, pooled within year)\n")
    print(depth_curve(df, models).round(4).to_string(index=False))
    print("\n" + "=" * 78, "\n2021-2024 ONLY (11,862 rows)\n")
    print(headline(df[df.prediction_year >= 2021], models).round(4).to_string(index=False))
    print(depth_curve(df[df.prediction_year >= 2021], models).round(4).to_string(index=False))
    print("\n" + "=" * 78, "\nCALIBRATION\n")
    print(calibration(df, [A, "hgb_exp7__both_bag", "ENS_prob", B]).round(4).to_string(index=False))
    print("\n" + "=" * 78, f"\nHEAD TO HEAD: {A} vs {B}\n")
    head_to_head(df, A, B)
    print("\n" + "=" * 78, "\nBY INDUSTRY (>=300 holdout rows)\n")
    ind = by_industry(df, A, B)
    print(f"industries where {B} wins: {(ind['delta'] > 0).sum()} / {len(ind)}")
    print("\nworst 5 for the new model:")
    print(ind.head(5).round(4).to_string(index=False))
    print("\nbest 5 for the new model:")
    print(ind.tail(5).round(4).to_string(index=False))
