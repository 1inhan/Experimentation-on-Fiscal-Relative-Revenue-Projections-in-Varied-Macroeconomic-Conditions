"""Evaluate the three targets: top-decile precision, middle-band separation,
and the industries the incumbent handles worst."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

P = "predicted_probability_outperform"


def with_bands(g: pd.DataFrame) -> pd.DataFrame:
    """Percentile band of the predicted score, computed within each year.
    band 0 = top 10% of scores, band 4 = 40-50th percentile from the top, etc."""
    out = []
    for _y, yg in g.groupby("prediction_year"):
        yg = yg.copy()
        # 0.0 = highest score
        yg["pctile"] = 1.0 - yg[P].rank(pct=True)
        yg["band"] = np.clip((yg["pctile"] * 10).astype(int), 0, 9)
        out.append(yg)
    return pd.concat(out, ignore_index=True)


def band_table(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        g = with_bands(df[df["model"] == m])
        for band, bg in g.groupby("band"):
            y = bg["actual_outperform"].to_numpy(int)
            rows.append(
                {
                    "model": m,
                    "band": f"{band * 10}-{band * 10 + 10}%",
                    "n": len(bg),
                    "outperform_rate": y.mean(),
                    "within_band_auc": (
                        roc_auc_score(y, bg[P]) if len(np.unique(y)) == 2 else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def middle_band(df: pd.DataFrame, model: str, lo: float = 0.4, hi: float = 0.6) -> pd.DataFrame:
    """Rows whose score sits in the ambiguous middle of each year's ranking."""
    g = with_bands(df[df["model"] == model])
    return g[(g["pctile"] >= lo) & (g["pctile"] < hi)].copy()


def selective_curve(sub: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """If you rank the middle band by `score_col` and act on the extremes,
    what precision do you get at each coverage level?"""
    rows = []
    for share in (0.05, 0.10, 0.20, 0.30, 0.50):
        top_c = top_n = bot_c = bot_n = 0
        for _y, yg in sub.groupby("prediction_year"):
            k = max(1, int(np.ceil(len(yg) * share)))
            top = yg.nlargest(k, score_col)
            bot = yg.nsmallest(k, score_col)
            top_c += int(top["actual_outperform"].sum())
            top_n += k
            bot_c += int((bot["actual_outperform"] == 0).sum())
            bot_n += k
        rows.append(
            {
                "coverage": f"top/bottom {int(share * 100)}%",
                "n_each_side": top_n,
                "precision_outperform_top": top_c / top_n,
                "precision_underperform_bottom": bot_c / bot_n,
                "two_sided_accuracy": (top_c + bot_c) / (top_n + bot_n),
            }
        )
    return pd.DataFrame(rows)


def industry_table(df: pd.DataFrame, base: str, new: str, min_rows: int = 300) -> pd.DataFrame:
    rows = []
    gb = df[df["model"] == base]
    gn = df[df["model"] == new]
    for ind, sub in gb.groupby("industry_id"):
        if len(sub) < min_rows or sub["actual_outperform"].nunique() < 2:
            continue
        other = gn[gn["industry_id"] == ind]
        rows.append(
            {
                "sic2": ind,
                "rows": len(sub),
                "auc_base": roc_auc_score(sub["actual_outperform"], sub[P]),
                "auc_new": roc_auc_score(other["actual_outperform"], other[P]),
            }
        )
    out = pd.DataFrame(rows)
    out["delta"] = out["auc_new"] - out["auc_base"]
    return out.sort_values("auc_base")
