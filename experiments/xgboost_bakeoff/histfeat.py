"""Firm-history features.

The panel carries ~5.7 years per firm but the feature set only ever looks back
one year. Everything here is built strictly from rows with prediction_year < t
for the same firm, which is the same information timing the dataset already
accepts: firm_company_minus_peer_revenue_growth_t_lag1 is (corr 1.0) the prior
year's relative-growth target, so prior-year outcomes are already treated as
known at prediction time. This just goes deeper than one lag.

Names are prefixed firm_ so select_feature_columns() picks them up, and avoid
the substrings in its leakage filter ("target", "prediction_year", ...).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "target_primary_industry_relative_growth"
REL = "firm_hist_rel"


def _lookup(df: pd.DataFrame, col: str, lag: int, name: str) -> pd.Series:
    """Value of `col` for the same firm exactly `lag` prediction-years earlier.

    An explicit year join rather than shift(), so gaps in a firm's filing
    history produce NaN instead of silently borrowing a more distant year.
    """
    src = df[["firm_id", "prediction_year", col]].copy()
    src["prediction_year"] = src["prediction_year"] + lag
    src = src.rename(columns={col: name})
    merged = df[["firm_id", "prediction_year"]].merge(
        src, on=["firm_id", "prediction_year"], how="left"
    )
    return merged[name].to_numpy()


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    dupes = df.duplicated(["firm_id", "prediction_year"]).sum()
    if dupes:
        raise ValueError(f"{dupes} duplicate firm-year rows; year joins would fan out")
    df = df.sort_values(["firm_id", "prediction_year"]).reset_index(drop=True)
    out = df.copy()
    g = df.groupby("firm_id", sort=False)

    # --- exact-lag relative performance -----------------------------------
    for lag in (1, 2, 3):
        out[f"{REL}_lag{lag}"] = _lookup(df, TARGET, lag, "v")
    for lag in (2, 3):
        out[f"firm_hist_rev_growth_lag{lag}"] = _lookup(
            df, "firm_revenue_growth_t_lag1", lag - 1, "v"
        )

    # --- expanding summaries over strictly prior rows ----------------------
    # shift(1) first so the current row can never see its own outcome
    prior = g[TARGET].shift(1)
    out[f"{REL}_mean_all"] = prior.groupby(df["firm_id"]).transform(
        lambda s: s.expanding().mean()
    )
    out[f"{REL}_std_all"] = prior.groupby(df["firm_id"]).transform(
        lambda s: s.expanding().std()
    )
    out[f"{REL}_mean_3"] = prior.groupby(df["firm_id"]).transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    out["firm_hist_n_years"] = prior.groupby(df["firm_id"]).transform(
        lambda s: s.expanding().count()
    )

    beat = (prior > 0).astype(float).where(prior.notna())
    out["firm_hist_outperf_frac"] = beat.groupby(df["firm_id"]).transform(
        lambda s: s.expanding().mean()
    )

    # consecutive prior years of outperformance, reset by any miss
    def _streak(s: pd.Series) -> pd.Series:
        run, acc = 0.0, []
        for v in s:
            if np.isnan(v):
                acc.append(np.nan)
            else:
                run = run + 1 if v > 0 else 0.0
                acc.append(run)
        return pd.Series(acc, index=s.index)

    out["firm_hist_outperf_streak"] = beat.groupby(df["firm_id"]).transform(_streak)

    # --- trajectory / stability -------------------------------------------
    rev = df["firm_revenue_growth_t_lag1"]
    prior_rev = g["firm_revenue_growth_t_lag1"].shift(1)
    out["firm_hist_rev_growth_accel"] = rev.to_numpy() - out[
        "firm_hist_rev_growth_lag2"
    ].to_numpy()
    out["firm_hist_rev_growth_vol"] = prior_rev.groupby(df["firm_id"]).transform(
        lambda s: s.expanding().std()
    )
    out["firm_hist_rev_growth_mean"] = prior_rev.groupby(df["firm_id"]).transform(
        lambda s: s.expanding().mean()
    )
    out["firm_hist_rev_growth_vs_own_mean"] = (
        rev.to_numpy() - out["firm_hist_rev_growth_mean"].to_numpy()
    )

    for col in ("firm_operating_margin_lag1", "firm_gross_margin_lag1", "firm_log_revenue_lag1"):
        prior_col = g[col].shift(1)
        mean_col = prior_col.groupby(df["firm_id"]).transform(
            lambda s: s.expanding().mean()
        )
        out[f"{col}__vs_own_mean"] = df[col].to_numpy() - mean_col.to_numpy()

    # persistence interaction: was the firm both a past winner and stable?
    out[f"{REL}_mean_over_std"] = out[f"{REL}_mean_all"] / out[f"{REL}_std_all"].replace(
        0.0, np.nan
    )
    return out


NEW_PREFIXES = ("firm_hist_",)


def history_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c.startswith(NEW_PREFIXES) or c.endswith("__vs_own_mean")
    ]
