"""Industry-level time-varying features.

The feature set describes each firm and the whole macro economy, but the only
thing it says about a firm's industry is a static SIC2 dummy. Nothing captures
whether that industry is currently accelerating, decelerating, or dispersed --
which matters a lot when the target is defined *relative to industry peers*.

All aggregates are cross-sectional over lag1 columns within the same
prediction_year, so they carry exactly the timing the dataset already uses:
everything is known from year t-1 filings before year t begins. Momentum terms
join to the same industry one prediction_year earlier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PREFIX = "firm_ind"

BASE_AGGS = {
    "growth": "firm_revenue_growth_t_lag1",
    "opmargin": "firm_operating_margin_lag1",
    "gpmargin": "firm_gross_margin_lag1",
    "logrev": "firm_log_revenue_lag1",
    "capex": "firm_capex_intensity_lag1",
    "rd": "firm_rd_intensity_lag1",
}


def add_industry_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    key = ["prediction_year", "industry_id"]
    g = out.groupby(key, dropna=False)

    agg = pd.DataFrame(index=g.size().index)
    agg[f"{PREFIX}_size"] = g.size()
    for name, col in BASE_AGGS.items():
        agg[f"{PREFIX}_{name}_median"] = g[col].median()
        agg[f"{PREFIX}_{name}_std"] = g[col].std()
    agg[f"{PREFIX}_growth_p75"] = g["firm_revenue_growth_t_lag1"].quantile(0.75)
    agg[f"{PREFIX}_growth_p25"] = g["firm_revenue_growth_t_lag1"].quantile(0.25)
    agg[f"{PREFIX}_growth_iqr"] = (
        agg[f"{PREFIX}_growth_p75"] - agg[f"{PREFIX}_growth_p25"]
    )
    agg[f"{PREFIX}_frac_pos_growth"] = g["firm_revenue_growth_t_lag1"].apply(
        lambda s: (s > 0).mean()
    )
    agg = agg.reset_index()

    # momentum: same industry, one prediction_year earlier
    prev = agg.copy()
    prev["prediction_year"] = prev["prediction_year"] + 1
    mom_cols = [c for c in agg.columns if c.startswith(PREFIX)]
    prev = prev[key + mom_cols].rename(columns={c: f"{c}__prev" for c in mom_cols})
    agg = agg.merge(prev, on=key, how="left")
    for c in mom_cols:
        agg[f"{c}__mom"] = agg[c] - agg[f"{c}__prev"]
    agg = agg.drop(columns=[f"{c}__prev" for c in mom_cols])

    out = out.merge(agg, on=key, how="left", validate="many_to_one")

    # firm's deviation from its own industry-year aggregate
    for name, col in BASE_AGGS.items():
        out[f"{PREFIX}_dev_{name}"] = (
            out[col].to_numpy() - out[f"{PREFIX}_{name}_median"].to_numpy()
        )
    # scale-free version of the growth deviation
    denom = out[f"{PREFIX}_growth_std"].replace(0.0, np.nan)
    out[f"{PREFIX}_dev_growth_z"] = out[f"{PREFIX}_dev_growth"] / denom
    return out


def industry_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(PREFIX)]
