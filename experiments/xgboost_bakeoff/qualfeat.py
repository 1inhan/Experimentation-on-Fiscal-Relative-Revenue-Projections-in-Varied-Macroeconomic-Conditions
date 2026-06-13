"""Growth-quality features: separating durable growth from one-off spikes.

Profiling the top-decile misses showed a specific cohort: loss-making,
R&D-heavy, asset-inflating firms that posted one strong revenue year and did
not repeat. Operating margin -42 vs -19 for the hits, R&D intensity 20 vs 9,
asset growth 71 vs 50.

The raw ingredients are all in the panel, but the discriminating signal lives in
RATIOS between them -- accruals, burn, dilution-adjusted growth -- and a tree
has to spend a lot of depth to reconstruct a ratio from two columns. Handing
them over directly is cheap and targets exactly the observed failure mode.

Accruals in particular is a long-standing quality signal in the accounting
literature: earnings far above operating cash flow tend to mean-revert.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PREFIX = "firm_q"


def _safe_div(a: pd.Series, b: pd.Series, floor: float = 1e-9) -> np.ndarray:
    b = b.replace(0.0, np.nan)
    out = a.to_numpy(dtype=float) / b.abs().clip(lower=floor).to_numpy(dtype=float)
    return np.where(np.isfinite(out), out, np.nan)


def add_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    g = lambda c: pd.to_numeric(out[c], errors="coerce") if c in out.columns else pd.Series(np.nan, index=out.index)  # noqa: E731

    rev = g("firm_revenue_lag1")
    assets = g("firm_assets_lag1")
    ni = g("firm_net_income_lag1")
    ocf = g("firm_operating_cash_flow_lag1")
    fcf = g("firm_free_cash_flow_lag1")
    cash = g("firm_cash_and_equivalents_lag1")
    rd = g("firm_rd_expense_lag1")
    gp = g("firm_gross_profit_lag1")
    capex = g("firm_capital_expenditures_lag1")
    debt = g("firm_total_debt_lag1")
    opm = g("firm_operating_margin_lag1")
    rev_gr = g("firm_revenue_growth_t_lag1")
    asset_gr = g("firm_asset_growth_lag1")
    share_gr = g("firm_diluted_share_growth_lag1")

    # --- earnings quality -------------------------------------------------
    # accruals: profit the firm booked but did not collect in cash
    out[f"{PREFIX}_accruals"] = _safe_div(ni - ocf, assets)
    out[f"{PREFIX}_ocf_to_ni"] = _safe_div(ocf, ni)

    # --- is the growth self-funded? ---------------------------------------
    out[f"{PREFIX}_ocf_margin"] = _safe_div(ocf, rev)
    out[f"{PREFIX}_burning_cash"] = (ocf < 0).astype(float)
    out[f"{PREFIX}_unprofitable"] = (opm < 0).astype(float)
    # years of cash left at the current burn rate; large/NaN when not burning
    burn = (-ocf).clip(lower=0)
    out[f"{PREFIX}_runway_years"] = np.where(
        burn.to_numpy() > 0, _safe_div(cash, burn), np.nan
    )
    out[f"{PREFIX}_cash_to_assets_x_burn"] = _safe_div(cash, assets) * out[
        f"{PREFIX}_burning_cash"
    ].to_numpy()

    # --- growth that is real vs growth that is bought ---------------------
    # assets inflating faster than revenue: acquisition or capex without payoff
    out[f"{PREFIX}_asset_gr_less_rev_gr"] = asset_gr.to_numpy() - rev_gr.to_numpy()
    # revenue growth funded by issuing shares is not organic
    out[f"{PREFIX}_rev_gr_less_share_gr"] = rev_gr.to_numpy() - share_gr.to_numpy()
    out[f"{PREFIX}_share_gr_less_rev_gr"] = share_gr.to_numpy() - rev_gr.to_numpy()
    out[f"{PREFIX}_capex_to_ocf"] = _safe_div(capex, ocf)
    out[f"{PREFIX}_debt_to_ocf"] = _safe_div(debt, ocf)

    # --- spend intensity relative to what it actually earns ---------------
    out[f"{PREFIX}_rd_to_gross_profit"] = _safe_div(rd, gp)
    out[f"{PREFIX}_rd_to_cash"] = _safe_div(rd, cash)
    out[f"{PREFIX}_fcf_margin"] = _safe_div(fcf, rev)
    out[f"{PREFIX}_fcf_positive"] = (fcf > 0).astype(float)

    # --- composite: growth weighted by whether the firm can sustain it ----
    out[f"{PREFIX}_growth_x_margin"] = rev_gr.to_numpy() * opm.to_numpy()
    out[f"{PREFIX}_growth_x_profitable"] = rev_gr.to_numpy() * (
        1.0 - out[f"{PREFIX}_unprofitable"].to_numpy()
    )
    # the exact miss profile: fast growth, losing money, inflating assets
    out[f"{PREFIX}_spike_risk"] = (
        out[f"{PREFIX}_unprofitable"].to_numpy()
        * np.clip(rev_gr.to_numpy(), 0, None)
        * np.clip(out[f"{PREFIX}_asset_gr_less_rev_gr"].to_numpy(), 0, None)
    )
    return out


def quality_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(PREFIX)]
