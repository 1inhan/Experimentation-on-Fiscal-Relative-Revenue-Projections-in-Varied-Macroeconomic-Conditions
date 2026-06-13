"""Build seed-bagged and rank-averaged variants from raw holdout predictions.

seed bag : average the probabilities of the same model across seed offsets
rank avg : per holdout year, convert each member's score to a percentile rank
           and average (scale-free, so it can mix a ranker's raw scores with
           probabilities)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from score import score, score_by_year

KEYS = ["firm_id", "prediction_year"]


def seed_bag(preds: pd.DataFrame) -> pd.DataFrame:
    out = (
        preds.groupby(["model", *KEYS], as_index=False)
        .agg(
            predicted_probability_outperform=("predicted_probability_outperform", "mean"),
            actual_outperform=("actual_outperform", "first"),
            industry_id=("industry_id", "first"),
        )
    )
    out["model"] = out["model"] + "_bag"
    # derived rows collapse the seed axis; -1 keeps them from being dropped by
    # the seed-aware groupby in score()
    out["seed_offset"] = -1
    return out


def rank_average(preds: pd.DataFrame, members: list[str], name: str) -> pd.DataFrame:
    sub = preds[preds["model"].isin(members)].copy()
    if sub["model"].nunique() != len(members):
        missing = set(members) - set(sub["model"].unique())
        raise SystemExit(f"missing members: {missing}")
    sub["r"] = sub.groupby(["model", "prediction_year"])[
        "predicted_probability_outperform"
    ].rank(pct=True)
    out = sub.groupby(KEYS, as_index=False).agg(
        predicted_probability_outperform=("r", "mean"),
        actual_outperform=("actual_outperform", "first"),
        industry_id=("industry_id", "first"),
    )
    out["model"] = name
    out["seed_offset"] = -1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--start-year", type=int, default=None)
    ap.add_argument("--bag", action="store_true", help="average seeds per model first")
    ap.add_argument(
        "--ensemble",
        action="append",
        default=[],
        metavar="NAME=M1,M2",
        help="rank-average the listed models into a new row",
    )
    ap.add_argument("--by-year", action="store_true")
    a = ap.parse_args()

    preds = pd.concat([pd.read_parquet(p) for p in a.paths], ignore_index=True)
    if a.start_year:
        preds = preds[preds["prediction_year"] >= a.start_year]

    frames = [preds]
    if a.bag:
        frames.append(seed_bag(preds))
    pool = pd.concat(frames, ignore_index=True)

    for spec in a.ensemble:
        name, members = spec.split("=", 1)
        frames.append(rank_average(pool, members.split(","), name))
    pool = pd.concat(frames, ignore_index=True)

    print(score(pool).round(4).to_string(index=False))
    if a.by_year:
        print()
        print(
            score_by_year(pool)
            .pivot_table(index="year", columns="model", values="top10_precision")
            .round(4)
            .to_string()
        )


if __name__ == "__main__":
    main()
