from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SPLIT_FEATURES = [
    "firm_log_assets_lag1",
    "firm_revenue_growth_t_lag1",
    "firm_gross_margin_lag1",
    "firm_operating_margin_lag1",
    "firm_net_margin_lag1",
    "firm_liabilities_to_assets_lag1",
    "firm_cash_to_assets_lag1",
    "firm_current_ratio_lag1",
    "firm_capex_intensity_lag1",
    "firm_rd_intensity_lag1",
    "firm_free_cash_flow_margin_lag1",
]


@dataclass(frozen=True)
class SplitConfig:
    k_folds: int = 5
    repetitions: int = 3
    seed: int = 2026
    mmd_reference_count: int = 25
    mmd_acceptance_quantile: float = 0.25
    mmd_max_attempts: int = 100


def build_cv_splits(dataset_path: Path, output_dir: Path, config: SplitConfig = SplitConfig()) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_path, dtype={"firm_id": str, "cik": str, "industry_id": str})
    assignments = []
    diagnostics = []
    methods = ["ordinary", "industry_stratified", "industry_stratified_mmd"]
    for year in sorted(df["prediction_year"].unique()):
        year_df = df[df["prediction_year"] == year].reset_index(drop=True)
        state = build_financial_state(year_df)
        for method in methods:
            result = build_method_year_splits(year_df, state, method, config)
            assignments.append(result["assignments"])
            diagnostics.extend(result["diagnostics"])

    assignment_df = pd.concat(assignments, ignore_index=True)
    diagnostics_df = pd.DataFrame(diagnostics)
    assignment_path = output_dir / "cv_fold_assignments.csv"
    diagnostics_path = output_dir / "cv_split_diagnostics.csv"
    summary_path = output_dir / "cv_split_summary.json"
    assignment_df.to_csv(assignment_path, index=False)
    diagnostics_df.to_csv(diagnostics_path, index=False)
    summary = summarize_diagnostics(assignment_df, diagnostics_df, dataset_path, config)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    return {
        "assignment_path": str(assignment_path),
        "diagnostics_path": str(diagnostics_path),
        "summary_path": str(summary_path),
        "assignment_rows": len(assignment_df),
        "diagnostic_rows": len(diagnostics_df),
        "summary": summary,
    }


def build_method_year_splits(df: pd.DataFrame, state: np.ndarray, method: str, config: SplitConfig) -> dict:
    rng = np.random.default_rng(config.seed + int(df["prediction_year"].iloc[0]) * 1009 + method_seed_offset(method))
    assignments = []
    diagnostics = []
    threshold = None
    if method == "industry_stratified_mmd":
        reference_scores = []
        for _ in range(config.mmd_reference_count):
            folds = industry_stratified_folds(df, config.k_folds, rng)
            reference_scores.append(aggregate_mmd_score(df, state, folds))
        threshold = float(np.quantile(reference_scores, config.mmd_acceptance_quantile))

    for repetition in range(config.repetitions):
        attempts = 1
        if method == "ordinary":
            folds = ordinary_folds(len(df), config.k_folds, rng)
            score = aggregate_mmd_score(df, state, folds)
            accepted = True
        elif method == "industry_stratified":
            folds = industry_stratified_folds(df, config.k_folds, rng, repetition=repetition)
            score = aggregate_mmd_score(df, state, folds)
            accepted = True
        else:
            accepted = False
            score = np.nan
            folds = None
            for attempts in range(1, config.mmd_max_attempts + 1):
                candidate = industry_stratified_folds(df, config.k_folds, rng, repetition=repetition + attempts)
                candidate_score = aggregate_mmd_score(df, state, candidate)
                if candidate_score <= threshold:
                    folds = candidate
                    score = candidate_score
                    accepted = True
                    break
            if folds is None:
                folds = industry_stratified_folds(df, config.k_folds, rng, repetition=repetition)
                score = aggregate_mmd_score(df, state, folds)

        assignment_rows = pd.DataFrame({
            "firm_id": df["firm_id"],
            "prediction_year": df["prediction_year"],
            "industry_id": df["industry_id"],
            "method": method,
            "repetition": repetition,
            "fold": folds,
        })
        assignments.append(assignment_rows)
        diagnostics.append({
            "prediction_year": int(df["prediction_year"].iloc[0]),
            "method": method,
            "repetition": repetition,
            "rows": len(df),
            "accepted": int(accepted),
            "attempts": attempts,
            "mmd_score": float(score),
            "mmd_threshold": threshold,
            **fold_size_diagnostics(folds, config.k_folds),
            **industry_balance_diagnostics(df, folds, config.k_folds),
        })
    return {
        "assignments": pd.concat(assignments, ignore_index=True),
        "diagnostics": diagnostics,
    }


def ordinary_folds(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    order = rng.permutation(n)
    folds = np.empty(n, dtype=int)
    for fold, indices in enumerate(np.array_split(order, k)):
        folds[indices] = fold
    return folds


def industry_stratified_folds(
    df: pd.DataFrame,
    k: int,
    rng: np.random.Generator,
    *,
    repetition: int = 0,
) -> np.ndarray:
    folds = np.empty(len(df), dtype=int)
    for industry, group in df.groupby("industry_id", sort=True):
        indices = group.index.to_numpy()
        shuffled = rng.permutation(indices)
        slots = balanced_slots(len(indices), k, offset=repetition)
        for idx, fold in zip(shuffled, slots, strict=False):
            folds[idx] = fold
    return folds


def balanced_slots(n: int, k: int, *, offset: int = 0) -> np.ndarray:
    base = n // k
    remainder = n % k
    counts = np.full(k, base, dtype=int)
    for i in range(remainder):
        counts[(i + offset) % k] += 1
    return np.concatenate([np.full(count, fold, dtype=int) for fold, count in enumerate(counts)])


def build_financial_state(df: pd.DataFrame) -> np.ndarray:
    columns = [column for column in SPLIT_FEATURES if column in df.columns]
    if not columns:
        return np.zeros((len(df), 1))
    state_parts = []
    for industry, group in df.groupby("industry_id", sort=False):
        values = group[columns].apply(pd.to_numeric, errors="coerce")
        medians = values.median(axis=0, skipna=True)
        global_medians = df[columns].apply(pd.to_numeric, errors="coerce").median(axis=0, skipna=True)
        medians = medians.fillna(global_medians).fillna(0.0)
        missing = values.isna().astype(float)
        filled = values.fillna(medians)
        mad = (filled - medians).abs().median(axis=0).replace(0, np.nan)
        robust_scale = (1.4826 * mad).fillna(1.0)
        z = ((filled - medians) / robust_scale).clip(-5, 5)
        state_parts.append(pd.DataFrame(
            np.hstack([z.to_numpy(dtype=float), missing.to_numpy(dtype=float)]),
            index=group.index,
        ))
    state_df = pd.concat(state_parts).sort_index()
    return state_df.to_numpy(dtype=float)


def aggregate_mmd_score(df: pd.DataFrame, state: np.ndarray, folds: np.ndarray) -> float:
    total = len(df)
    score = 0.0
    for industry, group in df.groupby("industry_id", sort=False):
        indices = group.index.to_numpy()
        h_all = state[indices]
        bandwidth = median_pairwise_distance(h_all)
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            bandwidth = 1.0
        industry_score = 0.0
        fold_count = 0
        for fold in sorted(set(folds[indices])):
            fold_indices = indices[folds[indices] == fold]
            if len(fold_indices) == 0:
                continue
            h_fold = state[fold_indices]
            industry_score += mmd2(h_fold, h_all, bandwidth)
            fold_count += 1
        if fold_count:
            score += (len(indices) / total) * (industry_score / fold_count)
    return float(score)


def median_pairwise_distance(x: np.ndarray, max_points: int = 200) -> float:
    if len(x) < 2:
        return 1.0
    sample = x
    if len(x) > max_points:
        sample = x[np.linspace(0, len(x) - 1, max_points, dtype=int)]
    diffs = sample[:, None, :] - sample[None, :, :]
    distances = np.sqrt(np.sum(diffs * diffs, axis=2))
    upper = distances[np.triu_indices_from(distances, k=1)]
    upper = upper[np.isfinite(upper)]
    return float(np.median(upper)) if len(upper) else 1.0


def mmd2(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
    gamma = 1.0 / (2.0 * bandwidth * bandwidth)
    k_xx = gaussian_kernel_mean(x, x, gamma)
    k_yy = gaussian_kernel_mean(y, y, gamma)
    k_xy = gaussian_kernel_mean(x, y, gamma)
    return max(0.0, float(k_xx + k_yy - 2.0 * k_xy))


def gaussian_kernel_mean(x: np.ndarray, y: np.ndarray, gamma: float, max_points: int = 200) -> float:
    if len(x) > max_points:
        x = x[np.linspace(0, len(x) - 1, max_points, dtype=int)]
    if len(y) > max_points:
        y = y[np.linspace(0, len(y) - 1, max_points, dtype=int)]
    diffs = x[:, None, :] - y[None, :, :]
    squared = np.sum(diffs * diffs, axis=2)
    return float(np.exp(-gamma * squared).mean())


def fold_size_diagnostics(folds: np.ndarray, k: int) -> dict:
    counts = np.bincount(folds, minlength=k)
    proportions = counts / counts.sum()
    return {
        "min_fold_size": int(counts.min()),
        "max_fold_size": int(counts.max()),
        "max_fold_size_deviation": float(np.max(np.abs(proportions - (1 / k)))),
    }


def industry_balance_diagnostics(df: pd.DataFrame, folds: np.ndarray, k: int) -> dict:
    max_deviation = 0
    for industry, group in df.groupby("industry_id", sort=False):
        counts = np.bincount(folds[group.index.to_numpy()], minlength=k)
        max_deviation = max(max_deviation, int(counts.max() - counts.min()))
    return {"max_industry_count_fold_range": max_deviation}


def summarize_diagnostics(assignments: pd.DataFrame, diagnostics: pd.DataFrame, dataset_path: Path, config: SplitConfig) -> dict:
    method_summary = {}
    for method, group in diagnostics.groupby("method"):
        method_summary[method] = {
            "rows": int(len(group)),
            "mean_mmd_score": float(group["mmd_score"].mean()),
            "median_mmd_score": float(group["mmd_score"].median()),
            "mean_attempts": float(group["attempts"].mean()),
            "accepted_rate": float(group["accepted"].mean()),
            "max_industry_count_fold_range": int(group["max_industry_count_fold_range"].max()),
        }
    return {
        "dataset_path": str(dataset_path),
        "assignment_rows": int(len(assignments)),
        "diagnostic_rows": int(len(diagnostics)),
        "k_folds": config.k_folds,
        "repetitions": config.repetitions,
        "seed": config.seed,
        "mmd_reference_count": config.mmd_reference_count,
        "mmd_acceptance_quantile": config.mmd_acceptance_quantile,
        "mmd_max_attempts": config.mmd_max_attempts,
        "methods": method_summary,
        "prediction_years": [int(year) for year in sorted(assignments["prediction_year"].unique())],
    }


def method_seed_offset(method: str) -> int:
    return {
        "ordinary": 11,
        "industry_stratified": 23,
        "industry_stratified_mmd": 37,
    }[method]
