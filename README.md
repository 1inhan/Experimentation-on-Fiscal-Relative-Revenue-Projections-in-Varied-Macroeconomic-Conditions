# Revenue Growth Relative to Industry Peers

This repository contains a reproducible Python research pipeline for an undergraduate machine-learning thesis on:

> Which company-level financial characteristics and macroeconomic conditions are associated with next-year revenue growth relative to industry peers?

The project builds a U.S. public-company annual panel from free public sources, engineers firm and macro features using only information available before the prediction year, and evaluates forecast-safe models for identifying companies likely to outperform their industry median revenue growth.

## A note on the commit history

The experiments in this repository were run one per day over roughly seven
weeks. They were **not** committed as they were produced — `experiments/` was
excluded from version control during the project, and the full set was
committed retroactively in a single pass once the work had been reviewed. Each
commit is dated to the day its experiment was run, ordered by experiment number.

Two things follow, stated here rather than left to be discovered:

- **Commit dates are reconstructed**, not contemporaneous. They record when each
  experiment ran, not when it reached git.
- **Filesystem timestamps on the artifacts match neither.** They were rewritten
  by a later review pass and cluster into a few days at the end of the project.

[`docs/EXTERNAL_REVIEW_LOG.md`](docs/EXTERNAL_REVIEW_LOG.md) records the review
timestamps as observed, which experiments are covered, and which large
prediction files were omitted for size.

## Current Research Status

The current recommended model is the **Exp7 full-history walk-forward boosted-tree model**.

The strongest practical finding so far is that the model is better framed as a **ranking/screening model** than as a high-accuracy all-company classifier:

| Backtest | Rows | Accuracy | AUC | Top-10% precision |
|---|---:|---:|---:|---:|
| Exp7 walk-forward, 2016-2024 | 25,249 | 63.36% | 68.76% | 82.79% |
| Exp7 walk-forward, 2021-2024 | 11,862 | 62.20% | 67.34% | 79.80% |

The report below explains the full methodology, experiment sequence, negative results, and open hypotheses:

- [Consultation Report](docs/CONSULTATION_REPORT.md)
- [Experiment 7 Methodology and Consultation Report](docs/EXP7_METHODOLOGY_AND_CONSULTATION_REPORT.md)

## Data Sources

Only free public sources are used:

- SEC Financial Statement Data Sets and EDGAR-derived annual filing metadata
- FRED macroeconomic time series, aggregated to annual features

The local data pipeline uses CIK as the permanent company identifier. Tickers are not used as primary identifiers.

Large datasets and generated experiment artifacts are intentionally excluded from GitHub by `.gitignore`.

## Data Design

Each modeling row is one company-year:

```text
firm_id / CIK
feature_year = t - 1
prediction_year = t
features = firm and macro information available in t - 1
target = company revenue growth in t - SIC2 industry median revenue growth in t
```

The binary classification target used in the later experiments is:

```text
actual_outperform = target_primary_industry_relative_growth > 0
```

That is, the model predicts whether a company beats the median revenue growth of its SIC2 industry peer group in the next fiscal year.

## Repository Layout

```text
src/public_mna/        Python package and CLI commands
tests/                 Unit tests
docs/                  Methodology and consultation-ready reports
data/                  Local raw/intermediate/processed data, ignored by Git
experiments/           Local experiment outputs, ignored by Git
export/                Local teammate/export bundle, ignored by Git
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run tests:

```bash
PYTHONPATH=src python -m pytest
```

## Main Pipeline Commands

Audit local SEC Financial Statement Data Set downloads:

```bash
public-mna audit-sec-bulk
```

Select U.S. annual 10-K filings:

```bash
public-mna select-annual-filings
```

Extract annual financial facts:

```bash
public-mna extract-annual-facts
```

Build annual company panel:

```bash
public-mna build-annual-panel
```

Clean FRED macro data:

```bash
public-mna clean-fred
```

Build the independent-year modeling dataset:

```bash
public-mna build-independent-year
```

Train the main walk-forward model:

```bash
public-mna train-walk-forward-pooled-cv \
  --start-test-year 2012 \
  --end-test-year 2024 \
  --min-train-years 1 \
  --output-dir experiments/experiment_7_walk_forward_pooled_cv_full_history
```

## Experiment Commands

Important model experiments currently implemented:

```bash
public-mna train-pooled-macro-interactions
public-mna train-temporal-validation
public-mna train-temporal-model-zoo
public-mna train-walk-forward-pooled-cv
public-mna train-attention-sequences
public-mna train-one-year-transfer
public-mna train-ema-dirichlet
public-mna train-transformer-sequences
public-mna train-transfer-gap-weighting
public-mna train-forecast-safe-ensemble
public-mna train-diverse-model-ensemble
public-mna train-regime-dynamic-ensemble
public-mna train-top-decile-two-stage-ensemble
public-mna train-stability-penalized-ensemble
public-mna train-hgb-regularization-grid
```

## SEC Access Policy

The safest workflow is local-first: manually download SEC bulk Financial Statement Data Set ZIPs and run the pipeline against disk files. The bulk-data workflow makes no SEC API calls during modeling.

For API-based ingestion commands, the client supports:

- configurable `User-Agent`
- local caching
- request pacing
- retry with exponential backoff
- `Retry-After` handling
- per-run request budget

Set the SEC user agent with:

```bash
export PUBLIC_MNA_SEC_USER_AGENT="PublicMNAResearch/0.1 your-name your-email@example.com"
```

## Publication Notes

This repo is configured to keep large data artifacts out of Git:

- `data/`
- `experiments/`
- `export/`
- local SQLite databases

For a public GitHub release, publish the code, tests, README, and consultation report. Release datasets and large prediction files separately only if needed.
