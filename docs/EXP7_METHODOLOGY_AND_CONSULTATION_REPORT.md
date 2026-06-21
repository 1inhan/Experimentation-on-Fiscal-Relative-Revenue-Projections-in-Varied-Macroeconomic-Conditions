# Experiment 7 Methodology and Consultation Report

## Executive Summary

Experiment 7 is the current primary submitted model for forecasting whether a U.S. public company will outperform the median revenue growth of its SIC2 industry peer group in the next fiscal year.

The model should be described as a forecast-safe, walk-forward screening model. It is not claiming to precisely predict a company's revenue growth percentage. Instead, it estimates the probability that a company will beat its industry peer median next year, then ranks companies by that probability.

The most useful performance statistic is top-decile precision:

| Evaluation period | Holdout rows | Accuracy | Balanced accuracy | AUC | Top 10% precision |
|---|---:|---:|---:|---:|---:|
| 2012-2024 | 37,163 | 62.77% | 62.77% | 67.96% | 79.90% |
| 2016-2024 | 25,249 | 63.36% | 63.36% | 68.76% | 82.79% |
| 2021-2024 | 11,862 | 62.20% | 62.20% | 67.34% | 79.80% |

Interpretation: across all companies, the classifier is moderately predictive. However, when used as a ranking tool and only the model's highest-confidence 10% of predicted outperformers are selected, roughly 80-83% actually outperform their SIC2 industry median in the next fiscal year.

## Research Question

The project asks:

> Which company-level financial characteristics and macroeconomic conditions are associated with next-year revenue growth relative to industry peers?

The model is designed around industry-relative growth rather than raw revenue growth, because raw revenue growth is structurally different across industries. A software company, a bank, a hotel operator, and an oil producer should not be judged against one shared raw growth benchmark.

## Unit of Observation

Each row is one company-year.

```text
firm_id / CIK
feature_year = t - 1
prediction_year = t
features = SEC firm characteristics and FRED macro conditions available by t - 1
target = company revenue growth in prediction_year t minus SIC2 median revenue growth in t
```

CIK is used as the permanent company identifier. Tickers are not used as the primary identifier because tickers can change over time.

## Target Variable

The continuous target is:

```text
target_primary_industry_relative_growth
  = company_revenue_growth_t
    - median_revenue_growth_of_SIC2_peer_group_t
```

The binary classification label used by Exp7 is:

```text
actual_outperform = target_primary_industry_relative_growth > 0
```

A value of `True` means the company grew faster than the median company in its SIC2 peer group during the prediction year. A value of `False` means it did not.

## Data Sources

Only free public data sources are used.

SEC data provides company identity, CIK, SIC classification, filing metadata, fiscal-year periods, and annual financial statement variables extracted from XBRL/Financial Statement Data Sets.

FRED data provides macroeconomic context such as real GDP growth, CPI inflation, unemployment, federal funds rate, yield curve spread, and recession indicators.

The modeling workflow uses locally cached/downloaded bulk data. Large raw and generated files are intentionally excluded from GitHub and must be shared separately when someone needs to reproduce the run from raw data.

## Data Cleaning and Filtering

The pipeline narrows the raw SEC data to the rows appropriate for the research question:

1. Keep U.S. companies rather than foreign-reporting issuers.
2. Keep annual filings rather than quarterly observations.
3. Use 10-K annual reporting logic for fiscal-year company observations.
4. Use CIK as the stable firm identifier.
5. Map firms into SIC2 peer groups for industry-relative targets.
6. Require enough revenue history to calculate year-over-year revenue growth.
7. Remove rows where the next-year target cannot be calculated.
8. Merge in FRED macro variables using only information from the feature year or earlier.

The final Exp7 modeling dataset is:

```text
data/processed/independent_year_primary_dataset.csv
```

Rows available to Exp7 after requiring the target:

```text
37,737 company-year rows
6,643 unique CIKs
prediction years 2011-2024 available in the dataset
holdout test years 2012-2024 used in the full Exp7 run
```

## Feature Design

Exp7 uses feature engineering from `build_temporal_feature_frame`.

For the 2024 holdout run, the feature matrix contains:

| Feature group | Count | Purpose |
|---|---:|---|
| Base numeric firm and macro features | 84 | Direct SEC financial ratios, firm scale variables, lagged firm characteristics, and lagged FRED macro variables |
| SIC2 industry dummy variables | 38 | Let the model learn industry-level baseline differences |
| Macro regime indicators | 6 | Convert macro conditions into interpretable high/low regime states |
| Firm x macro interactions | 84 | Let firm characteristics matter differently under different macro conditions |
| Industry x macro-regime interactions | 228 | Let each SIC2 industry respond differently to macro regimes |
| Total | 440 | Complete 2024 Exp7 feature set |

The macro regime indicators are:

| Regime variable | Definition |
|---|---|
| `regime_high_inflation` | CPI growth above the historical training median |
| `regime_high_rates` | federal funds rate above the historical training median |
| `regime_high_unemployment` | unemployment above the historical training median |
| `regime_weak_gdp` | real GDP growth below the historical training median |
| `regime_inverted_yield_curve` | 10-year minus 2-year Treasury spread below zero |
| `regime_recession_year` | recession indicator above zero |

Thresholds are computed from the historical training pool for each holdout year, not from the future holdout year.

## Leakage Controls

The main design rule is that no feature for prediction year `t` can use information from year `t` or later.

Exp7 enforces this in several ways:

1. The holdout year is always strictly later than every row used for model fitting.
2. Feature preprocessing medians, winsorization bounds, and zero-variance filtering are learned from the training data only.
3. Macro regime thresholds are learned from the historical training pool only.
4. Target and prediction-year target components are explicitly excluded from feature columns.
5. The final model for a holdout year is fit only on prior prediction years.

This is why Exp7 is considered forecast-safe. For example, the 2024 holdout model trains on rows from 2011-2023 and predicts 2024.

## Splitting Methodology

Exp7 has two evaluation layers.

First, inside the historical pool, it runs repeated stratified cross-validation:

```text
For each holdout year Y:
  historical pool = all rows with prediction_year < Y
  repeat 3 times:
    split historical pool into 5 stratified folds
    train on 4 folds
    validate on 1 fold
```

The stratification key combines industry group and outcome label when enough observations exist:

```text
stratum = SIC2 industry group + actual_outperform label
```

If the industry/outcome strata are too sparse for the requested number of folds, the code falls back to target-only stratification.

Second, after inner CV is recorded, the actual backtest is run:

```text
For each holdout year Y:
  train final model on all rows before Y
  test on all rows from Y
```

This second layer is the real forecast test. The holdout year is never included in training or cross-validation.

## Model Architecture

Exp7 uses a histogram-based gradient boosting classifier:

```text
HistGradientBoostingClassifier
learning_rate = 0.05
max_iter = 300
max_leaf_nodes = 31
l2_regularization = 0.1
early_stopping = True
random_seed = 2026 plus deterministic year/fold offsets
```

Conceptually, the model is an additive boosted-tree classifier:

```text
log odds(outperform)
  = tree_1(features)
  + learning_rate * tree_2(features)
  + ...
  + learning_rate * tree_N(features)
```

Each tree partitions companies into nonlinear regions of the feature space. Boosting then sequentially adds trees that correct the mistakes of earlier trees. This is a good match for the thesis problem because financial ratios and macro conditions are not expected to have only linear effects. For example, leverage may be manageable in low-rate regimes but harmful in high-rate regimes, and revenue scale may matter differently across industries.

The model output is:

```text
predicted_probability_outperform
```

The default binary prediction is:

```text
predicted_outperform = predicted_probability_outperform >= 0.5
```

The top-decile screening result is calculated separately by ranking companies within each holdout year by predicted probability and selecting the highest 10%.

## Evaluation Metrics

Exp7 reports both broad classification metrics and confidence-slice metrics.

Accuracy is the share of all holdout companies classified correctly.

Balanced accuracy is the average of true-positive rate and true-negative rate. This is useful because it does not let one class dominate the score.

Precision among predicted outperformers answers:

```text
Among companies predicted to outperform, how many actually outperformed?
```

Recall among actual outperformers answers:

```text
Among companies that actually outperformed, how many did the model identify?
```

AUC measures how well predicted probabilities rank outperformers above non-outperformers across all possible probability thresholds.

Top-10% precision answers the most practical screening question:

```text
If we only take the model's highest-probability 10% of companies for a given year,
what share actually beat their industry median?
```

Top-10% precision does not use future information to choose the companies. The ranking is based only on model-predicted probability. Future outcomes are used only afterward to score whether the selected companies actually outperformed.

## Holdout Results by Year

| Test year | Train rows | Holdout rows | Accuracy | Balanced accuracy | AUC | Top 10% n | Top 10% precision |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2012 | 574 | 2,792 | 53.44% | 53.44% | 54.55% | 280 | 56.43% |
| 2013 | 3,366 | 3,065 | 62.54% | 62.54% | 67.44% | 307 | 75.90% |
| 2014 | 6,431 | 3,067 | 64.62% | 64.62% | 71.04% | 307 | 80.46% |
| 2015 | 9,498 | 2,990 | 64.88% | 64.88% | 71.10% | 299 | 80.94% |
| 2016 | 12,488 | 2,760 | 67.14% | 67.14% | 71.64% | 276 | 86.59% |
| 2017 | 15,248 | 2,674 | 64.81% | 64.81% | 70.81% | 268 | 86.19% |
| 2018 | 17,922 | 2,394 | 65.46% | 65.46% | 70.39% | 240 | 82.08% |
| 2019 | 20,316 | 2,729 | 63.32% | 63.32% | 69.56% | 273 | 87.18% |
| 2020 | 23,045 | 2,830 | 61.45% | 61.45% | 67.81% | 283 | 84.81% |
| 2021 | 25,875 | 2,880 | 59.69% | 59.68% | 64.36% | 288 | 76.39% |
| 2022 | 28,755 | 3,152 | 60.95% | 60.94% | 66.56% | 316 | 75.32% |
| 2023 | 31,907 | 2,942 | 63.36% | 63.36% | 68.37% | 295 | 84.41% |
| 2024 | 34,849 | 2,888 | 64.89% | 64.89% | 70.11% | 289 | 83.39% |

## Consultation Interpretation

Exp7 is useful, but its best use is not as a perfect all-company classifier. The all-company accuracy is only in the low-to-mid 60% range, which is realistic for firm-level revenue outperformance because revenue growth is affected by events not present in SEC/FRED data: product launches, management changes, acquisitions, customer concentration, pricing changes, competitive shocks, and firm-specific strategy.

The stronger result is that the model creates a meaningful ranking. The top 10% of model-ranked companies substantially outperform random selection from a roughly 50/50 target. This supports using the model as a high-confidence screening tool.

The main weakness appears in 2021 and 2022. Those years show the largest drop from historical CV to future holdout performance, consistent with a macro regime shift around COVID/post-COVID conditions. The model had not previously seen macroeconomic conditions with the same combination of pandemic recovery, inflation, rate changes, and unusual sector effects.

## CV to Holdout Drop

| Test year | CV accuracy | Holdout accuracy | Accuracy gap | CV AUC | Holdout AUC | AUC gap |
|---:|---:|---:|---:|---:|---:|---:|
| 2016 | 64.05% | 67.14% | +3.09 pp | 70.08% | 71.64% | +1.55 pp |
| 2017 | 64.82% | 64.81% | -0.01 pp | 70.87% | 70.81% | -0.06 pp |
| 2018 | 64.76% | 65.46% | +0.69 pp | 70.90% | 70.39% | -0.51 pp |
| 2019 | 64.90% | 63.32% | -1.58 pp | 70.97% | 69.56% | -1.40 pp |
| 2020 | 65.08% | 61.45% | -3.63 pp | 71.07% | 67.81% | -3.26 pp |
| 2021 | 64.88% | 59.69% | -5.20 pp | 71.00% | 64.36% | -6.63 pp |
| 2022 | 64.69% | 60.95% | -3.74 pp | 70.76% | 66.56% | -4.19 pp |
| 2023 | 64.60% | 63.36% | -1.24 pp | 70.63% | 68.37% | -2.27 pp |
| 2024 | 64.62% | 64.89% | +0.27 pp | 70.61% | 70.11% | -0.50 pp |

This drop is important for consultation. The model validates well inside the historical pool, but future-year performance depends on whether the next year resembles the historical macro/industry regimes the model has already seen.

## Why Exp7 Was Chosen

Exp7 is preferred because it aligns with the intended real-world prediction setting:

1. It predicts future years from past years only.
2. It pools historical company-years so the model has enough data to learn cross-industry and macro interactions.
3. It keeps the unit of observation simple: each company-year is treated as an independent forecast case.
4. It evaluates on true unseen calendar years, not just random folds.
5. It produces a ranked list of companies, which is more useful than only a binary label.

This design is stronger than same-year random cross-validation because same-year splits can leak the structure of a year's macro environment into both training and validation. Exp7 avoids that by reserving the entire next year as the final holdout.

## Limitations

The model does not observe many firm-specific growth drivers, including product releases, management execution, customer wins/losses, mergers, litigation, or market-share changes.

The model is sensitive to macro regime shifts. Performance weakened in 2021 and 2022, suggesting that historical relationships between SEC financials, macro variables, and industry-relative growth changed during the COVID/post-COVID period.

The target is industry-relative but only uses SIC2 peer groups. SIC2 is broad, so companies within the same SIC2 group can still have different business models.

The company-year rows are treated as independent observations. Exp7 does not explicitly model each company's multi-year trajectory as a sequence.

The model architecture is a strong classical tabular model, but it is not a custom neural architecture. Later experiments tested custom ensembles, residual correction, macro gating, EMA/Dirichlet temporal weighting, and attention/transformer-style sequence ideas, but Exp7 remained the strongest full-period benchmark under the current evaluation.

## Recommended Presentation Framing

The cleanest way to present Exp7 is:

1. The research target is industry-relative revenue outperformance.
2. The final model is a walk-forward, forecast-safe boosted-tree classifier.
3. The model is evaluated one future year at a time.
4. The model has modest whole-sample accuracy but strong top-decile screening precision.
5. The largest weaknesses occur in abnormal macro years, especially 2021-2022.
6. The result suggests SEC financial characteristics and macro conditions contain useful signal, but they do not fully explain revenue outperformance.

## Reproducibility

Run Exp7 with:

```bash
public-mna train-walk-forward-pooled-cv \
  --start-test-year 2012 \
  --end-test-year 2024 \
  --min-train-years 1 \
  --output-dir experiments/experiment_7_walk_forward_pooled_cv_full_history
```

Core implementation files:

```text
src/public_mna/walk_forward_pooled_cv.py
src/public_mna/temporal_experiment.py
src/public_mna/pooled_macro_experiment.py
src/public_mna/model_sequence.py
src/public_mna/ridge_experiment.py
```

Main Exp7 output files:

```text
experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_metrics_by_year.csv
experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_confidence_slices.csv
experiments/experiment_7_walk_forward_pooled_cv_full_history/cv_vs_holdout_metrics.csv
experiments/experiment_7_walk_forward_pooled_cv_full_history/feature_metadata_by_test_year.json
experiments/experiment_7_walk_forward_pooled_cv_full_history/summary.json
```

Large data and experiment files are ignored by Git. The repository stores the code and report; raw data and generated outputs should be shared through the separate export ZIP or local data bundle.
