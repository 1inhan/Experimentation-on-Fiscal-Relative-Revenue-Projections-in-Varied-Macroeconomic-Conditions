# Consultation Report: Public-Data Revenue Growth Prediction Pipeline

Prepared for methodology review and project consultation.

## 1. Executive Summary

This project builds a reproducible Python data pipeline and modeling framework for studying which firm-level financial characteristics and macroeconomic conditions are associated with next-year revenue growth relative to industry peers.

The central target is peer-relative revenue growth:

```text
Target_i,t = RevenueGrowth_i,t - MedianRevenueGrowth_peer-group,t
```

In the current independent-year framing:

```text
features from feature_year = t - 1
predict target in prediction_year = t
```

The primary binary modeling task is:

```text
actual_outperform = target_primary_industry_relative_growth > 0
```

That is, the model predicts whether a company will beat the median revenue growth of its SIC2 industry peer group in the next fiscal year.

The strongest current model is the **full-history walk-forward boosted-tree model**, referred to internally as **Experiment 7**. It should be treated as the frozen benchmark and current final model candidate.

The best framing is not "high-accuracy revenue forecasting." The best framing is:

> A forecast-safe ranking model that identifies a high-confidence top slice of companies more likely to outperform their industry median revenue growth.

Main result:

| Evaluation window | Rows | Accuracy | AUC | Top-10% precision |
|---|---:|---:|---:|---:|
| Exp7, 2016-2024 | 25,249 | 63.36% | 68.71% | 81.66% |
| Exp7, 2021-2024 | 11,862 | 62.20% | 67.18% | 78.60% |

Because the base outperform rate is constructed near 50%, top-decile precision around 80% represents substantial ranking lift. However, all-row accuracy remains modest, and performance drops during distribution-shift years such as 2021-2022.

## 2. Research Objective

The research question is:

> Which company-level financial characteristics and macroeconomic conditions are associated with next-year revenue growth relative to industry peers?

The target is industry-relative rather than raw revenue growth because raw growth differs systematically across industries. The model asks whether a company is positioned to grow faster than comparable public firms in its own industry.

This allows the study to focus on relative outperformance rather than broad economy-wide or industry-wide growth.

## 3. Data Sources

### 3.1 SEC Data

SEC data are used for:

- permanent company identifier: CIK
- company identity
- SIC code
- annual 10-K filing selection
- fiscal year periods
- annual financial statement variables
- filing metadata and accession numbers

Local SEC bulk data were used rather than repeatedly crawling EDGAR. This is both more reproducible and safer from an access-policy standpoint.

### 3.2 FRED Data

FRED macroeconomic data are cleaned into annual features. The current macro feature set includes annual averages, year-end values, and year-over-year changes for series such as:

- real GDP
- CPI / inflation
- unemployment rate
- federal funds rate
- 10-year Treasury yield
- 10-year minus 2-year Treasury spread
- industrial production
- PPI
- recession indicators

The macro data are lagged so the model only uses macro conditions known in the feature year.

## 4. Data Cleaning and Construction

### 4.1 SEC Filing Selection

The SEC bulk Financial Statement Data Sets include many form types. The pipeline filters to U.S. annual public-company observations by selecting annual 10-K filings and excluding filings that do not match the intended U.S. annual-report design.

Key cleaning decisions:

- keep U.S. annual 10-K observations
- exclude quarterly reports such as 10-Q from the annual modeling panel
- exclude foreign-report forms such as 20-F and 6-K for the current U.S.-company thesis scope
- use CIK as the stable company identifier
- treat ticker as non-primary because tickers can change
- select one annual filing per CIK/fiscal year
- calculate one row per company per fiscal year

### 4.2 Independent-Year Dataset

The main modeling dataset is:

```text
data/processed/independent_year_primary_dataset.csv
```

Summary:

| Item | Value |
|---|---:|
| Rows | 37,737 |
| Columns | 103 |
| Prediction years | 2011-2024 |
| Unit | one CIK/company and one fiscal year |

The dataset excludes 2025 as a prediction target because 2026 outcome data are not available, so 2025 features cannot yet be evaluated against 2026 revenue growth.

## 5. Feature Set

### 5.1 SEC Firm Features

Firm-level financial features are lagged by one year. Examples include:

- revenue
- cost of revenue
- gross profit
- operating income
- net income
- income before tax
- income tax expense
- interest expense
- assets
- current assets
- liabilities
- current liabilities
- stockholders' equity
- cash and equivalents
- short-term debt
- long-term debt
- operating cash flow
- capital expenditures
- depreciation and amortization
- R&D expense
- SG&A expense
- share-based compensation
- basic and diluted shares
- basic and diluted EPS

Derived firm metrics include:

- total debt
- net debt
- free cash flow
- log revenue
- log assets
- revenue growth
- asset growth
- share growth
- gross margin
- operating margin
- net margin
- free cash flow margin
- capex intensity
- R&D intensity
- SG&A intensity
- stock-based compensation intensity
- current ratio
- cash-to-assets
- liabilities-to-assets
- equity-to-assets
- debt-to-assets
- debt-to-equity
- net-debt-to-assets
- operating-cash-flow-to-assets
- free-cash-flow-to-assets
- asset turnover
- company-minus-peer prior revenue growth
- financial feature count

### 5.2 Macro Features

Macro features are annualized FRED variables lagged by one year:

- average and year-end macro values
- year-over-year macro changes
- recession months
- recession-any indicator

Examples:

- `macro_real_gdp_yoy_growth_lag1`
- `macro_cpi_yoy_growth_lag1`
- `macro_unemployment_rate_avg_lag1`
- `macro_fed_funds_rate_avg_lag1`
- `macro_ten_year_two_year_spread_avg_lag1`
- `macro_industrial_production_yoy_growth_lag1`
- `macro_ppi_yoy_growth_lag1`
- `macro_recession_any_lag1`

### 5.3 Industry Features

Industry is represented primarily through SIC2 peer groups. SIC2 is used because finer SIC3/SIC4 groups often have too few company-year observations per year for reliable annual sub-experiments.

## 6. Target Definitions

### 6.1 Primary Target

For company `i` in prediction year `t`:

```text
RevenueGrowth_i,t = (Revenue_i,t - Revenue_i,t-1) / Revenue_i,t-1
Target_i,t = RevenueGrowth_i,t - MedianRevenueGrowth_SIC2,t
```

Binary target:

```text
actual_outperform_i,t = 1 if Target_i,t > 0 else 0
```

A positive target means the company grew faster than the median company in the same SIC2 industry group.

### 6.2 Secondary Targets Explored

Secondary target ideas were explored but are not recommended as the main final model:

- robust industry z-score target
- size-adjusted industry-relative target
- three-class target: underperform / near expected / outperform

The primary binary outperform target remained the clearest and most defensible for the main thesis.

## 7. Experimental Design

### 7.1 Avoiding Future Information

The model is designed so that features for prediction year `t` use only data available from `t - 1` or earlier.

Example:

```text
2014 firm metrics + 2014 macro metrics -> predict 2015 industry-relative revenue growth
```

No 2015 financial statement variables are used to predict 2015 outcomes.

### 7.2 Cross-Sectional and Temporal Designs

Several designs were tested:

1. **Within-year cross-sectional CV**
   - Split companies within the same prediction year.
   - Useful for studying cross-sectional relationships.
   - Not the cleanest real-world forecasting setup because validation companies share the same realized target-year environment.

2. **Pooled random CV**
   - Pool company-years and split randomly.
   - Useful for pattern discovery.
   - Temporally optimistic because later years can inform validation on earlier years.

3. **Walk-forward forecasting**
   - Train on prior prediction years only.
   - Test on a future holdout year.
   - Most appropriate for final model evaluation.

The final recommended evaluation is walk-forward.

## 8. Main Model: Full-History Walk-Forward Boosted Tree

The recommended model is the Exp7 walk-forward model:

```text
For each holdout year Y:
    train on all company-year rows with prediction_year < Y
    use SEC firm features + FRED macro features + industry context
    train HistGradientBoostingClassifier
    predict all company-years in Y
```

This model uses all prior history available at the time of prediction and tests only on a future holdout year.

## 9. Main Results

### 9.1 Exp7 Backtest

Full-history Exp7 backtest summary:

| Slice | Years | Tested rows | Selected rows | Correct outperformers | Precision | Base outperform rate | Lift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top 5% | 13 | 37,163 | 1,864 | 1,542 | 82.73% | 50.00% | +32.72 pp |
| Top 10% | 13 | 37,163 | 3,721 | 2,973 | 79.90% | 50.00% | +29.90 pp |
| Top 20% | 13 | 37,163 | 7,436 | 5,468 | 73.53% | 50.00% | +23.53 pp |

For the comparable 2016-2024 window:

| Model | Rows | Accuracy | AUC | Top-10% precision |
|---|---:|---:|---:|---:|
| Exp7 full-history boosted tree | 25,249 | 63.36% | 68.71% | 81.66% |

For the difficult 2021-2024 window:

| Model | Rows | Accuracy | AUC | Top-10% precision |
|---|---:|---:|---:|---:|
| Exp7 full-history boosted tree | 11,862 | 62.20% | 67.18% | 78.60% |

### 9.2 Interpretation

The model is not strong enough to classify every firm accurately. However, it is meaningfully better than random at ranking the most likely outperformers.

Because the target is constructed relative to industry median, the base outperform rate is approximately 50%. A top-decile precision near 80% means the model's highest-ranked companies are much more likely to be true outperformers than a randomly selected company.

## 10. The Drop Problem

The main weakness is a validation-to-future drop, especially during 2021-2022.

For Exp7, the earlier comparison showed:

| Metric | Historical CV | Future holdout | Drop |
|---|---:|---:|---:|
| Accuracy | 64.70% | 62.22% | -2.48 pp |
| AUC | 70.75% | 67.35% | -3.40 pp |
| Outperform precision | 65.19% | 62.56% | -2.63 pp |

Top-10 precision by difficult year:

| Holdout year | Future top-10 precision |
|---:|---:|
| 2021 | 76.39% |
| 2022 | 75.32% |
| 2023 | 84.41% |
| 2024 | 83.39% |

The evidence suggests that the issue is not simply classic overfitting. It appears closer to temporal distribution shift: model relationships learned from prior years do not transfer perfectly when the macro and firm environment changes sharply.

## 11. Experiment Log and Findings

### 11.1 Experiment 1: Within-Year Cross-Sectional Baseline

Purpose:

- model each prediction year as its own cross-sectional sub-experiment
- use firm financials from `t - 1` to predict industry-relative target in `t`

Finding:

- useful as a cross-sectional relationship study
- not the best final forecasting design because training and validation come from the same outcome year

### 11.2 Experiment 4: Pooled Macro Interaction Model

Purpose:

- pool all company-year rows
- include firm features, macro features, industry dummies, and interaction terms
- use repeated CV

Finding:

- strong pattern-discovery model
- optimistic for forecasting because random pooled CV can leak future-year regimes into training

### 11.3 Experiment 5: Temporal Validation

Purpose:

- compare expanding-window and rolling-window temporal models

Finding:

- expanding-window model was close to Exp7
- rolling windows did not clearly outperform full-history training
- using fewer prior years generally reduced training data and did not solve the drop

### 11.4 Experiment 6: Model Zoo

Purpose:

- compare distinct model classes

Models:

- logistic regression
- default HGB
- conservative HGB
- random forest
- extra trees
- MLP neural network

Finding:

- tree-based models outperformed linear and neural baselines
- random forest was helpful in some difficult years, especially 2021-2022
- no single alternative model dominated Exp7 overall

### 11.5 Experiment 7: Walk-Forward Pooled CV

Purpose:

- main forecast-safe model
- train on all prior years and predict a future holdout year

Finding:

- strongest simple final model
- best overall top-decile ranking performance among clean single-model approaches
- current recommended final model

### 11.6 Experiment 8: Same-Company Attention Sequence Model

Purpose:

- test whether modeling the same company's annual history improves prediction

Finding:

- underperformed tree models
- annual sequences are probably too short for attention models to shine
- quarterly data may be more appropriate for future sequence modeling

### 11.7 Experiment 9: One-Year Transfer Firm-Only Baseline

Purpose:

- train on one prediction year and test the next
- remove macro features

Finding:

- weaker than Exp7
- useful as a baseline showing macro + longer historical pool matter

### 11.8 Experiment 10: EMA / Dirichlet Historical Feature Smoothing

Purpose:

- replace current firm metrics with weighted averages of the company's prior five years
- optimize weight vector using Dirichlet-style candidates

Corrected finding:

- best global vector was `[1, 0, 0, 0, 0]`
- current-year firm metrics were better than smoothed multi-year metrics

Interpretation:

- historical smoothing did not improve firm feature representation
- this does not prove history is useless, only that this specific shared smoothing rule did not help

### 11.9 Experiment 11: Transformer / Fourier Sequence Models

Purpose:

- test a real TransformerEncoder sequence model
- optionally add FFT summaries

Finding:

- both transformer and FFT variants underperformed Exp7
- likely limited by short annual sequences and limited sample size per firm

### 11.10 Experiment 12: Recency / Half-Life Weighting

Purpose:

- train Exp7-like models while downweighting older training years
- test whether recent years should matter more

Weighting formula:

```text
weight = 0.5^(age / half_life)
```

Tested candidates:

- unweighted
- 2-year half-life
- 3-year half-life
- 5-year half-life
- 8-year half-life

Finding for 2021-2024:

| Model | Accuracy | AUC | Top-10% precision |
|---|---:|---:|---:|
| Exp7 original | 62.20% | 67.18% | 79.80% |
| Recency-weighted selected | 62.06% | 66.86% | 78.03% |
| Unweighted reference | 62.33% | 67.09% | 78.54% |

Conclusion:

- half-life weighting did not solve the drop
- recent years alone were not reliably more useful

### 11.11 Experiment 13: Clean Macro Ensemble

Purpose:

- ensemble full-history macro model and recency-weighted macro model

Finding:

- did not beat full-history model on top-decile precision
- useful as a robustness check, not a final model

### 11.12 Experiment 14: Diverse Model Ensemble

Purpose:

- ensemble conceptually distinct model classes

Components:

- full-history boosted tree
- conservative boosted tree
- random forest
- extra trees
- linear logistic
- neural network

Finding:

| Model | Accuracy | AUC | Top-10% precision |
|---|---:|---:|---:|
| Full-history boosted tree | 63.36% | 68.71% | 81.66% |
| Logistic stacker ensemble | 63.47% | 69.15% | 82.53% |

Interpretation:

- diverse ensembling modestly improved top-decile precision over 2016-2024
- the gain was not large enough to fully solve 2021-2022 distribution shift

### 11.13 Experiment 15: Regime-Dynamic Ensemble

Purpose:

- weight prior years by macro similarity to the holdout year
- test whether regime-aware model selection helps

Finding:

| Model | AUC | Top-10% precision |
|---|---:|---:|
| Full-history boosted tree | 68.71% | 81.66% |
| Dynamic similarity logistic stacker | 69.15% | 82.50% |

Year-specific finding:

| Year | Full-history | Dynamic similarity | Regime-gated | Dynamic stacker |
|---:|---:|---:|---:|---:|
| 2021 | 76.39% | 81.60% | 81.25% | 77.78% |
| 2022 | 75.32% | 75.32% | 75.32% | 78.80% |
| 2023 | 84.41% | 82.37% | 82.03% | 84.07% |
| 2024 | 83.39% | 79.58% | 79.24% | 81.66% |

Interpretation:

- helped the bad years in some variants
- gave up performance in normal/recovery years
- theoretically defensible but not uniformly dominant

### 11.14 Experiment 16: Top-Decile Specialist and Two-Stage Reranker

Purpose:

- optimize the model for top-decile selection rather than all-row classification
- test a two-stage process: candidate filter, then rerank

Finding:

| Model | AUC | Top-10% precision |
|---|---:|---:|
| Full-history boosted tree | 68.71% | 81.66% |
| Top-decile weighted stacker | 69.07% | 82.26% |

For 2021-2024:

| Model | Top-10% precision |
|---|---:|
| Full-history boosted tree | 78.60% |
| Random forest | 79.19% |
| Best two-stage reranker | 79.28% |

Interpretation:

- two-stage methods slightly improved the difficult recent slice
- not enough to dominate across all years

### 11.15 Experiment 17: Stability-Penalized Ensemble

Purpose:

- implement a stability penalty proposed during project review
- choose ensemble weights based on prior top-decile precision while penalizing year-to-year instability and worst-year collapses

Objective:

```text
score =
mean prior top-10 precision
- stability_penalty * std(prior yearly top-10 precision)
- worst_year_penalty * (mean - worst prior year)
```

Finding:

| Model | Accuracy | AUC | Top-5% precision | Top-10% precision | Top-20% precision |
|---|---:|---:|---:|---:|---:|
| Exp7 actual holdout | 63.36% | 68.71% | 85.35% | 81.66% | 74.73% |
| Stability-penalized | 63.22% | 68.66% | 85.59% | 80.87% | 74.69% |

Interpretation:

- stability penalty improved top-5% precision slightly
- it did not improve the main top-10% metric
- the result suggests that prior forecast collapses alone were not enough to predict the next collapse

### 11.16 Experiment 18: Regularized Exp7 Copy

Purpose:

- test whether the drop is caused by under-regularized HGB overfitting
- keep Exp7 frozen and train separate regularized copies

Finding for 2021-2024:

| Model | Accuracy | AUC | Top-10% precision |
|---|---:|---:|---:|
| Exp7-like copy | 61.79% | 66.92% | 77.42% |
| Moderately regularized | 62.43% | 66.96% | 76.83% |
| Strongly regularized | 61.88% | 66.34% | 75.65% |

Interpretation:

- regularization modestly improved accuracy/AUC
- regularization hurt top-decile precision
- the drop is not simply classic overfitting

## 12. Why the Drop Is Hard to Fix

Several attempted fixes improved some years but hurt others. The evidence suggests a tradeoff:

- Exp7 is sharp and usually ranks top firms well.
- More regularized models are smoother but lose top-decile sharpness.
- Random forest helped in 2021-2022 but was worse in many earlier and later years.
- Regime-aware approaches helped some shock years but did not consistently dominate.

The key audit finding:

| Year | Exp7/full-history | Random forest |
|---:|---:|---:|
| 2016 | 86.59% | 84.42% |
| 2017 | 86.19% | 84.33% |
| 2018 | 82.08% | 80.00% |
| 2019 | 87.18% | 86.45% |
| 2020 | 84.81% | 84.10% |
| 2021 | 76.39% | 79.17% |
| 2022 | 75.32% | 76.27% |
| 2023 | 84.41% | 81.69% |
| 2024 | 83.39% | 83.04% |

Before 2021, Exp7 looked consistently stronger. A forecast-safe selector using only prior results would rationally select Exp7. Random forest became more useful exactly during the shift years. That is why simple penalty or model-selection rules struggle.

## 13. Recommended Final Methodology

For thesis submission, use:

### Main model

```text
Exp7 full-history walk-forward HistGradientBoostingClassifier
```

### Primary evaluation metrics

- AUC
- accuracy
- top-5% precision
- top-10% precision
- top-20% precision
- year-by-year top-decile precision

### Main reported claim

> The model is most useful as a ranking tool for screening likely industry-relative outperformers. It produces substantial lift in the highest-confidence slices, but all-row classification accuracy remains moderate.

### Robustness checks

Report the following as robustness and hypothesis tests:

- diverse model ensemble
- regime-dynamic ensemble
- top-decile/two-stage reranker
- stability-penalized ensemble
- regularized HGB copies
- EMA/Dirichlet smoothing
- attention/transformer sequence models

The report should emphasize that these were tested and mostly did not displace Exp7 as the clean final model.

## 14. Hypotheticals and Future Work

### 14.1 Macro-Regime Triggering

The most promising future direction is an explicit macro trigger:

```text
if inflation/rate/GDP/unemployment shock is extreme:
    shift weight toward a more robust tree ensemble
else:
    use full-history boosted tree
```

This differs from simple recency weighting because it reacts to the current macro environment rather than assuming recent years are always more relevant.

### 14.2 Quarterly Data

Annual sequences are short. A transformer or temporal model may be more appropriate with quarterly data because each firm would have a longer sequence.

Potential future design:

```text
past 8-20 quarters of firm financials + macro variables -> next annual or next-four-quarter industry-relative revenue growth
```

### 14.3 Text and Event Data

Revenue growth is affected by product launches, management decisions, acquisitions, litigation, supply-chain changes, and market events. These are not fully captured by financial statement variables.

Future additions:

- 10-K MD&A text embeddings
- earnings-call transcripts
- acquisition announcements
- segment-level revenue
- product/news event data

### 14.4 Calibration

The model is useful for ranking, but predicted probabilities should not be interpreted as perfectly calibrated probabilities without additional calibration analysis.

Possible future work:

- isotonic calibration by macro regime
- Platt scaling by year
- calibration curves by SIC2 industry

## 15. Consultation Questions

Useful questions for an advisor or consultant:

1. Is the primary target definition appropriate for the research question?
2. Should the final thesis prioritize ranking precision over all-row accuracy?
3. Is SIC2 the right peer group level, or should industries be grouped differently?
4. Should macro features enter as direct predictors, interaction terms, or regime gates?
5. Is it acceptable to present Exp7 as the final model while reporting failed robustness experiments?
6. Would quarterly data materially improve the feasibility of sequence models?
7. Should probability calibration be added before final presentation?

## 16. Reproducibility Notes

The project is controlled through the `public-mna` CLI. Key commands:

```bash
PYTHONPATH=src python -m pytest
```

```bash
public-mna build-independent-year
```

```bash
public-mna train-walk-forward-pooled-cv \
  --start-test-year 2012 \
  --end-test-year 2024 \
  --min-train-years 1 \
  --output-dir experiments/experiment_7_walk_forward_pooled_cv_full_history
```

```bash
public-mna train-diverse-model-ensemble
public-mna train-regime-dynamic-ensemble
public-mna train-top-decile-two-stage-ensemble
public-mna train-stability-penalized-ensemble
public-mna train-hgb-regularization-grid
```

Large data and generated experiment outputs are ignored by Git. For public GitHub publication, release code and documentation in the repository and share large datasets separately if necessary.

## 17. Final Recommendation

Use Exp7 as the final model.

Report ensemble and regularization experiments as robustness checks, not as replacements.

The defensible thesis conclusion is:

> Public SEC financial statement features and FRED macroeconomic variables provide meaningful but incomplete signal for predicting next-year industry-relative revenue outperformance. The signal is strongest in top-ranked firms and weakest during macro regime shifts, suggesting that the model is best interpreted as a screening/ranking tool rather than a precise company-level revenue forecaster.
