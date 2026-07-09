# Experiment 23: Macro-Regime Aware Ensemble (MRAE)

## Objective

Experiment 23 reframes the final model as a custom forecast-safe ensemble architecture rather than a single predefined classifier. The goal is to predict whether a company will outperform its SIC2 industry peers in next-year revenue growth.

The binary target is:

```text
outperform_i,t+1 = 1 if revenue_growth_i,t+1 - median_revenue_growth_sic2,t+1 > 0
```

## Architecture

MRAE combines heterogeneous base learners and a macro-regime-aware meta layer. Each component is trained only using information available before the forecast year.

```mermaid
flowchart TD
    A["Company-year input: SEC firm metrics + FRED macro variables"] --> B["Feature construction"]
    B --> B1["Firm financial ratios"]
    B --> B2["Macro variables"]
    B --> B3["SIC2 indicators"]
    B --> B4["Firm x macro interactions"]
    B --> B5["Industry x macro-regime interactions"]

    B1 --> C1["Base learner 1: full-history boosted tree"]
    B2 --> C1
    B3 --> C1
    B4 --> C1
    B5 --> C1

    B --> C2["Base learner 2: conservative boosted tree"]
    B --> C3["Base learner 3: random forest"]
    B --> C4["Base learner 4: extra trees"]
    B --> C5["Base learner 5: L2 logistic classifier"]
    B --> C6["Base learner 6: neural-network tabular classifier"]

    C1 --> D["Base prediction vector"]
    C2 --> D
    C3 --> D
    C4 --> D
    C5 --> D
    C6 --> D

    B2 --> E["Macro-regime similarity layer"]
    E --> F["Weight prior forecast years by similarity to target year"]

    D --> G["Forecast-safe logistic stacker"]
    F --> G
    G --> H["Final probability of industry-relative outperformance"]
    H --> I["Rank companies by predicted probability"]
    I --> J["Evaluate top-10% most confident predicted outperformers"]
```

## Forecast-Safe Training

For each test year `Y`:

1. Base learners generate predictions for all prior forecast years and the target year.
2. The meta learner trains only on years before `Y`.
3. Prior years are weighted by macro similarity to year `Y`.
4. The meta learner predicts year `Y`.
5. Performance is evaluated on the future holdout year.

This avoids future leakage because the stacker never uses outcomes from the test year when learning ensemble weights.

## Why This Is More Than HGB

HGB is only one branch. The final architecture uses:

- nonlinear boosted-tree learning,
- conservative boosted-tree learning,
- bagged tree diversity through random forest and extra trees,
- linear L2 logistic structure,
- neural-network tabular structure,
- macro-similarity weighting,
- forecast-safe stacked ensembling,
- top-decile ranking evaluation.

The architecture is designed to reduce dependence on a single model family and adapt ensemble weights under changing macroeconomic regimes.

## Main Results

### Overall Top-10 Precision, 2016-2024

| Model | Top-10 Precision |
|---|---:|
| MRAE dynamic similarity logistic stacker | 82.83% |
| Full-history boosted tree | 82.83% |
| Exp7 HGB baseline | 82.79% |
| Dynamic top-10 weighted ensemble | 81.80% |
| Regime-gated nearest-year ensemble | 81.68% |
| Conservative boosted tree | 81.48% |

### Top-10 Precision, 2021-2024

| Model | Top-10 Precision |
|---|---:|
| MRAE dynamic similarity logistic stacker | 80.51% |
| Full-history boosted tree | 79.83% |
| Exp7 HGB baseline | 79.80% |
| Dynamic top-10 weighted ensemble | 79.58% |
| Regime-gated nearest-year ensemble | 79.41% |
| Conservative boosted tree | 78.73% |

### MRAE vs Exp7 By Year

| Year | Exp7 Top-10 | MRAE Top-10 | Difference |
|---:|---:|---:|---:|
| 2016 | 86.59% | 85.87% | -0.72 pp |
| 2017 | 86.19% | 85.02% | -1.18 pp |
| 2018 | 82.08% | 81.59% | -0.49 pp |
| 2019 | 87.18% | 86.03% | -1.15 pp |
| 2020 | 84.81% | 85.51% | +0.71 pp |
| 2021 | 76.39% | 77.78% | +1.39 pp |
| 2022 | 75.32% | 78.73% | +3.41 pp |
| 2023 | 84.41% | 84.01% | -0.39 pp |
| 2024 | 83.39% | 81.60% | -1.79 pp |

## Interpretation

MRAE is most useful in the macro-unstable period. It improves the difficult 2021 and 2022 forecast years, especially 2022. It does not dominate Exp7 in every year, so the best interpretation is not that MRAE universally replaces Exp7, but that the macro-regime-aware architecture provides a more defensible final model design and improves performance during the key regime-shift years.

## Output Files

- `experiments/experiment_23_macro_regime_aware_architecture/mrae_overall_comparison_2016_2024.csv`
- `experiments/experiment_23_macro_regime_aware_architecture/mrae_overall_comparison_2021_2024.csv`
- `experiments/experiment_23_macro_regime_aware_architecture/mrae_vs_exp7_by_year.csv`
- `experiments/experiment_23_macro_regime_aware_architecture/mrae_candidate_models_by_year.csv`
