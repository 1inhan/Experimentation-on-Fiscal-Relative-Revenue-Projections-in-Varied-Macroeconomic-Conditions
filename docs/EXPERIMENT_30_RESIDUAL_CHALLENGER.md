# Experiment 30 Residual-Corrected Challenger

## Purpose

This experiment tests whether any architecture meaningfully improves on the raw Exp7 histogram gradient boosting model under the same forecast-safe, year-wise holdout evaluation.

The challenger is a residual-correction layer trained on prior forecast-year errors from Exp7. It does not retrain on or inspect the future holdout year.

## Architecture

The model has two layers:

```text
Layer 1:
  Exp7 raw HGB model predicts probability of industry-relative outperformance.

Layer 2:
  Residual corrector learns historical forecast errors:
    residual = actual_outperform - Exp7 predicted_probability_outperform

  Residual models are trained only on prior holdout years.
  Corrections are gated by macro-regime distance.

Final probability:
  corrected_probability = Exp7_probability + gated_residual_correction
```

The best challenger was:

```text
regime_residual_corrector_residual_hgb
```

This uses a second histogram gradient boosting regressor to predict Exp7 residuals from base probability, confidence, selected firm features, and macro-distance features.

## Forecast-Safe Design

For each prediction year `Y`:

1. Exp7 already has a future holdout prediction for year `Y`.
2. The residual layer trains only on Exp7 errors from years `< Y`.
3. The residual layer predicts a correction for year `Y`.
4. The corrected probability is evaluated on year `Y`.

The future holdout year is not used to fit the correction.

## Result

Year-wise top-decile precision:

| Model | Years | Correct top-10 calls | Top-10 n | Top-10 precision |
|---|---:|---:|---:|---:|
| Exp7 raw HGB | 2016-2024 | 2,093 | 2,528 | 82.79% |
| Exp30 residual-corrected HGB | 2016-2024 | 2,104 | 2,528 | 83.23% |
| Exp7 raw HGB | 2021-2024 | 948 | 1,188 | 79.80% |
| Exp30 residual-corrected HGB | 2021-2024 | 954 | 1,188 | 80.30% |

The improvement is modest but real under the same scoring definition:

```text
2016-2024: +11 correct top-decile selections, +0.44 percentage points
2021-2024: +6 correct top-decile selections, +0.51 percentage points
```

## Year-by-Year Comparison

| Year | Exp7 raw HGB | Exp30 residual HGB | Difference |
|---:|---:|---:|---:|
| 2016 | 86.59% | 86.96% | +0.36 pp |
| 2017 | 86.19% | 86.94% | +0.75 pp |
| 2018 | 82.08% | 82.50% | +0.42 pp |
| 2019 | 87.18% | 87.18% | +0.00 pp |
| 2020 | 84.81% | 85.16% | +0.35 pp |
| 2021 | 76.39% | 76.74% | +0.35 pp |
| 2022 | 75.32% | 78.80% | +3.48 pp |
| 2023 | 84.41% | 81.69% | -2.71 pp |
| 2024 | 83.39% | 84.08% | +0.69 pp |

## Interpretation

The residual layer improves the model mainly by correcting known failure patterns from previous forecast years. The largest benefit appears in 2022, which was one of the difficult post-COVID macro-regime years.

The main weakness is 2023, where the residual layer overcorrects and loses performance relative to raw Exp7. This suggests the residual correction is useful but not universally reliable.

## Consultation Takeaway

This is the first clean architecture that beats raw Exp7 HGB on the same year-wise top-decile protocol.

However, the gain is incremental rather than transformational. The honest presentation is:

> A forecast-safe residual-correction layer improves the top-decile screening precision from 82.79% to 83.23% over 2016-2024, and from 79.80% to 80.30% over 2021-2024. This suggests that modeling prior forecast errors adds useful signal beyond the raw boosted-tree model, especially in difficult macro-regime years, but it does not eliminate the broader unpredictability of firm-level revenue outperformance.

## Output Files

```text
experiments/experiment_30_residual_corrector_2016_2024/ensemble_predictions.csv
experiments/experiment_30_residual_corrector_2016_2024/metrics_by_model.csv
experiments/experiment_30_residual_corrector_2016_2024/metrics_by_year.csv
experiments/experiment_30_residual_corrector_2016_2024/confidence_slices.csv
experiments/experiment_30_residual_corrector_2016_2024/confidence_slices_by_year.csv
experiments/experiment_30_residual_corrector_2016_2024/residual_corrector_diagnostics.csv
```
