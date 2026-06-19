# Experiment 5: Temporal Validation

This experiment trains only on past prediction years and tests on a later prediction year. It is a harder and more deployment-like validation than pooled CV.

## Designs

- Expanding window: train on all available prior years, test on next year.

- Rolling 3-year window: train only on the prior 3 years, test on next year.

- Rolling 5-year window: train only on the prior 5 years, test on next year.

Macro-regime thresholds are calculated from the training years only, then applied to the test year.

## HGB Results

| method           |   unique_company_years |   accuracy |   auc |   precision_outperform |   recall_outperform |
|:-----------------|-----------------------:|-----------:|------:|-----------------------:|--------------------:|
| expanding_window |                  31306 |      0.635 | 0.690 |                  0.637 |               0.630 |
| rolling_3yr      |                  31306 |      0.632 | 0.681 |                  0.631 |               0.637 |
| rolling_5yr      |                  25249 |      0.627 | 0.681 |                  0.632 |               0.609 |


## Interpretation

Expanding-window performs best, suggesting that more historical data helps more than using only recent years. The short rolling windows do not adapt enough to overcome their smaller training sample.

The temporal AUC is below the pooled Experiment 4 AUC, which is expected: temporal validation removes the benefit of training on observations from the same future macro era. The 2021-2022 period is the clearest performance stress test.

## Suggested Presentation Claim

The model retains predictive signal in true forward-looking validation, but performance falls relative to pooled CV. This means the pooled results are useful for pattern discovery, while temporal validation is a more honest proxy for future-year deployment.

## Useful Charts

- `temporal_method_metrics_hgb.png`

- `temporal_auc_by_year_hgb.png`

- `temporal_confidence_slices_hgb.png`

- `pooled_vs_temporal_hgb.png`
