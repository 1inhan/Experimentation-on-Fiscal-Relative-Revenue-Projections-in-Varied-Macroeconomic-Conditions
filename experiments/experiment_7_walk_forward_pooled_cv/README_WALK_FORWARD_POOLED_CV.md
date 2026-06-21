# Experiment 7: Walk-Forward Pooled CV + Future Holdout

For each holdout year, the historical pool contains all company-year rows before the holdout year. Within that historical pool, rows are treated as independent company-year observations and split using pooled repeated 5-fold CV with 3 repetitions. Then the model is refit on the full historical pool and tested on the next year.

## Design

Example for 2021: historical pool = 2011-2020; inner validation = pooled repeated CV inside 2011-2020; final holdout = 2021. Then repeat for 2022, 2023, and 2024.

## Main Result

|   walk_forward_test_year |   cv_mean_accuracy |   holdout_accuracy |   cv_mean_auc |   holdout_auc |   holdout_minus_cv_auc |
|-------------------------:|-------------------:|-------------------:|--------------:|--------------:|-----------------------:|
|                 2021.000 |              0.649 |              0.597 |         0.710 |         0.644 |                 -0.066 |
|                 2022.000 |              0.647 |              0.609 |         0.708 |         0.666 |                 -0.042 |
|                 2023.000 |              0.646 |              0.634 |         0.706 |         0.684 |                 -0.023 |
|                 2024.000 |              0.646 |              0.649 |         0.706 |         0.701 |                 -0.005 |


## Top 10% Ranking Transfer

|   walk_forward_test_year |   cv_actual_outperform_rate |   holdout_actual_outperform_rate |   holdout_minus_cv_actual_outperform_rate |
|-------------------------:|----------------------------:|---------------------------------:|------------------------------------------:|
|                 2021.000 |                       0.848 |                            0.764 |                                    -0.084 |
|                 2022.000 |                       0.839 |                            0.753 |                                    -0.086 |
|                 2023.000 |                       0.836 |                            0.844 |                                     0.008 |
|                 2024.000 |                       0.836 |                            0.834 |                                    -0.002 |


## Interpretation

Historical pooled CV was optimistic on average: holdout AUC was about 0.034 lower than CV AUC. The optimism was largest for 2021 and 2022, then much smaller for 2023 and almost gone by 2024. This supports the hypothesis that pooled CV can be defensible for pattern discovery, but it should be checked against future-year holdouts because macro shocks can break transfer.

The top-10% ranking result is more encouraging: CV expected roughly 84% top-decile precision, holdout achieved about 76% in 2021-2022 but recovered to about 84% in 2023-2024.

## Useful Charts

- `walk_forward_cv_vs_holdout_auc.png`

- `walk_forward_holdout_minus_cv_deltas.png`

- `walk_forward_cv_vs_holdout_top10_precision.png`
