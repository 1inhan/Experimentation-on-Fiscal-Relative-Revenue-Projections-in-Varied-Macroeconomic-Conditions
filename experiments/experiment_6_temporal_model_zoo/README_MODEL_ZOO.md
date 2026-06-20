# Experiment 6: Temporal Model Zoo

This experiment benchmarks alternate sklearn model families under the same forward-looking expanding-window validation used in Experiment 5.

## Models tested

- Logistic regression baseline

- HistGradientBoosting default

- HistGradientBoosting conservative regularized variant

- Random Forest

- Extra Trees

- MLP neural network

- Average probability ensemble

## Results

| model                        |   accuracy |   auc |   precision_outperform |   recall_outperform |
|:-----------------------------|-----------:|------:|-----------------------:|--------------------:|
| hgb_conservative             |      0.636 | 0.692 |                  0.636 |               0.639 |
| hgb_default                  |      0.637 | 0.690 |                  0.638 |               0.633 |
| random_forest                |      0.635 | 0.690 |                  0.633 |               0.641 |
| average_probability_ensemble |      0.631 | 0.686 |                  0.635 |               0.617 |
| extra_trees                  |      0.624 | 0.672 |                  0.622 |               0.634 |
| mlp_neural_net               |      0.589 | 0.621 |                  0.606 |               0.508 |
| logistic_l2                  |      0.548 | 0.565 |                  0.546 |               0.571 |


## Interpretation

The best temporal AUC comes from the conservative HGB variant, but the gain over the previous HGB model is small. Random Forest is very close by AUC and has the strongest top-10 precision. The neural network performs much worse, which argues against jumping to transformer-style models unless we redesign the dataset into longer firm sequences or add much richer time-series inputs.

## Suggested next step

Use conservative HGB as the temporal main model and Random Forest as a ranking-oriented robustness check. A heavier external library such as XGBoost/LightGBM/CatBoost could be tested later, but the current evidence suggests model family is not the main bottleneck.
