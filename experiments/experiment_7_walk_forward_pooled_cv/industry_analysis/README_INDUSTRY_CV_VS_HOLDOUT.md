# Experiment 7 Industry CV-vs-Holdout Analysis

This analysis compares historical pooled CV estimates against true next-year holdout performance by SIC2 industry. Holdout years are 2021-2024.

## Strong holdout coverage industries: largest negative transfer gaps

|   sic2_code | sic2_name                          |   holdout_observations |   cv_auc |   holdout_auc |   holdout_minus_cv_auc |   cv_top10_precision |   holdout_top10_precision |
|------------:|:-----------------------------------|-----------------------:|---------:|--------------:|-----------------------:|---------------------:|--------------------------:|
|          49 | Electric/gas/sanitary services     |                456.000 |    0.652 |         0.577 |                 -0.075 |                0.841 |                     0.739 |
|          63 | Insurance carriers                 |                400.000 |    0.709 |         0.656 |                 -0.053 |                0.847 |                     0.775 |
|          35 | Industrial machinery and equipment |                498.000 |    0.663 |         0.611 |                 -0.052 |                0.789 |                     0.740 |
|          38 | Instruments/medical/optical goods  |                890.000 |    0.692 |         0.643 |                 -0.049 |                0.764 |                     0.697 |
|          67 | Holding/investment offices         |                813.000 |    0.809 |         0.765 |                 -0.044 |                0.934 |                     0.915 |
|          28 | Chemicals and allied products      |               1687.000 |    0.674 |         0.644 |                 -0.030 |                0.783 |                     0.740 |
|          73 | Business services/software         |               1872.000 |    0.779 |         0.758 |                 -0.022 |                0.916 |                     0.878 |
|          36 | Electronic/electrical equipment    |                796.000 |    0.642 |         0.628 |                 -0.014 |                0.736 |                     0.750 |


## Strong holdout coverage industries: best transfer

|   sic2_code | sic2_name                          |   holdout_observations |   cv_auc |   holdout_auc |   holdout_minus_cv_auc |   cv_top10_precision |   holdout_top10_precision |
|------------:|:-----------------------------------|-----------------------:|---------:|--------------:|-----------------------:|---------------------:|--------------------------:|
|          36 | Electronic/electrical equipment    |                796.000 |    0.642 |         0.628 |                 -0.014 |                0.736 |                     0.750 |
|          73 | Business services/software         |               1872.000 |    0.779 |         0.758 |                 -0.022 |                0.916 |                     0.878 |
|          28 | Chemicals and allied products      |               1687.000 |    0.674 |         0.644 |                 -0.030 |                0.783 |                     0.740 |
|          67 | Holding/investment offices         |                813.000 |    0.809 |         0.765 |                 -0.044 |                0.934 |                     0.915 |
|          38 | Instruments/medical/optical goods  |                890.000 |    0.692 |         0.643 |                 -0.049 |                0.764 |                     0.697 |
|          35 | Industrial machinery and equipment |                498.000 |    0.663 |         0.611 |                 -0.052 |                0.789 |                     0.740 |
|          63 | Insurance carriers                 |                400.000 |    0.709 |         0.656 |                 -0.053 |                0.847 |                     0.775 |
|          49 | Electric/gas/sanitary services     |                456.000 |    0.652 |         0.577 |                 -0.075 |                0.841 |                     0.739 |


## Interpretation

A negative gap means historical pooled CV overestimated next-year holdout performance for that industry. A gap near zero means the historical CV estimate transferred well. Positive gaps mean holdout did better than CV expected. Use stronger claims only for industries with at least 400 holdout observations across 2021-2024, and treat thinner industries as exploratory.
