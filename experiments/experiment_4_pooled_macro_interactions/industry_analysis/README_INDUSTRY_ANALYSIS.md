# Experiment 4 Industry Analysis

This report uses collapsed HistGradientBoostingClassifier predictions: each company-year is counted once after averaging predicted probabilities across repeated CV runs.

## Headline

- Industries analyzed: 38 SIC2 groups.

- Strong coverage groups: 9 groups.

- Moderate coverage groups: 8 groups.

- Thin coverage groups: 21 groups.


## Most Predictable Strong-Coverage Industries

|   sic2_code | sic2_name                          |   company_years |   unique_ciks |   auc |   accuracy |   top10_precision |
|------------:|:-----------------------------------|----------------:|--------------:|------:|-----------:|------------------:|
|          67 | Holding/investment offices         |        2589.000 |       420.000 | 0.803 |      0.720 |             0.927 |
|          73 | Business services/software         |        5739.000 |      1173.000 | 0.787 |      0.715 |             0.925 |
|          63 | Insurance carriers                 |        1431.000 |       170.000 | 0.705 |      0.640 |             0.833 |
|          13 | Oil and gas extraction             |        1601.000 |       336.000 | 0.695 |      0.643 |             0.795 |
|          38 | Instruments/medical/optical goods  |        2798.000 |       472.000 | 0.692 |      0.642 |             0.761 |
|          28 | Chemicals and allied products      |        4726.000 |       915.000 | 0.674 |      0.620 |             0.797 |
|          35 | Industrial machinery and equipment |        1795.000 |       284.000 | 0.666 |      0.617 |             0.778 |
|          49 | Electric/gas/sanitary services     |        1549.000 |       245.000 | 0.658 |      0.598 |             0.845 |
|          36 | Electronic/electrical equipment    |        2848.000 |       461.000 | 0.644 |      0.597 |             0.737 |


## Least Predictable Covered Industries

|   sic2_code | sic2_name                                |   company_years |   unique_ciks | coverage_tier     |   auc |   accuracy |   top10_precision |
|------------:|:-----------------------------------------|----------------:|--------------:|:------------------|------:|-----------:|------------------:|
|          62 | Security and commodity brokers           |         946.000 |       152.000 | moderate coverage | 0.612 |      0.579 |             0.632 |
|          50 | Wholesale durable goods                  |         717.000 |       120.000 | moderate coverage | 0.639 |      0.597 |             0.708 |
|          36 | Electronic/electrical equipment          |        2848.000 |       461.000 | strong coverage   | 0.644 |      0.597 |             0.737 |
|          49 | Electric/gas/sanitary services           |        1549.000 |       245.000 | strong coverage   | 0.658 |      0.598 |             0.845 |
|          35 | Industrial machinery and equipment       |        1795.000 |       284.000 | strong coverage   | 0.666 |      0.617 |             0.778 |
|          37 | Transportation equipment                 |         971.000 |       170.000 | moderate coverage | 0.674 |      0.631 |             0.806 |
|          28 | Chemicals and allied products            |        4726.000 |       915.000 | strong coverage   | 0.674 |      0.620 |             0.797 |
|          87 | Engineering/accounting/research services |         722.000 |       146.000 | moderate coverage | 0.677 |      0.622 |             0.822 |
|          38 | Instruments/medical/optical goods        |        2798.000 |       472.000 | strong coverage   | 0.692 |      0.642 |             0.761 |
|          13 | Oil and gas extraction                   |        1601.000 |       336.000 | strong coverage   | 0.695 |      0.643 |             0.795 |


## Largest Macro-Regime Predictability Shifts

|   sic2_code | sic2_name                          | regime                      |   company_years_regime0 |   company_years_regime1 |   auc_regime0 |   auc_regime1 |   auc_shift_regime1_minus_0 |
|------------:|:-----------------------------------|:----------------------------|------------------------:|------------------------:|--------------:|--------------:|----------------------------:|
|          55 | SIC2 55                            | regime_weak_gdp             |                     133 |                     109 |         0.634 |         0.790 |                       0.156 |
|          30 | Rubber and plastics products       | regime_high_inflation       |                     185 |                     112 |         0.627 |         0.776 |                       0.149 |
|          13 | Oil and gas extraction             | regime_recession_year       |                    1496 |                     105 |         0.698 |         0.567 |                      -0.131 |
|          55 | SIC2 55                            | regime_high_inflation       |                     131 |                     111 |         0.758 |         0.637 |                      -0.120 |
|          56 | Apparel/accessory stores           | regime_high_inflation       |                     188 |                     153 |         0.766 |         0.652 |                      -0.115 |
|          35 | Industrial machinery and equipment | regime_recession_year       |                    1673 |                     122 |         0.670 |         0.566 |                      -0.104 |
|          70 | Hotels and lodging                 | regime_weak_gdp             |                     181 |                     155 |         0.742 |         0.640 |                      -0.102 |
|          58 | Eating and drinking places         | regime_high_inflation       |                     368 |                     268 |         0.831 |         0.732 |                      -0.100 |
|          49 | Electric/gas/sanitary services     | regime_recession_year       |                    1434 |                     115 |         0.661 |         0.563 |                      -0.097 |
|          13 | Oil and gas extraction             | regime_inverted_yield_curve |                    1408 |                     193 |         0.680 |         0.775 |                       0.095 |


## Interpretation

Higher AUC means the model is better at ranking future industry outperformers above underperformers inside that SIC2 group. Top-10 precision means: among the model-selected top 10% highest-probability companies in that industry, the share that actually beat their SIC2 median.

Industries with high AUC and high top-10 precision are the best candidates for presentation claims. Industries with low coverage or volatile yearly AUC should be described as exploratory only.
