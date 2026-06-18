# Presentation Findings: Experiment 1 to Experiment 4

## Are we done with Experiment 1?

Yes. Experiment 1 should be treated as the clean baseline: using lagged firm and macro variables in the independent-year design, the HGB model reaches about 62.4% accuracy and 0.673 AUC. That establishes that SEC/FRED variables contain some signal, but not enough to cleanly classify every company.

## What Experiment 4 adds

Experiment 4 pools the company-years and adds SIC2 indicators, macro-regime indicators, firm-by-macro interactions, and SIC2-by-regime interactions. HGB improves to about 64.6% accuracy and 0.706 AUC. The gain supports the claim that macro context and industry context matter for how firm financial characteristics relate to peer outperformance.

## Best presentation claims

- The model is most useful as a ranking tool, not a precise all-company classifier.

- SIC67 and SIC73 are the strongest industries: high AUC, large sample size, and top-10 precision above 92%.

- Some industries benefit more from macro/industry interactions than others, which is evidence for heterogeneous macro sensitivity.

- Recession-year and high-inflation regimes often reduce predictability in cyclical or rate-sensitive industries, but the effect is not uniform.

## Good visuals to use

1. `exp1_vs_exp4_hgb_metrics.png`: shows why Experiment 4 is worth adding.

2. `industry_predictability_vs_coverage.png`: shows which industry findings are both strong and backed by enough data.

3. `industry_auc_delta_exp4_minus_exp1.png`: shows where macro/industry interactions changed predictability most.

4. `industry_macro_sensitivity_heatmap.png`: shows how predictability shifts across macro regimes.

## Caution

Do not claim the model proves macro conditions cause firms to outperform. The correct claim is associational: firm financial characteristics have different predictive usefulness across industries and macro regimes.
