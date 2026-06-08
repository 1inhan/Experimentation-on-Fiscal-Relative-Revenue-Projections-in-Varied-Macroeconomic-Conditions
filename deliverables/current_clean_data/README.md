# Current Clean Data Package

This folder contains the current cleaned thesis datasets and reports. Raw SEC ZIPs and raw FRED files are not included.

Recommended modeling file:

```text
model_dataset_with_macro_quality_filtered.csv.gz
```

It is compressed to stay under GitHub's normal file-size limits. Decompress with:

```bash
gunzip -k model_dataset_with_macro_quality_filtered.csv.gz
```

Included datasets:

```text
annual_us_company_panel.csv.gz
annual_us_model_ready_base.csv.gz
model_dataset_with_macro.csv.gz
model_dataset_with_macro_quality_filtered.csv.gz
fred_annual_macro_features.csv
data_dictionary.csv
```

Included reports:

```text
annual_panel_validation_report.json
fred_macro_validation_report.json
model_dataset_with_macro_report.json
quality_summary.json
quality_filter_report.json
quality_filter_exclusions.csv
```

Current best clean modeling candidate:

```text
Rows: 32,043
Columns: 154
Years: 2011-2023
Identifier: CIK
Target: target_peer_relative_next_year_revenue_growth
```

No train/test split has been created yet.
