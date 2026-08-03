from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .config import Settings
from .attention_sequence_experiment import AttentionSequenceConfig, run_attention_sequence_experiment
from .category_balanced_training import CategoryBalancedTrainingConfig, run_category_balanced_training
from .confidence_experiment import ConfidenceExperimentConfig, run_confidence_experiment
from .cv_design import SplitConfig, build_cv_splits
from .db import Database
from .distribution_shift_diagnostics import DistributionShiftDiagnosticsConfig, run_distribution_shift_diagnostics
from .diverse_model_ensemble import DiverseModelEnsembleConfig, run_diverse_model_ensemble
from .drift_aware_forecast import DriftAwareForecastConfig, run_drift_aware_forecast
from .ema_dirichlet_experiment import EmaDirichletConfig, run_ema_dirichlet_experiment
from .forecast_safe_ensemble import ForecastSafeEnsembleConfig, run_forecast_safe_ensemble
from .hgb_regularization_experiment import HgbRegularizationConfig, run_hgb_regularization_experiment
from .ingest import import_company_from_files, ingest_company
from .independent_year import build_independent_year_dataset
from .macro import clean_fred_data, merge_macro_with_panel
from .macro_conditioned_moe import MacroConditionedMoeConfig, run_macro_conditioned_moe
from .model_sequence import ModelSequenceConfig, run_model_sequence
from .one_year_transfer_experiment import OneYearTransferConfig, run_one_year_transfer_experiment
from .one_year_transfer_tuning import OneYearTransferTuningConfig, run_one_year_transfer_tuning
from .pooled_macro_experiment import PooledMacroExperimentConfig, run_pooled_macro_experiment
from .quality import build_quality_filtered_dataset, generate_quality_reports
from .random_validation_balanced_training import (
    RandomValidationBalancedTrainingConfig,
    run_random_validation_balanced_training,
)
from .regime_dynamic_ensemble import RegimeDynamicEnsembleConfig, run_regime_dynamic_ensemble
from .regime_residual_corrector import RegimeResidualCorrectorConfig, run_regime_residual_corrector
from .reports import company_profile, export_table
from .ridge_experiment import RidgeExperimentConfig, run_ridge_baseline_experiment
from .sec_bulk import audit_sec_fsds, build_annual_panel, extract_selected_financial_facts, select_annual_filings
from .sec_client import SecClient
from .size_adjusted_target import build_size_adjusted_target_dataset
from .stability_penalized_ensemble import StabilityPenalizedEnsembleConfig, run_stability_penalized_ensemble
from .temporal_experiment import TemporalExperimentConfig, run_temporal_experiment
from .temporal_model_zoo import TemporalModelZooConfig, run_temporal_model_zoo
from .three_class_experiment import ThreeClassConfig, run_three_class_experiment
from .top_decile_two_stage_ensemble import TopDecileTwoStageConfig, run_top_decile_two_stage_ensemble
from .transformer_sequence_experiment import TransformerSequenceConfig, run_transformer_sequence_experiment
from .transfer_gap_experiment import TransferGapConfig, run_transfer_gap_experiment
from .walk_forward_pooled_cv import WalkForwardPooledCVConfig, run_walk_forward_pooled_cv
from .zscore_target import build_robust_z_target_dataset


app = typer.Typer(help="SEC-first public-data M&A analysis MVP.")


def make_db() -> Database:
    settings = Settings.from_env()
    db = Database(settings.db_path)
    db.initialize()
    return db


@app.command("init-db")
def init_db() -> None:
    """Create or migrate the local SQLite database."""
    db = make_db()
    typer.echo(f"Initialized {db.path}")


@app.command("ingest")
def ingest(query: str) -> None:
    """Ingest a company by ticker or CIK from official SEC APIs."""
    settings = Settings.from_env()
    db = Database(settings.db_path)
    db.initialize()
    client = SecClient(settings)
    try:
        company_id = ingest_company(db, client, query)
    finally:
        client.close()
    typer.echo(f"Ingested company_id={company_id}")


@app.command("import-local")
def import_local(
    submissions: Path = typer.Option(..., "--submissions", help="Local SEC submissions CIK##########.json file."),
    company_facts: Path = typer.Option(..., "--company-facts", help="Local SEC companyfacts CIK##########.json file."),
) -> None:
    """Import already-downloaded SEC JSON files without making network requests."""
    db = make_db()
    company_id = import_company_from_files(db, submissions, company_facts)
    typer.echo(f"Imported local files for company_id={company_id}")


@app.command("profile")
def profile(query: str) -> None:
    """Print a source-linked company profile and recent metrics."""
    db = make_db()
    with db.connect() as conn:
        typer.echo(json.dumps(company_profile(conn, query), indent=2, default=str))


@app.command("export-financials")
def export_financials(query: str, out: Path = typer.Option(..., "--out", "-o")) -> None:
    """Export canonical financial facts to CSV."""
    db = make_db()
    with db.connect() as conn:
        path = export_table(conn, query, "financials", out)
    typer.echo(f"Wrote {path}")


@app.command("export-metrics")
def export_metrics(query: str, out: Path = typer.Option(..., "--out", "-o")) -> None:
    """Export calculated metrics to CSV."""
    db = make_db()
    with db.connect() as conn:
        path = export_table(conn, query, "metrics", out)
    typer.echo(f"Wrote {path}")


@app.command("audit-sec-bulk")
def audit_sec_bulk(
    raw_dir: Path = typer.Option(Path("data/raw/sec_fsds"), "--raw-dir"),
    interim_dir: Path = typer.Option(Path("data/interim"), "--interim-dir"),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
) -> None:
    """Audit local SEC Financial Statement Data Set ZIPs without network requests."""
    result = audit_sec_fsds(raw_dir, interim_dir, output_dir)
    coverage = result["coverage"]
    typer.echo(json.dumps({
        "manifest_path": result["manifest_path"],
        "coverage_path": result["coverage_path"],
        "quarter_zip_count": coverage["quarter_zip_count"],
        "missing_quarters": coverage["missing_quarters"],
        "invalid_zip_count": coverage["invalid_zip_count"],
        "totals": coverage["totals"],
    }, indent=2))


@app.command("select-annual-filings")
def select_annual_filings_cmd(
    raw_dir: Path = typer.Option(Path("data/raw/sec_fsds"), "--raw-dir"),
    interim_dir: Path = typer.Option(Path("data/interim"), "--interim-dir"),
    start_fy: int = typer.Option(2010, "--start-fy"),
    end_fy: int = typer.Option(2025, "--end-fy"),
) -> None:
    """Select one U.S. annual 10-K filing per CIK/fiscal year."""
    result = select_annual_filings(raw_dir, interim_dir, start_fy=start_fy, end_fy=end_fy)
    typer.echo(json.dumps(result, indent=2))


@app.command("extract-annual-facts")
def extract_annual_facts_cmd(
    raw_dir: Path = typer.Option(Path("data/raw/sec_fsds"), "--raw-dir"),
    interim_dir: Path = typer.Option(Path("data/interim"), "--interim-dir"),
    selected_filings: Optional[Path] = typer.Option(None, "--selected-filings"),
) -> None:
    """Extract normalized annual financial facts from selected SEC filings."""
    result = extract_selected_financial_facts(raw_dir, interim_dir, selected_filings_path=selected_filings)
    typer.echo(json.dumps(result, indent=2))


@app.command("build-annual-panel")
def build_annual_panel_cmd(
    interim_dir: Path = typer.Option(Path("data/interim"), "--interim-dir"),
    processed_dir: Path = typer.Option(Path("data/processed"), "--processed-dir"),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
    facts: Optional[Path] = typer.Option(None, "--facts"),
) -> None:
    """Build one-row-per-CIK-year annual financial panel and target columns."""
    result = build_annual_panel(interim_dir, processed_dir, output_dir, facts_path=facts)
    typer.echo(json.dumps(result, indent=2))


@app.command("clean-fred")
def clean_fred_cmd(
    raw_dir: Path = typer.Option(Path("data/raw/fred"), "--raw-dir"),
    processed_dir: Path = typer.Option(Path("data/processed"), "--processed-dir"),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
    start_year: int = typer.Option(2010, "--start-year"),
    end_year: int = typer.Option(2025, "--end-year"),
) -> None:
    """Clean local FRED CSV files into annual macro features."""
    result = clean_fred_data(raw_dir, processed_dir, output_dir, start_year=start_year, end_year=end_year)
    typer.echo(json.dumps(result, indent=2))


@app.command("merge-macro")
def merge_macro_cmd(
    panel: Path = typer.Option(Path("data/processed/annual_us_model_ready_base.csv"), "--panel"),
    macro: Path = typer.Option(Path("data/processed/fred_annual_macro_features.csv"), "--macro"),
    processed_dir: Path = typer.Option(Path("data/processed"), "--processed-dir"),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
) -> None:
    """Merge annual macro features into the model-ready SEC panel."""
    result = merge_macro_with_panel(panel, macro, processed_dir, output_dir)
    typer.echo(json.dumps(result, indent=2))


@app.command("quality-report")
def quality_report_cmd(
    panel: Path = typer.Option(Path("data/processed/model_dataset_with_macro.csv"), "--panel"),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
) -> None:
    """Generate missingness, outlier, peer coverage, and sanity reports."""
    result = generate_quality_reports(panel, output_dir)
    typer.echo(json.dumps(result, indent=2))


@app.command("quality-filter")
def quality_filter_cmd(
    panel: Path = typer.Option(Path("data/processed/model_dataset_with_macro.csv"), "--panel"),
    processed_dir: Path = typer.Option(Path("data/processed"), "--processed-dir"),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
    min_revenue: float = typer.Option(1_000_000.0, "--min-revenue"),
    max_abs_growth: float = typer.Option(5.0, "--max-abs-growth"),
) -> None:
    """Create a transparent quality-filtered candidate modeling dataset."""
    result = build_quality_filtered_dataset(
        panel,
        processed_dir,
        output_dir,
        min_revenue=min_revenue,
        max_abs_growth=max_abs_growth,
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("build-independent-year")
def build_independent_year_cmd(
    panel: Path = typer.Option(Path("data/processed/annual_us_company_panel.csv"), "--panel"),
    macro: Path = typer.Option(Path("data/processed/fred_annual_macro_features.csv"), "--macro"),
    processed_dir: Path = typer.Option(Path("data/processed"), "--processed-dir"),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
    start_prediction_year: int = typer.Option(2011, "--start-prediction-year"),
    end_prediction_year: int = typer.Option(2024, "--end-prediction-year"),
    min_peer_group: int = typer.Option(20, "--min-peer-group"),
    min_revenue: float = typer.Option(1_000_000.0, "--min-revenue"),
    max_abs_growth: float = typer.Option(5.0, "--max-abs-growth"),
) -> None:
    """Build X_(t-1) -> y_t independent-year primary-target dataset."""
    result = build_independent_year_dataset(
        panel,
        macro,
        processed_dir,
        output_dir,
        start_prediction_year=start_prediction_year,
        end_prediction_year=end_prediction_year,
        min_peer_group=min_peer_group,
        min_revenue=min_revenue,
        max_abs_growth=max_abs_growth,
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("build-cv-splits")
def build_cv_splits_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_quality_filtered.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/primary_target/split_design"), "--output-dir"),
    k_folds: int = typer.Option(5, "--k-folds"),
    repetitions: int = typer.Option(3, "--repetitions"),
    seed: int = typer.Option(2026, "--seed"),
    mmd_reference_count: int = typer.Option(25, "--mmd-reference-count"),
    mmd_acceptance_quantile: float = typer.Option(0.25, "--mmd-acceptance-quantile"),
    mmd_max_attempts: int = typer.Option(100, "--mmd-max-attempts"),
) -> None:
    """Build repeated ordinary, industry-stratified, and MMD-rerandomized CV folds."""
    config = SplitConfig(
        k_folds=k_folds,
        repetitions=repetitions,
        seed=seed,
        mmd_reference_count=mmd_reference_count,
        mmd_acceptance_quantile=mmd_acceptance_quantile,
        mmd_max_attempts=mmd_max_attempts,
    )
    result = build_cv_splits(dataset, output_dir, config)
    typer.echo(json.dumps(result, indent=2))


@app.command("build-robust-z-target")
def build_robust_z_target_cmd(
    primary_dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--primary-dataset"),
    processed_dir: Path = typer.Option(Path("data/processed"), "--processed-dir"),
    output_dir: Path = typer.Option(Path("outputs/robust_z_target"), "--output-dir"),
    min_revenue: float = typer.Option(1_000_000.0, "--min-revenue"),
    max_abs_growth: float = typer.Option(5.0, "--max-abs-growth"),
    max_abs_z: float = typer.Option(5.0, "--max-abs-z"),
) -> None:
    """Build Experiment 2 robust industry z-score target dataset."""
    result = build_robust_z_target_dataset(
        primary_dataset,
        processed_dir,
        output_dir,
        min_revenue=min_revenue,
        max_abs_growth=max_abs_growth,
        max_abs_z=max_abs_z,
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("build-size-adjusted-target")
def build_size_adjusted_target_cmd(
    primary_dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--primary-dataset"),
    processed_dir: Path = typer.Option(Path("data/processed"), "--processed-dir"),
    output_dir: Path = typer.Option(Path("outputs/size_adjusted_target"), "--output-dir"),
    min_peer_group: int = typer.Option(20, "--min-peer-group"),
    min_revenue: float = typer.Option(1_000_000.0, "--min-revenue"),
    max_abs_growth: float = typer.Option(5.0, "--max-abs-growth"),
    max_abs_target: float = typer.Option(5.0, "--max-abs-target"),
) -> None:
    """Build Experiment 3 industry-year size-adjusted residual growth target dataset."""
    result = build_size_adjusted_target_dataset(
        primary_dataset,
        processed_dir,
        output_dir,
        min_peer_group=min_peer_group,
        min_revenue=min_revenue,
        max_abs_growth=max_abs_growth,
        max_abs_target=max_abs_target,
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("train-ridge-baseline")
def train_ridge_baseline_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_quality_filtered.csv"), "--dataset"),
    splits: Path = typer.Option(Path("experiments/primary_target/split_design/cv_fold_assignments.csv"), "--splits"),
    output_dir: Path = typer.Option(Path("experiments/primary_target/ridge_baseline"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    split_method: str = typer.Option("industry_stratified_mmd", "--split-method"),
    inner_cv_folds: int = typer.Option(5, "--inner-cv-folds"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train zero/mean/size-only/full Ridge baselines on existing independent-year CV folds."""
    config = RidgeExperimentConfig(
        dataset_path=str(dataset),
        split_path=str(splits),
        output_dir=str(output_dir),
        target_column=target_column,
        split_method=split_method,
        inner_cv_folds=inner_cv_folds,
        random_seed=seed,
    )
    result = run_ridge_baseline_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-model-sequence")
def train_model_sequence_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_quality_filtered.csv"), "--dataset"),
    splits: Path = typer.Option(Path("experiments/primary_target/split_design/cv_fold_assignments.csv"), "--splits"),
    output_dir: Path = typer.Option(Path("experiments/primary_target/model_sequence"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    split_method: str = typer.Option("industry_stratified_mmd", "--split-method"),
    inner_cv_folds: int = typer.Option(5, "--inner-cv-folds"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train Elastic Net, gradient boosting regression, and binary outperform classifiers."""
    config = ModelSequenceConfig(
        dataset_path=str(dataset),
        split_path=str(splits),
        output_dir=str(output_dir),
        target_column=target_column,
        split_method=split_method,
        inner_cv_folds=inner_cv_folds,
        random_seed=seed,
    )
    result = run_model_sequence(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("analyze-confidence")
def analyze_confidence_cmd(
    ridge_predictions: Path = typer.Option(Path("experiments/primary_target/ridge_baseline/predictions.csv"), "--ridge-predictions"),
    sequence_regression_predictions: Path = typer.Option(
        Path("experiments/primary_target/model_sequence/regression_predictions.csv"),
        "--sequence-regression-predictions",
    ),
    sequence_classification_predictions: Path = typer.Option(
        Path("experiments/primary_target/model_sequence/classification_predictions.csv"),
        "--sequence-classification-predictions",
    ),
    output_dir: Path = typer.Option(Path("experiments/primary_target/confidence_analysis"), "--output-dir"),
) -> None:
    """Build model ensembles and top/bottom confidence-slice diagnostics from saved predictions."""
    config = ConfidenceExperimentConfig(
        ridge_predictions_path=str(ridge_predictions),
        sequence_regression_predictions_path=str(sequence_regression_predictions),
        sequence_classification_predictions_path=str(sequence_classification_predictions),
        output_dir=str(output_dir),
    )
    result = run_confidence_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-three-class")
def train_three_class_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_size_adjusted_quality_filtered.csv"), "--dataset"),
    splits: Path = typer.Option(Path("experiments/size_adjusted_target/split_design/cv_fold_assignments.csv"), "--splits"),
    output_dir: Path = typer.Option(Path("experiments/size_adjusted_target/three_class"), "--output-dir"),
    target_column: str = typer.Option("target_size_adjusted_industry_relative_growth", "--target-column"),
    near_expected_band: float = typer.Option(0.25, "--near-expected-band"),
    split_method: str = typer.Option("industry_stratified_mmd", "--split-method"),
    inner_cv_folds: int = typer.Option(5, "--inner-cv-folds"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train three-class underperform / near-expected / outperform classifiers."""
    config = ThreeClassConfig(
        dataset_path=str(dataset),
        split_path=str(splits),
        output_dir=str(output_dir),
        target_column=target_column,
        near_expected_band=near_expected_band,
        split_method=split_method,
        inner_cv_folds=inner_cv_folds,
        random_seed=seed,
    )
    result = run_three_class_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-pooled-macro-interactions")
def train_pooled_macro_interactions_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_4_pooled_macro_interactions"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    k_folds: int = typer.Option(5, "--k-folds"),
    repetitions: int = typer.Option(3, "--repetitions"),
    seed: int = typer.Option(2026, "--seed"),
    logistic_c: float = typer.Option(1.0, "--logistic-c"),
    hgb_max_iter: int = typer.Option(300, "--hgb-max-iter"),
) -> None:
    """Train Experiment 4 pooled SEC + macro + SIC2 interaction classifiers."""
    config = PooledMacroExperimentConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        k_folds=k_folds,
        repetitions=repetitions,
        random_seed=seed,
        logistic_c=logistic_c,
        hgb_max_iter=hgb_max_iter,
    )
    result = run_pooled_macro_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-temporal-validation")
def train_temporal_validation_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_5_temporal_validation"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    rolling_windows: str = typer.Option("3,5", "--rolling-windows"),
    seed: int = typer.Option(2026, "--seed"),
    logistic_c: float = typer.Option(1.0, "--logistic-c"),
    hgb_max_iter: int = typer.Option(300, "--hgb-max-iter"),
) -> None:
    """Train Experiment 5 temporal expanding/rolling-window validation models."""
    windows = tuple(int(part.strip()) for part in rolling_windows.split(",") if part.strip())
    config = TemporalExperimentConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        min_train_years=min_train_years,
        rolling_windows=windows,
        random_seed=seed,
        logistic_c=logistic_c,
        hgb_max_iter=hgb_max_iter,
    )
    result = run_temporal_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-temporal-model-zoo")
def train_temporal_model_zoo_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_6_temporal_model_zoo"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    temporal_method: str = typer.Option("expanding_window", "--temporal-method"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Benchmark alternate models under forward-looking temporal validation."""
    config = TemporalModelZooConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        temporal_method=temporal_method,
        min_train_years=min_train_years,
        random_seed=seed,
    )
    result = run_temporal_model_zoo(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-walk-forward-pooled-cv")
def train_walk_forward_pooled_cv_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_7_walk_forward_pooled_cv"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2021, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    k_folds: int = typer.Option(5, "--k-folds"),
    repetitions: int = typer.Option(3, "--repetitions"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    seed: int = typer.Option(2026, "--seed"),
    hgb_max_iter: int = typer.Option(300, "--hgb-max-iter"),
    exclude_peer_group_size_feature: bool = typer.Option(
        False,
        "--exclude-peer-group-size-feature/--include-peer-group-size-feature",
        help="Remove peer-group-size columns from Exp7 model inputs.",
    ),
) -> None:
    """Run Experiment 7 historical pooled CV followed by next-year holdout tests."""
    config = WalkForwardPooledCVConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        k_folds=k_folds,
        repetitions=repetitions,
        min_train_years=min_train_years,
        random_seed=seed,
        hgb_max_iter=hgb_max_iter,
        exclude_peer_group_size_feature=exclude_peer_group_size_feature,
    )
    result = run_walk_forward_pooled_cv(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-attention-sequences")
def train_attention_sequences_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_8_attention_sequences"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    max_sequence_length: int = typer.Option(5, "--max-sequence-length"),
    d_model: int = typer.Option(64, "--d-model"),
    hidden_dim: int = typer.Option(64, "--hidden-dim"),
    epochs: int = typer.Option(35, "--epochs"),
    batch_size: int = typer.Option(256, "--batch-size"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train Experiment 8 same-company temporal attention sequence model."""
    config = AttentionSequenceConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        min_train_years=min_train_years,
        max_sequence_length=max_sequence_length,
        d_model=d_model,
        hidden_dim=hidden_dim,
        epochs=epochs,
        batch_size=batch_size,
        random_seed=seed,
    )
    result = run_attention_sequence_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-one-year-transfer")
def train_one_year_transfer_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_9_one_year_transfer_firm_only"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2012, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    seed: int = typer.Option(2026, "--seed"),
    hgb_max_iter: int = typer.Option(300, "--hgb-max-iter"),
    include_industry_dummies: bool = typer.Option(True, "--include-industry-dummies/--firm-only-strict"),
) -> None:
    """Train one-year-ahead transfer baseline with firm-only SEC features."""
    config = OneYearTransferConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        random_seed=seed,
        hgb_max_iter=hgb_max_iter,
        include_industry_dummies=include_industry_dummies,
    )
    result = run_one_year_transfer_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-one-year-transfer-tuned")
def train_one_year_transfer_tuned_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    baseline_predictions: Path = typer.Option(
        Path("experiments/experiment_9_one_year_transfer_firm_only/classification_predictions.csv"),
        "--baseline-predictions",
    ),
    output_dir: Path = typer.Option(Path("experiments/experiment_14_one_year_transfer_hyperparameter_tuning"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2014, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_tuning_validation_years: int = typer.Option(2, "--min-tuning-validation-years"),
    selection_metric: str = typer.Option("top10_precision", "--selection-metric"),
    seed: int = typer.Option(2026, "--seed"),
    include_industry_dummies: bool = typer.Option(True, "--include-industry-dummies/--firm-only-strict"),
) -> None:
    """Tune Exp9 one-year-transfer HGB hyperparameters with only prior transfer years."""
    config = OneYearTransferTuningConfig(
        dataset_path=str(dataset),
        baseline_predictions_path=str(baseline_predictions),
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_tuning_validation_years=min_tuning_validation_years,
        selection_metric=selection_metric,
        random_seed=seed,
        include_industry_dummies=include_industry_dummies,
    )
    result = run_one_year_transfer_tuning(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-ema-dirichlet")
def train_ema_dirichlet_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_10_ema_dirichlet"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2021, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    max_history_years: int = typer.Option(5, "--max-history-years"),
    perturbations_per_alpha: int = typer.Option(6, "--perturbations-per-alpha"),
    dirichlet_strength: float = typer.Option(80.0, "--dirichlet-strength"),
    seed: int = typer.Option(2026, "--seed"),
    hgb_max_iter: int = typer.Option(220, "--hgb-max-iter"),
) -> None:
    """Train Exp10 EMA trajectory features optimized by Dirichlet perturbation."""
    config = EmaDirichletConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_train_years=min_train_years,
        max_history_years=max_history_years,
        perturbations_per_alpha=perturbations_per_alpha,
        dirichlet_strength=dirichlet_strength,
        random_seed=seed,
        hgb_max_iter=hgb_max_iter,
    )
    result = run_ema_dirichlet_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-transformer-sequences")
def train_transformer_sequences_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_11_transformer_sequences"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2021, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    max_sequence_length: int = typer.Option(8, "--max-sequence-length"),
    d_model: int = typer.Option(64, "--d-model"),
    num_layers: int = typer.Option(2, "--num-layers"),
    epochs: int = typer.Option(28, "--epochs"),
    batch_size: int = typer.Option(256, "--batch-size"),
    run_fft_variant: bool = typer.Option(True, "--run-fft-variant/--plain-only"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train real TransformerEncoder company-history sequence models."""
    config = TransformerSequenceConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        max_sequence_length=max_sequence_length,
        d_model=d_model,
        num_layers=num_layers,
        epochs=epochs,
        batch_size=batch_size,
        run_fft_variant=run_fft_variant,
        random_seed=seed,
    )
    result = run_transformer_sequence_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-transfer-gap-weighting")
def train_transfer_gap_weighting_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_12_transfer_gap_weighting"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2021, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    half_lives: str = typer.Option("2,3,5,8", "--half-lives"),
    inner_validation_years: int = typer.Option(3, "--inner-validation-years"),
    seed: int = typer.Option(2026, "--seed"),
    hgb_max_iter: int = typer.Option(300, "--hgb-max-iter"),
) -> None:
    """Train recency-weighted HGB models to reduce historical-to-future transfer gap."""
    parsed_half_lives = tuple(float(part.strip()) for part in half_lives.split(",") if part.strip())
    config = TransferGapConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        half_lives=parsed_half_lives,
        inner_validation_years=inner_validation_years,
        random_seed=seed,
        hgb_max_iter=hgb_max_iter,
    )
    result = run_transfer_gap_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-forecast-safe-ensemble")
def train_forecast_safe_ensemble_cmd(
    output_dir: Path = typer.Option(Path("experiments/experiment_13_forecast_safe_ensemble"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    start_test_year: int = typer.Option(2016, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_meta_train_years: int = typer.Option(2, "--min-meta-train-years"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train forecast-safe ensembles over prior future-holdout model predictions."""
    config = ForecastSafeEnsembleConfig(
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_meta_train_years=min_meta_train_years,
        random_seed=seed,
    )
    result = run_forecast_safe_ensemble(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-diverse-model-ensemble")
def train_diverse_model_ensemble_cmd(
    output_dir: Path = typer.Option(Path("experiments/experiment_14_diverse_model_ensemble"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    start_test_year: int = typer.Option(2016, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_meta_train_years: int = typer.Option(2, "--min-meta-train-years"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train forecast-safe ensemble across distinct model classes."""
    config = DiverseModelEnsembleConfig(
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_meta_train_years=min_meta_train_years,
        random_seed=seed,
    )
    result = run_diverse_model_ensemble(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-regime-dynamic-ensemble")
def train_regime_dynamic_ensemble_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_15_regime_dynamic_ensemble"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    start_test_year: int = typer.Option(2016, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_meta_train_years: int = typer.Option(2, "--min-meta-train-years"),
    similarity_bandwidth: float = typer.Option(1.5, "--similarity-bandwidth"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train macro-similarity and regime-gated forecast-safe ensembles."""
    config = RegimeDynamicEnsembleConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_meta_train_years=min_meta_train_years,
        similarity_bandwidth=similarity_bandwidth,
        random_seed=seed,
    )
    result = run_regime_dynamic_ensemble(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-top-decile-two-stage-ensemble")
def train_top_decile_two_stage_ensemble_cmd(
    output_dir: Path = typer.Option(Path("experiments/experiment_16_top_decile_two_stage_ensemble"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    start_test_year: int = typer.Option(2016, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_meta_train_years: int = typer.Option(2, "--min-meta-train-years"),
    top_weight: float = typer.Option(12.0, "--top-weight"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train top-decile specialist and two-stage reranker ensembles."""
    config = TopDecileTwoStageConfig(
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_meta_train_years=min_meta_train_years,
        top_decile_weight_multiplier=top_weight,
        random_seed=seed,
    )
    result = run_top_decile_two_stage_ensemble(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-stability-penalized-ensemble")
def train_stability_penalized_ensemble_cmd(
    output_dir: Path = typer.Option(Path("experiments/experiment_17_stability_penalized_ensemble"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    start_test_year: int = typer.Option(2016, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_meta_train_years: int = typer.Option(2, "--min-meta-train-years"),
    n_random_weight_vectors: int = typer.Option(3000, "--n-random-weight-vectors"),
    stability_penalty: float = typer.Option(0.75, "--stability-penalty"),
    worst_year_penalty: float = typer.Option(0.75, "--worst-year-penalty"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train ensemble weights that penalize prior forecast-year drops."""
    config = StabilityPenalizedEnsembleConfig(
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_meta_train_years=min_meta_train_years,
        n_random_weight_vectors=n_random_weight_vectors,
        stability_penalty=stability_penalty,
        worst_year_penalty=worst_year_penalty,
        random_seed=seed,
    )
    result = run_stability_penalized_ensemble(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-hgb-regularization-grid")
def train_hgb_regularization_grid_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_18_hgb_regularization_grid"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    start_test_year: int = typer.Option(2016, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Retrain Exp7-style HGB models with stronger regularization settings."""
    config = HgbRegularizationConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_train_years=min_train_years,
        random_seed=seed,
    )
    result = run_hgb_regularization_experiment(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-distribution-shift-diagnostics")
def train_distribution_shift_diagnostics_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    exp7_dir: Path = typer.Option(Path("experiments/experiment_7_walk_forward_pooled_cv_full_history"), "--exp7-dir"),
    output_dir: Path = typer.Option(Path("experiments/experiment_19_distribution_shift_diagnostics"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    start_test_year: int = typer.Option(2012, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_train_years: int = typer.Option(1, "--min-train-years"),
) -> None:
    """Diagnose train-vs-future distribution shift and Exp7 CV-to-holdout drops."""
    config = DistributionShiftDiagnosticsConfig(
        dataset_path=str(dataset),
        exp7_dir=str(exp7_dir),
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_train_years=min_train_years,
    )
    result = run_distribution_shift_diagnostics(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-drift-aware-forecast")
def train_drift_aware_forecast_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_20_drift_aware_forecast"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2021, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    seed: int = typer.Option(2026, "--seed"),
    hgb_max_iter: int = typer.Option(220, "--hgb-max-iter"),
    max_weight: float = typer.Option(8.0, "--max-weight"),
    min_weight: float = typer.Option(0.15, "--min-weight"),
    profile_bandwidth: float = typer.Option(2.0, "--profile-bandwidth"),
    macro_bandwidth: float = typer.Option(1.5, "--macro-bandwidth"),
) -> None:
    """Train Experiment 20 drift-aware importance-weighted walk-forward HGB models."""
    config = DriftAwareForecastConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_train_years=min_train_years,
        random_seed=seed,
        hgb_max_iter=hgb_max_iter,
        max_weight=max_weight,
        min_weight=min_weight,
        profile_bandwidth=profile_bandwidth,
        macro_bandwidth=macro_bandwidth,
    )
    result = run_drift_aware_forecast(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-category-balanced")
def train_category_balanced_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_21_category_balanced_training"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2021, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    k_folds: int = typer.Option(5, "--k-folds"),
    repetitions: int = typer.Option(3, "--repetitions"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    seed: int = typer.Option(2026, "--seed"),
    hgb_max_iter: int = typer.Option(300, "--hgb-max-iter"),
    min_group_size: int = typer.Option(20, "--min-group-size"),
    min_weight: float = typer.Option(0.20, "--min-weight"),
    max_weight: float = typer.Option(8.0, "--max-weight"),
    models: str = typer.Option(
        "hgb_exp7_unweighted_audit,hgb_balanced_sic2_size_peer_class",
        "--models",
        help="Comma-separated Exp21 model variant names.",
    ),
) -> None:
    """Train Exp21 category-balanced/invariant copies of Exp7."""
    config = CategoryBalancedTrainingConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        k_folds=k_folds,
        repetitions=repetitions,
        min_train_years=min_train_years,
        random_seed=seed,
        hgb_max_iter=hgb_max_iter,
        min_group_size=min_group_size,
        min_weight=min_weight,
        max_weight=max_weight,
        model_names=tuple(part.strip() for part in models.split(",") if part.strip()),
    )
    result = run_category_balanced_training(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-random-validation-balanced")
def train_random_validation_balanced_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_22_random_validation_balanced_training"), "--output-dir"),
    target_column: str = typer.Option("target_primary_industry_relative_growth", "--target-column"),
    start_test_year: int = typer.Option(2021, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    k_folds: int = typer.Option(5, "--k-folds"),
    repetitions: int = typer.Option(3, "--repetitions"),
    min_train_years: int = typer.Option(3, "--min-train-years"),
    seed: int = typer.Option(2026, "--seed"),
    hgb_max_iter: int = typer.Option(300, "--hgb-max-iter"),
    min_group_size: int = typer.Option(40, "--min-group-size"),
    min_sample_weight: float = typer.Option(0.20, "--min-sample-weight"),
    max_sample_weight: float = typer.Option(8.0, "--max-sample-weight"),
) -> None:
    """Train Exp22 with random validation folds and balanced training samples."""
    config = RandomValidationBalancedTrainingConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        target_column=target_column,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        k_folds=k_folds,
        repetitions=repetitions,
        min_train_years=min_train_years,
        random_seed=seed,
        hgb_max_iter=hgb_max_iter,
        min_group_size=min_group_size,
        min_sample_weight=min_sample_weight,
        max_sample_weight=max_sample_weight,
    )
    result = run_random_validation_balanced_training(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-regime-residual-corrector")
def train_regime_residual_corrector_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    exp7_predictions: Path = typer.Option(
        Path("experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"),
        "--exp7-predictions",
    ),
    output_dir: Path = typer.Option(Path("experiments/experiment_24_regime_residual_corrector"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    start_test_year: int = typer.Option(2018, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_meta_train_years: int = typer.Option(2, "--min-meta-train-years"),
    max_correction: float = typer.Option(0.18, "--max-correction"),
    macro_distance_bandwidth: float = typer.Option(3.0, "--macro-distance-bandwidth"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train Exp24 macro-regime-gated residual correction ensemble on top of Exp7."""
    config = RegimeResidualCorrectorConfig(
        dataset_path=str(dataset),
        exp7_predictions=str(exp7_predictions),
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_meta_train_years=min_meta_train_years,
        random_seed=seed,
        max_correction=max_correction,
        macro_distance_bandwidth=macro_distance_bandwidth,
    )
    result = run_regime_residual_corrector(config)
    typer.echo(json.dumps(result, indent=2))


@app.command("train-macro-conditioned-moe")
def train_macro_conditioned_moe_cmd(
    dataset: Path = typer.Option(Path("data/processed/independent_year_primary_dataset.csv"), "--dataset"),
    output_dir: Path = typer.Option(Path("experiments/experiment_25_macro_conditioned_moe"), "--output-dir"),
    export_dir: Path = typer.Option(Path("export"), "--export-dir"),
    full_history_predictions: Path = typer.Option(
        Path("experiments/experiment_7_walk_forward_pooled_cv_full_history/holdout_predictions.csv"),
        "--full-history-predictions",
    ),
    model_zoo_predictions: Path = typer.Option(
        Path("experiments/experiment_6_temporal_model_zoo/classification_predictions.csv"),
        "--model-zoo-predictions",
    ),
    start_test_year: int = typer.Option(2016, "--start-test-year"),
    end_test_year: int = typer.Option(2024, "--end-test-year"),
    min_meta_train_years: int = typer.Option(2, "--min-meta-train-years"),
    temperature: float = typer.Option(0.08, "--temperature"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Train Exp25 macro-conditioned mixture-of-experts architecture."""
    config = MacroConditionedMoeConfig(
        dataset_path=str(dataset),
        output_dir=str(output_dir),
        export_dir=str(export_dir),
        full_history_predictions=str(full_history_predictions),
        model_zoo_predictions=str(model_zoo_predictions),
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        min_meta_train_years=min_meta_train_years,
        random_seed=seed,
        temperature=temperature,
    )
    result = run_macro_conditioned_moe(config)
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
