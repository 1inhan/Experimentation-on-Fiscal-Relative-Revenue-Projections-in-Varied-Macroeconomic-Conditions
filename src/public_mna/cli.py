from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .config import Settings
from .db import Database
from .ingest import import_company_from_files, ingest_company
from .macro import clean_fred_data, merge_macro_with_panel
from .quality import build_quality_filtered_dataset, generate_quality_reports
from .reports import company_profile, export_table
from .sec_bulk import audit_sec_fsds, build_annual_panel, extract_selected_financial_facts, select_annual_filings
from .sec_client import SecClient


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


if __name__ == "__main__":
    app()
