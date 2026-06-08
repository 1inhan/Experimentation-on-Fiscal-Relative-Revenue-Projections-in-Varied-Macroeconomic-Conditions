from public_mna.db import Database
from public_mna.metrics import calculate_company_metrics, calculate_revenue_growth


def test_calculates_metrics_and_lineage(tmp_path):
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()
    with db.connect() as conn:
        company_id = conn.execute(
            "INSERT INTO companies (cik, legal_name, created_at, updated_at) VALUES ('0000000001', 'Test Co', 'now', 'now')"
        ).lastrowid
        raw_ids = {}
        for metric, value, concept in [
            ("revenue", 100.0, "Revenues"),
            ("gross_profit", 40.0, "GrossProfit"),
            ("operating_income", 20.0, "OperatingIncomeLoss"),
            ("net_income", 10.0, "NetIncomeLoss"),
            ("operating_cash_flow", 15.0, "NetCashProvidedByUsedInOperatingActivities"),
            ("capital_expenditures", 5.0, "PaymentsToAcquirePropertyPlantAndEquipment"),
        ]:
            raw_id = conn.execute(
                """
                INSERT INTO raw_financial_facts (
                  company_id, taxonomy, concept, unit, value, period_start, period_end,
                  fiscal_year, fiscal_period, raw_json, retrieved_at
                ) VALUES (?, 'us-gaap', ?, 'USD', ?, '2025-01-01', '2025-12-31', 2025, 'FY', '{}', 'now')
                """,
                (company_id, concept, value),
            ).lastrowid
            raw_ids[metric] = raw_id
            conn.execute(
                """
                INSERT INTO canonical_financial_facts (
                  company_id, canonical_metric, raw_fact_id, value, period_start, period_end,
                  period_type, fiscal_year, fiscal_period, statement_type, source_type,
                  normalization_method, normalization_version, confidence, is_selected
                ) VALUES (?, ?, ?, ?, '2025-01-01', '2025-12-31', 'annual', 2025, 'FY',
                  'income_statement', 'standard_xbrl', 'direct', 'v', 0.99, 1)
                """,
                (company_id, metric, raw_id, value),
            )
        inserted = calculate_company_metrics(conn, company_id)
        assert inserted > 0
        gross_margin = conn.execute("SELECT * FROM calculated_metrics WHERE metric_name = 'gross_margin'").fetchone()
        assert gross_margin["value"] == 0.4
        lineage_count = conn.execute("SELECT count(*) AS c FROM metric_lineage WHERE metric_result_id = ?", (gross_margin["metric_result_id"],)).fetchone()["c"]
        assert lineage_count == 2


def test_revenue_growth_requires_previous_period(tmp_path):
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()
    with db.connect() as conn:
        company_id = conn.execute(
            "INSERT INTO companies (cik, legal_name, created_at, updated_at) VALUES ('0000000001', 'Test Co', 'now', 'now')"
        ).lastrowid
        for year, value in [(2024, 80.0), (2025, 100.0)]:
            raw_id = conn.execute(
                """
                INSERT INTO raw_financial_facts (
                  company_id, taxonomy, concept, unit, value, period_start, period_end,
                  fiscal_year, fiscal_period, raw_json, retrieved_at
                ) VALUES (?, 'us-gaap', 'Revenues', 'USD', ?, ?, ?, ?, 'FY', '{}', 'now')
                """,
                (company_id, value, f"{year}-01-01", f"{year}-12-31", year),
            ).lastrowid
            conn.execute(
                """
                INSERT INTO canonical_financial_facts (
                  company_id, canonical_metric, raw_fact_id, value, period_start, period_end,
                  period_type, fiscal_year, fiscal_period, statement_type, source_type,
                  normalization_method, normalization_version, confidence, is_selected
                ) VALUES (?, 'revenue', ?, ?, ?, ?, 'annual', ?, 'FY',
                  'income_statement', 'standard_xbrl', 'direct', 'v', 0.99, 1)
                """,
                (company_id, raw_id, value, f"{year}-01-01", f"{year}-12-31", year),
            )
        assert calculate_revenue_growth(conn, company_id) == 1
        growth = conn.execute("SELECT value FROM calculated_metrics WHERE metric_name = 'annual_revenue_growth'").fetchone()
        assert round(growth["value"], 4) == 0.25
