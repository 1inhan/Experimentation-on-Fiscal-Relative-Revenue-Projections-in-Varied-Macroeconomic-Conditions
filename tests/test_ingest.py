import json

from public_mna.db import Database
from public_mna.ingest import import_company_from_files, ingest_company
from public_mna.sec_client import SecResponse


class FakeSecClient:
    def submissions_url(self, cik):
        return f"https://data.sec.gov/submissions/CIK{str(cik).zfill(10)}.json"

    def company_facts_url(self, cik):
        return f"https://data.sec.gov/api/xbrl/companyfacts/CIK{str(cik).zfill(10)}.json"

    def get_json(self, url):
        if "submissions" in url:
            body = {
                "cik": "1",
                "name": "Test Co",
                "tickers": ["TST"],
                "exchanges": ["NYSE"],
                "filings": {
                    "recent": {
                        "accessionNumber": ["0000000001-25-000001"],
                        "form": ["10-K"],
                        "filingDate": ["2026-02-15"],
                        "reportDate": ["2025-12-31"],
                        "acceptanceDateTime": ["2026-02-15T16:01:00.000Z"],
                        "primaryDocument": ["tst-20251231.htm"],
                    }
                },
            }
        else:
            body = {
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "label": "Revenue",
                            "description": "Revenue",
                            "units": {
                                "USD": [
                                    {
                                        "val": 100,
                                        "start": "2025-01-01",
                                        "end": "2025-12-31",
                                        "fy": 2025,
                                        "fp": "FY",
                                        "form": "10-K",
                                        "filed": "2026-02-15",
                                        "accn": "0000000001-25-000001",
                                    }
                                ]
                            },
                        }
                    }
                }
            }
        payload = json.dumps(body).encode()
        return body, SecResponse(
            url=url,
            status_code=200,
            content_type="application/json",
            content_length=len(payload),
            etag=None,
            last_modified=None,
            sha256="fixture",
            body=payload,
            from_cache=False,
        )


def fixture_submissions():
    return {
        "cik": "1",
        "name": "Test Co",
        "tickers": ["TST"],
        "exchanges": ["NYSE"],
        "filings": {
            "recent": {
                "accessionNumber": ["0000000001-25-000001"],
                "form": ["10-K"],
                "filingDate": ["2026-02-15"],
                "reportDate": ["2025-12-31"],
                "acceptanceDateTime": ["2026-02-15T16:01:00.000Z"],
                "primaryDocument": ["tst-20251231.htm"],
            }
        },
    }


def fixture_facts():
    return {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "label": "Revenue",
                    "description": "Revenue",
                    "units": {
                        "USD": [
                            {
                                "val": 100,
                                "start": "2025-01-01",
                                "end": "2025-12-31",
                                "fy": 2025,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2026-02-15",
                                "accn": "0000000001-25-000001",
                            }
                        ]
                    },
                }
            }
        }
    }


def test_ingest_is_idempotent(tmp_path):
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()
    client = FakeSecClient()

    first_company_id = ingest_company(db, client, "1")
    second_company_id = ingest_company(db, client, "1")

    assert first_company_id == second_company_id
    with db.connect() as conn:
        assert conn.execute("SELECT count(*) AS c FROM companies").fetchone()["c"] == 1
        assert conn.execute("SELECT count(*) AS c FROM filings").fetchone()["c"] == 1
        assert conn.execute("SELECT count(*) AS c FROM raw_financial_facts").fetchone()["c"] == 1
        assert conn.execute("SELECT count(*) AS c FROM canonical_financial_facts").fetchone()["c"] == 1


def test_import_local_uses_file_manifest(tmp_path):
    submissions_path = tmp_path / "CIK0000000001-submissions.json"
    facts_path = tmp_path / "CIK0000000001-companyfacts.json"
    submissions_path.write_text(json.dumps(fixture_submissions()))
    facts_path.write_text(json.dumps(fixture_facts()))
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()

    company_id = import_company_from_files(db, submissions_path, facts_path)

    assert company_id == 1
    with db.connect() as conn:
        sources = [
            row["source_url"]
            for row in conn.execute("SELECT source_url FROM ingestion_manifest ORDER BY source_url").fetchall()
        ]
        assert len(sources) == 2
        assert all(source.startswith("file://") for source in sources)
        assert conn.execute("SELECT count(*) AS c FROM raw_financial_facts").fetchone()["c"] == 1
