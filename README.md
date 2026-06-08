# Public M&A

An SEC-first public-data research platform that converts company submissions and XBRL facts into source-linked company profiles, canonical financial histories, and deterministic metrics.

This repository implements the first vertical slice from the product specification:

```text
Ticker or CIK
-> CIK resolution
-> SEC submissions
-> SEC Company Facts
-> canonical financial facts
-> deterministic metrics
-> source-linked company profile
```

The safest workflow is local-only import: manually download SEC files in your browser, then let this app analyze those files from disk without making any SEC network requests.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Configuration

SEC requests require an identifying user agent.

```bash
export PUBLIC_MNA_SEC_USER_AGENT="PublicMNAResearch/0.1 your-name your-email@example.com"
```

Optional:

```bash
export PUBLIC_MNA_DB="data/public_mna.sqlite3"
export PUBLIC_MNA_CACHE="data/cache"
export PUBLIC_MNA_MIN_INTERVAL="0.25"
export PUBLIC_MNA_MAX_REQUESTS="50"
```

The default request interval is 0.25 seconds, or at most 4 requests per second from a single process. The default per-run request budget is 50 requests. Both defaults are intentionally below the SEC's published maximum request rate.

## CLI

Initialize the database:

```bash
public-mna init-db
```

Ingest a company by ticker or CIK:

```bash
public-mna ingest AAPL
public-mna ingest 320193
```

Import already-downloaded SEC JSON files without any network requests:

```bash
public-mna import-local \
  --submissions path/to/CIK0000320193-submissions.json \
  --company-facts path/to/CIK0000320193-companyfacts.json
```

Show a source-linked company profile and metrics:

```bash
public-mna profile AAPL
```

Export canonical financial facts or metrics:

```bash
public-mna export-financials AAPL --out exports/aapl_financials.csv
public-mna export-metrics AAPL --out exports/aapl_metrics.csv
```

## Implemented Scope

- SEC ticker/CIK lookup from the official company tickers JSON
- SEC submissions retrieval and filing storage
- SEC Company Facts retrieval and immutable raw fact storage
- SQLite schema for the core canonical model in the spec
- Ingestion manifest with URL, status, headers, content hash, and parser version
- Versioned canonical mappings for core financial metrics
- Deterministic calculations with warnings and lineage
- CSV/JSON-style CLI output
- Unit tests for period classification, normalization, metrics, and ingestion idempotency

## SEC Request Behavior

Use `public-mna import-local` when you want the application to make zero SEC requests. In that mode, the user manually obtains the SEC JSON files and the app only parses local disk files.

For `public-mna ingest AAPL`, the MVP makes only these live SEC HTTP GET requests when the cache is cold:

1. `https://www.sec.gov/files/company_tickers_exchange.json`
2. `https://data.sec.gov/submissions/CIK0000320193.json`
3. `https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json`

It does not download every filing document. The 1,000 filing rows come from the submissions JSON metadata response.

The HTTP client uses:

- Declared `User-Agent`
- Request pacing
- Per-run request budget
- Retries with exponential backoff
- `Retry-After` handling for rate-limit responses
- Local caching
- Conditional requests with `ETag` / `Last-Modified` when available

For local imports, the ingestion manifest stores `file://` source URLs, file timestamps, SHA-256 hashes, parser version, and processing status.

## Known Limitations

- Filing document parsing, risk extraction, transaction pages, and comparable-company scoring are not implemented yet.
- No real-time market prices or trading multiples are calculated.
- Company-extension mappings use conservative label matching only where configured.
- The `ingest` CLI command uses SEC public APIs directly and should be run with a compliant user agent and reasonable cadence. The `import-local` command makes no SEC network requests.
