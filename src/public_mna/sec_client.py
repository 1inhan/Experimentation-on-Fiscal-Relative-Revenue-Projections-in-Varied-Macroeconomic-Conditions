from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import Settings


SEC_DATA_BASE = "https://data.sec.gov"
SEC_ARCHIVE_BASE = "https://www.sec.gov/Archives/edgar/data"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"


@dataclass(frozen=True)
class SecResponse:
    url: str
    status_code: int
    content_type: str | None
    content_length: int
    etag: str | None
    last_modified: str | None
    sha256: str
    body: bytes
    from_cache: bool

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class SecClient:
    """Small compliant SEC HTTP client with cache, backoff, and request pacing."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.cache_dir = settings.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request = 0.0
        self._request_count = 0
        self._client = httpx.Client(
            timeout=settings.request_timeout_seconds,
            headers={
                "User-Agent": settings.sec_user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json,text/html,text/plain,*/*",
            },
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def get_json(self, url: str) -> tuple[Any, SecResponse]:
        response = self.get(url)
        return response.json(), response

    def submissions_url(self, cik: str) -> str:
        return f"{SEC_DATA_BASE}/submissions/CIK{format_cik(cik)}.json"

    def company_facts_url(self, cik: str) -> str:
        return f"{SEC_DATA_BASE}/api/xbrl/companyfacts/CIK{format_cik(cik)}.json"

    def filing_index_url(self, cik: str, accession_number: str) -> str:
        accession_plain = accession_number.replace("-", "")
        return f"{SEC_ARCHIVE_BASE}/{int(cik)}/{accession_plain}/"

    def filing_document_url(self, cik: str, accession_number: str, document_name: str) -> str:
        return self.filing_index_url(cik, accession_number) + document_name

    def get(self, url: str, *, use_cache: bool = True) -> SecResponse:
        cache_body, cache_meta = self._cache_paths(url)
        headers: dict[str, str] = {}
        if use_cache and cache_body.exists() and cache_meta.exists():
            meta = json.loads(cache_meta.read_text())
            if meta.get("etag"):
                headers["If-None-Match"] = meta["etag"]
            if meta.get("last_modified"):
                headers["If-Modified-Since"] = meta["last_modified"]

        response = self._request_with_retries(url, headers=headers)
        if response.status_code == 304 and cache_body.exists() and cache_meta.exists():
            meta = json.loads(cache_meta.read_text())
            body = cache_body.read_bytes()
            return SecResponse(
                url=url,
                status_code=304,
                content_type=meta.get("content_type"),
                content_length=len(body),
                etag=meta.get("etag"),
                last_modified=meta.get("last_modified"),
                sha256=hashlib.sha256(body).hexdigest(),
                body=body,
                from_cache=True,
            )

        response.raise_for_status()
        body = response.content
        sha256 = hashlib.sha256(body).hexdigest()
        metadata = {
            "url": url,
            "status_code": response.status_code,
            "content_type": response.headers.get("content-type"),
            "content_length": len(body),
            "etag": response.headers.get("etag"),
            "last_modified": response.headers.get("last-modified"),
            "sha256": sha256,
        }
        if use_cache:
            cache_body.write_bytes(body)
            cache_meta.write_text(json.dumps(metadata, indent=2, sort_keys=True))

        return SecResponse(
            url=url,
            status_code=response.status_code,
            content_type=metadata["content_type"],
            content_length=len(body),
            etag=metadata["etag"],
            last_modified=metadata["last_modified"],
            sha256=sha256,
            body=body,
            from_cache=False,
        )

    def _request_with_retries(self, url: str, *, headers: dict[str, str]) -> httpx.Response:
        delay = 0.5
        last_error: Exception | None = None
        for _ in range(4):
            self._pace()
            self._request_count += 1
            if self._request_count > self.settings.max_sec_requests_per_run:
                raise RuntimeError(
                    f"SEC request budget exceeded: {self.settings.max_sec_requests_per_run} requests per run"
                )
            try:
                response = self._client.get(url, headers=headers)
                if response.status_code in {429, 500, 502, 503, 504}:
                    retry_after = response.headers.get("retry-after")
                    time.sleep(float(retry_after) if retry_after and retry_after.isdigit() else delay)
                    delay *= 2
                    continue
                return response
            except httpx.HTTPError as exc:
                last_error = exc
                time.sleep(delay)
                delay *= 2
        if last_error:
            raise last_error
        return response

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_request
        wait = self.settings.min_request_interval_seconds - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _cache_paths(self, url: str) -> tuple[Path, Path]:
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.body", self.cache_dir / f"{key}.json"


def format_cik(cik: str | int) -> str:
    digits = "".join(ch for ch in str(cik) if ch.isdigit())
    if not digits:
        raise ValueError("CIK must contain digits")
    return digits.zfill(10)
