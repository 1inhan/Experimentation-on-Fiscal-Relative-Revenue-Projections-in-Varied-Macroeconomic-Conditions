from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DB_PATH = Path("data/public_mna.sqlite3")
DEFAULT_CACHE_DIR = Path("data/cache")
DEFAULT_USER_AGENT = "PublicMNAResearch/0.1 contact@example.com"


@dataclass(frozen=True)
class Settings:
    db_path: Path = DEFAULT_DB_PATH
    cache_dir: Path = DEFAULT_CACHE_DIR
    sec_user_agent: str = DEFAULT_USER_AGENT
    request_timeout_seconds: float = 30.0
    min_request_interval_seconds: float = 0.25
    max_sec_requests_per_run: int = 50

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            db_path=Path(os.getenv("PUBLIC_MNA_DB", DEFAULT_DB_PATH)),
            cache_dir=Path(os.getenv("PUBLIC_MNA_CACHE", DEFAULT_CACHE_DIR)),
            sec_user_agent=os.getenv("PUBLIC_MNA_SEC_USER_AGENT", DEFAULT_USER_AGENT),
            request_timeout_seconds=float(os.getenv("PUBLIC_MNA_TIMEOUT", "30")),
            min_request_interval_seconds=float(os.getenv("PUBLIC_MNA_MIN_INTERVAL", "0.25")),
            max_sec_requests_per_run=int(os.getenv("PUBLIC_MNA_MAX_REQUESTS", "50")),
        )
