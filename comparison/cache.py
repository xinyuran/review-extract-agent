"""Thread-safe SQLite cache for validated review fact extractions."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Iterable, Optional

from .contracts import fingerprint


class FactCache:
    """Persist validated extraction facts keyed by review content, aspects, and backend identity."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS fact_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        self._conn.commit()

    @staticmethod
    def make_key(row: dict, aspects: Iterable[str], backend_identity: dict) -> str:
        return fingerprint({
            "product_id": row["product_id"],
            "review_id": row["review_id"],
            "source": row["source"],
            "text": row["text"],
            "aspects": sorted(set(aspects)),
            "backend": backend_identity,
        })

    def get(self, cache_key: str) -> Optional[list[dict]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM fact_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, cache_key: str, facts: list[dict]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(facts, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """INSERT INTO fact_cache(cache_key, payload_json, created_at)
                   VALUES (?, ?, ?)
                   ON CONFLICT(cache_key) DO UPDATE SET
                       payload_json = excluded.payload_json,
                       created_at = excluded.created_at""",
                (cache_key, payload, now),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "FactCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
