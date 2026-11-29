from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


class AnalyticsService:
    """Store non-identifying request metadata only; uploaded images are never stored."""

    def __init__(self, database: str | Path) -> None:
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                model TEXT NOT NULL, mode TEXT NOT NULL, predicted_class TEXT,
                confidence REAL, inference_ms REAL, status TEXT NOT NULL
            )""")

    def _connect(self):
        return sqlite3.connect(self.database)

    def record(self, model: str, mode: str, result: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO predictions(model,mode,predicted_class,confidence,inference_ms,status) VALUES(?,?,?,?,?,?)",
                         (model, mode, result.get("predicted_class"), result.get("confidence"),
                          result.get("inference_ms_per_image"), result.get("status", "error")))

    def records(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM predictions")
