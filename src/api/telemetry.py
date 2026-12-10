"""Lightweight SQLite telemetry store for logging conversions and user feedback."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TelemetryStore:
    """Stores every API conversion and 👍/👎 user rating in a local SQLite database."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS conversions (
                    job_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    input_width INTEGER NOT NULL,
                    input_height INTEGER NOT NULL,
                    grid_size INTEGER NOT NULL,
                    num_colors INTEGER NOT NULL,
                    dither_strength REAL NOT NULL,
                    runtime_ms REAL NOT NULL,
                    ssim REAL,
                    mean_delta_e REAL,
                    user_rating TEXT,
                    feedback_note TEXT,
                    feedback_at TEXT
                )
                """
            )

    def log_conversion(
        self,
        *,
        mode: str,
        model_version: str,
        input_width: int,
        input_height: int,
        grid_size: int,
        num_colors: int,
        dither_strength: float,
        runtime_ms: float,
        ssim: float | None = None,
        mean_delta_e: float | None = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO conversions (
                    job_id, created_at, mode, model_version,
                    input_width, input_height, grid_size, num_colors,
                    dither_strength, runtime_ms, ssim, mean_delta_e
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    now,
                    mode,
                    model_version,
                    input_width,
                    input_height,
                    grid_size,
                    num_colors,
                    dither_strength,
                    round(runtime_ms, 2),
                    round(ssim, 4) if ssim is not None else None,
                    round(mean_delta_e, 3) if mean_delta_e is not None else None,
                ),
            )
        return job_id

    def record_feedback(
        self,
        job_id: str,
        rating: str,
        note: str | None = None,
    ) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as con:
            cur = con.execute(
                """
                UPDATE conversions
                SET user_rating = ?, feedback_note = ?, feedback_at = ?
                WHERE job_id = ?
                """,
                (rating, note, now, job_id),
            )
            return cur.rowcount > 0

    def get_summary_stats(self) -> dict[str, Any]:
        with self._connect() as con:
            total = con.execute("SELECT COUNT(*) FROM conversions").fetchone()[0]
            rows = con.execute(
                """
                SELECT
                    mode,
                    model_version,
                    COUNT(*) AS n_jobs,
                    ROUND(AVG(runtime_ms), 2) AS avg_runtime_ms,
                    ROUND(AVG(ssim), 4) AS avg_ssim,
                    SUM(CASE WHEN user_rating = 'up' THEN 1 ELSE 0 END) AS thumbs_up,
                    SUM(CASE WHEN user_rating = 'down' THEN 1 ELSE 0 END) AS thumbs_down
                FROM conversions
                GROUP BY mode, model_version
                ORDER BY n_jobs DESC
                """
            ).fetchall()

        return {
            "total_conversions": total,
            "by_mode": [dict(r) for r in rows],
        }
