"""SQLite store for sequential batch screening jobs."""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "data" / "db" / "batches.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BatchJobStore:
    """Jobs and per-image items. Opens a new connection per call."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or DEFAULT_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._enable_wal()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _enable_wal(self) -> None:
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    total INTEGER NOT NULL,
                    done INTEGER NOT NULL,
                    failed INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    filename TEXT,
                    patient_id TEXT,
                    laterality TEXT,
                    status TEXT NOT NULL,
                    screening_id TEXT,
                    error TEXT,
                    FOREIGN KEY (job_id) REFERENCES jobs(id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_job_items_job ON job_items(job_id, id)"
            )
            conn.commit()

    def create_job(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            raise ValueError("A batch job needs at least one item.")
        job_id = uuid.uuid4().hex
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, status, created_at, total, done, failed)
                VALUES (?, 'queued', ?, ?, 0, 0)
                """,
                (job_id, _utc_now(), len(items)),
            )
            conn.executemany(
                """
                INSERT INTO job_items (
                    job_id, filename, patient_id, laterality, status, screening_id, error
                ) VALUES (?, ?, ?, ?, 'queued', NULL, NULL)
                """,
                [
                    (
                        job_id,
                        item.get("filename"),
                        item.get("patient_id"),
                        item.get("laterality"),
                    )
                    for item in items
                ],
            )
            conn.commit()
        job = self.get_job(job_id)
        if job is None:
            raise RuntimeError("Batch job was not stored.")
        return job

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if job is None:
                return None
            rows = conn.execute(
                "SELECT * FROM job_items WHERE job_id = ? ORDER BY id",
                (job_id,),
            ).fetchall()
        payload = dict(job)
        payload["items"] = [dict(row) for row in rows]
        return payload

    def set_job_status(self, job_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))
            conn.commit()

    def set_item_status(self, item_id: int, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE job_items SET status = ? WHERE id = ?", (status, item_id))
            conn.commit()

    def finish_item(
        self,
        item_id: int,
        *,
        status: str,
        screening_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        if status not in {"done", "failed"}:
            raise ValueError("finish_item status must be done or failed.")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT job_id FROM job_items WHERE id = ?", (item_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown batch item {item_id}.")
            job_id = row["job_id"]
            conn.execute(
                """
                UPDATE job_items
                SET status = ?, screening_id = ?, error = ?
                WHERE id = ?
                """,
                (status, screening_id, error, item_id),
            )
            counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed
                FROM job_items
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
            total = int(counts["total"] or 0)
            done = int(counts["done"] or 0)
            failed = int(counts["failed"] or 0)
            job_status = "running"
            if total > 0 and done + failed >= total:
                job_status = "failed" if done == 0 else "done"
            conn.execute(
                "UPDATE jobs SET done = ?, failed = ?, status = ? WHERE id = ?",
                (done, failed, job_status, job_id),
            )
            conn.commit()
