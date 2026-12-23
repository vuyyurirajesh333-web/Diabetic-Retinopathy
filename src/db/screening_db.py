"""Lightweight SQLite store for screening history (minimal PHI)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.privacy.phi_crypto import (
    decrypt_field,
    decrypt_result_payload,
    encrypt_field,
    encrypt_result_payload,
    encryption_active,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "data" / "db" / "screenings.db"

SCREENING_CSV_COLUMNS: Tuple[str, ...] = (
    "screening_id",
    "created_at",
    "patient_id",
    "laterality",
    "encounter_id",
    "grade",
    "grade_name",
    "confidence",
    "p_referable",
    "decision",
    "quality",
    "ood",
    "model_version",
)

_OPTIONAL_COLUMNS = (
    ("laterality", "TEXT"),
    ("encounter_id", "TEXT"),
    ("p_referable", "REAL"),
)


def _as_optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def extract_p_referable(result: Dict[str, Any]) -> Optional[float]:
    """P(referable DR) from grading or summary, else the sum of P(grade >= 2)."""
    if not isinstance(result, dict):
        return None
    grading = result.get("grading") if isinstance(result.get("grading"), dict) else {}
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    for source in (grading, summary):
        if source.get("p_referable") is not None:
            parsed = _as_optional_float(source.get("p_referable"))
            if parsed is not None:
                return parsed
    probs = grading.get("probabilities")
    if hasattr(probs, "tolist"):
        probs = probs.tolist()
    if isinstance(probs, (list, tuple)) and len(probs) >= 3:
        try:
            return float(sum(float(p) for p in list(probs)[2:]))
        except (TypeError, ValueError):
            return None
    return None


def _clean_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class ScreeningDB:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or DEFAULT_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _enable_wal(self) -> None:
        """Turn on WAL outside a transaction so SQLite accepts the mode change."""
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
        finally:
            conn.close()

    def _migrate_columns(self, conn: sqlite3.Connection) -> None:
        existing = {row[1] for row in conn.execute("PRAGMA table_info(screenings)")}
        for name, decl in _OPTIONAL_COLUMNS:
            if name not in existing:
                conn.execute(f"ALTER TABLE screenings ADD COLUMN {name} {decl}")

    def _init_schema(self):
        self._enable_wal()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS screenings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    screening_id TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    patient_id TEXT,
                    patient_name TEXT,
                    age INTEGER,
                    gender TEXT,
                    clinical_notes TEXT,
                    grade INTEGER,
                    grade_name TEXT,
                    confidence REAL,
                    uncertainty TEXT,
                    ood TEXT,
                    domain_shift TEXT,
                    quality REAL,
                    decision TEXT,
                    model_version TEXT,
                    image_path TEXT,
                    report_path TEXT,
                    laterality TEXT,
                    encounter_id TEXT,
                    p_referable REAL,
                    result_json TEXT NOT NULL
                )
                """
            )
            self._migrate_columns(conn)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    screening_id TEXT PRIMARY KEY,
                    reviewed_at TEXT NOT NULL,
                    reviewer TEXT,
                    model_grade INTEGER,
                    reviewer_grade INTEGER,
                    outcome TEXT NOT NULL,
                    comment TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_screenings_created ON screenings(created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_screenings_patient ON screenings(patient_id)"
            )
            conn.commit()

    def save_screening(
        self,
        result: Dict[str, Any],
        image_path: Optional[str] = None,
        report_path: Optional[str] = None,
        result_for_storage: Optional[Dict[str, Any]] = None,
    ) -> str:
        patient = result.get("patient") or {}
        summary = result.get("summary") or {}
        payload = result_for_storage if result_for_storage is not None else _strip_arrays(result)
        payload = encrypt_result_payload(payload)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO screenings (
                    screening_id, created_at, patient_id, patient_name, age, gender,
                    clinical_notes, grade, grade_name, confidence, uncertainty, ood,
                    domain_shift, quality, decision, model_version, image_path,
                    report_path, laterality, encounter_id, p_referable, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["screening_id"],
                    result.get("timestamp_utc") or datetime.now(timezone.utc).isoformat(),
                    patient.get("patient_id"),
                    encrypt_field(patient.get("patient_name")),
                    patient.get("age"),
                    patient.get("gender"),
                    encrypt_field(patient.get("clinical_notes")),
                    summary.get("grade"),
                    summary.get("grade_name"),
                    summary.get("confidence"),
                    summary.get("uncertainty"),
                    summary.get("ood"),
                    summary.get("domain_shift"),
                    summary.get("quality"),
                    summary.get("decision"),
                    summary.get("model_version"),
                    image_path or (result.get("image") or {}).get("path"),
                    report_path,
                    _clean_text(patient.get("laterality")),
                    _clean_text(patient.get("encounter_id")),
                    extract_p_referable(result),
                    json.dumps(payload, default=str),
                ),
            )
            conn.commit()
        return result["screening_id"]

    def list_screenings(self, limit: int = 50, search: Optional[str] = None) -> List[Dict[str, Any]]:
        q = """
            SELECT screening_id, created_at, patient_id, patient_name, age, grade,
                   grade_name, confidence, decision, quality, model_version, report_path,
                   laterality, p_referable,
                   (SELECT outcome FROM reviews r WHERE r.screening_id = screenings.screening_id) AS review
            FROM screenings
        """
        params: list = []
        if search:
            like = f"%{search}%"
            if encryption_active():
                q += " WHERE patient_id LIKE ? OR screening_id LIKE ?"
                params.extend([like, like])
            else:
                q += " WHERE patient_id LIKE ? OR patient_name LIKE ? OR screening_id LIKE ?"
                params.extend([like, like, like])
        q += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(q, params).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            row = dict(r)
            row["patient_name"] = decrypt_field(row.get("patient_name"))
            out.append(row)
        return out

    def get_screening(self, screening_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM screenings WHERE screening_id = ?", (screening_id,)
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["patient_name"] = decrypt_field(data.get("patient_name"))
        data["clinical_notes"] = decrypt_field(data.get("clinical_notes"))
        data["result"] = decrypt_result_payload(json.loads(data["result_json"]))
        return data

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM screenings").fetchone()["c"]
            by_grade = conn.execute(
                "SELECT grade, COUNT(*) AS c FROM screenings GROUP BY grade ORDER BY grade"
            ).fetchall()
            by_decision = conn.execute(
                "SELECT decision, COUNT(*) AS c FROM screenings GROUP BY decision"
            ).fetchall()
            recent = conn.execute(
                "SELECT created_at FROM screenings ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        return {
            "total_screenings": total,
            "by_grade": {str(r["grade"]): r["c"] for r in by_grade if r["grade"] is not None},
            "by_decision": {r["decision"]: r["c"] for r in by_decision if r["decision"]},
            "last_screening_at": recent["created_at"] if recent else None,
        }

    def save_review(self, screening_id: str, outcome: str, model_grade: Optional[int],
                    reviewer_grade: Optional[int], reviewer: Optional[str], comment: Optional[str]) -> Dict[str, Any]:
        """One human review per screening. Saving again replaces the earlier one."""
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?)",
                (screening_id, datetime.now(timezone.utc).isoformat(), encrypt_field(_clean_text(reviewer)),
                 model_grade, reviewer_grade, outcome, encrypt_field(_clean_text(comment))),
            )
            conn.commit()
        return self.get_review(screening_id)

    def get_review(self, screening_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM reviews WHERE screening_id = ?", (screening_id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        data["reviewer"] = decrypt_field(data["reviewer"])
        data["comment"] = decrypt_field(data["comment"])
        return data

    def review_stats(self) -> Dict[str, Any]:
        """How often people agreed with the model, on the reviews saved here."""
        with self._connect() as conn:
            rows = conn.execute("SELECT outcome, model_grade, reviewer_grade FROM reviews").fetchall()
        graded = [r for r in rows if r["model_grade"] is not None and r["reviewer_grade"] is not None]
        return {
            "reviewed": len(rows),
            "graded_by_both": len(graded),
            "same_grade": sum(r["model_grade"] == r["reviewer_grade"] for r in graded),
            "model_too_low": sum(r["model_grade"] < r["reviewer_grade"] for r in graded),
            "model_too_high": sum(r["model_grade"] > r["reviewer_grade"] for r in graded),
            "ungradable": sum(r["outcome"] == "ungradable" for r in rows),
        }

    def update_report_path(self, screening_id: str, report_path: str):
        with self._connect() as conn:
            conn.execute(
                "UPDATE screenings SET report_path = ? WHERE screening_id = ?",
                (report_path, screening_id),
            )
            conn.commit()

    def delete_screening(self, screening_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM reviews WHERE screening_id = ?", (screening_id,))
            cur = conn.execute(
                "DELETE FROM screenings WHERE screening_id = ?",
                (screening_id,),
            )
            conn.commit()
            return cur.rowcount > 0

    def export_csv_rows(self) -> List[Dict[str, Any]]:
        """Rows for CSV export. Never includes patient_name or clinical_notes."""
        selected = ", ".join(SCREENING_CSV_COLUMNS)
        query = f"""
            SELECT {selected}, result_json
            FROM screenings
            ORDER BY created_at DESC, id DESC
        """
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        exported: List[Dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            raw_json = data.pop("result_json", None)
            parsed: Dict[str, Any] = {}
            if raw_json:
                try:
                    loaded = json.loads(raw_json)
                except (json.JSONDecodeError, TypeError):
                    loaded = None
                if isinstance(loaded, dict):
                    parsed = decrypt_result_payload(loaded)
            patient = parsed.get("patient") if isinstance(parsed.get("patient"), dict) else {}
            if not data.get("laterality"):
                data["laterality"] = patient.get("laterality")
            if not data.get("encounter_id"):
                data["encounter_id"] = patient.get("encounter_id")
            if data.get("p_referable") is None:
                data["p_referable"] = extract_p_referable(parsed)
            exported.append({key: data.get(key) for key in SCREENING_CSV_COLUMNS})
        return exported

    def outcome_sample(self, window: int = 50) -> Dict[str, Any]:
        """Newest ``window`` outcomes, then the ``window`` before that."""
        window = max(1, int(window))
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) AS c FROM screenings").fetchone()["c"])
            rows = conn.execute(
                """
                SELECT grade, decision
                FROM screenings
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (window * 2,),
            ).fetchall()
        items = [{"grade": row["grade"], "decision": row["decision"]} for row in rows]
        return {
            "total": total,
            "recent": items[:window],
            "previous": items[window : window * 2],
        }


def _strip_arrays(obj: Any) -> Any:
    """Remove large numpy arrays / images from JSON storage."""
    import numpy as np

    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in {
                "display_bgr",
                "vis_bgr",
                "vessel_mask",
                "disc_mask",
                "combined_lesion_mask",
                "vessel_overlay",
                "lesion_overlay",
                "disc_overlay",
                "anatomy_overlay",
                "red_free",
                "lesion_masks",
                "heatmap",
                "heatmap_color",
                "overlay",
                "cache_image",
                "full",
            }:
                continue
            if k == "visuals":
                out[k] = {"note": "Image arrays omitted from database storage."}
                continue
            if k == "explainability" and isinstance(v, dict):
                out[k] = {
                    "available": v.get("available"),
                    "method": v.get("method"),
                    "note": v.get("note"),
                    "target_class": v.get("target_class"),
                }
                continue
            if k == "image" and isinstance(v, dict):
                out[k] = {"path": v.get("path"), "shape": v.get("shape")}
                continue
            out[k] = _strip_arrays(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_strip_arrays(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist() if obj.size <= 32 else f"<ndarray shape={obj.shape}>"
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj
