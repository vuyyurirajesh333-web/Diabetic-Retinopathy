"""Append-only audit log for screening events (no PHI names or clinical notes)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_PATH = PROJECT_ROOT / "outputs" / "audit" / "screenings.jsonl"

_ALLOWED_FIELDS = frozenset(
    {
        "screening_id",
        "patient_id",
        "timestamp_utc",
        "grade",
        "decision",
        "client_ip",
        "model_version",
        "checkpoint",
        "quality_label",
        "ood_level",
        "p_referable",
        "laterality",
        "encounter_id",
        "event_type",
    }
)
_FORBIDDEN_FIELDS = frozenset({"patient_name", "clinical_notes", "name", "notes"})


def _clean_text(value: Optional[Any]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def append_screening_audit(
    *,
    screening_id: str,
    patient_id: str,
    grade: Optional[int],
    decision: str,
    client_ip: Optional[str] = None,
    timestamp_utc: Optional[str] = None,
    audit_path: Optional[Path] = None,
    model_version: Optional[str] = None,
    checkpoint: Optional[str] = None,
    quality_label: Optional[str] = None,
    ood_level: Optional[str] = None,
    p_referable: Optional[float] = None,
    laterality: Optional[str] = None,
    encounter_id: Optional[str] = None,
    event_type: Optional[str] = None,
) -> None:
    """Append one JSON line.

    Optional clinical-context fields are written only when provided.
    ``event_type`` defaults to ``screen`` when any extended field is set or when
    the caller passes ``event_type``. Callers that only pass the original
    arguments keep the original record shape.

    Names and clinical notes are never accepted.
    """
    path = Path(audit_path or DEFAULT_AUDIT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    record: Dict[str, Any] = {
        "screening_id": str(screening_id),
        "patient_id": str(patient_id).strip(),
        "timestamp_utc": timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "grade": grade,
        "decision": str(decision),
    }
    if client_ip:
        record["client_ip"] = str(client_ip)

    extended = {
        "model_version": _clean_text(model_version),
        "checkpoint": _clean_text(checkpoint),
        "quality_label": _clean_text(quality_label),
        "ood_level": _clean_text(ood_level),
        "laterality": _clean_text(laterality),
        "encounter_id": _clean_text(encounter_id),
    }
    wrote_extended = False
    for key, value in extended.items():
        if value is None:
            continue
        record[key] = value
        wrote_extended = True
    if p_referable is not None:
        record["p_referable"] = float(p_referable)
        wrote_extended = True
    if event_type is not None or wrote_extended:
        record["event_type"] = _clean_text(event_type) or "screen"

    forbidden = set(record) & _FORBIDDEN_FIELDS
    if forbidden:
        raise ValueError(f"Audit record contains disallowed fields: {sorted(forbidden)}")
    extra = set(record) - _ALLOWED_FIELDS
    if extra:
        raise ValueError(f"Audit record contains disallowed fields: {sorted(extra)}")

    line = json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def read_audit_events(limit: int = 200, audit_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return the most recent JSONL audit events, oldest-first within the window.

    ``patient_name`` and ``clinical_notes`` are dropped if a line contains them.
    """
    path = Path(audit_path or DEFAULT_AUDIT_PATH)
    if limit < 1 or not path.is_file():
        return []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    events: List[Dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        for key in list(item):
            if key in _FORBIDDEN_FIELDS:
                item.pop(key, None)
        events.append(item)
    return events
