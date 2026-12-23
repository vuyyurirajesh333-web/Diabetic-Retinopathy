"""Unit tests for append-only screening audit log."""
from __future__ import annotations

import json

from src.db.audit_log import append_screening_audit


def test_append_screening_audit_jsonl(tmp_path):
    audit_path = tmp_path / "screenings.jsonl"
    append_screening_audit(
        screening_id="RS-AUDIT-1",
        patient_id="P-001",
        grade=2,
        decision="ROUTINE FOLLOW-UP",
        client_ip="127.0.0.1",
        timestamp_utc="2026-11-16T10:00:00Z",
        audit_path=audit_path,
    )
    append_screening_audit(
        screening_id="RS-AUDIT-2",
        patient_id="P-002",
        grade=0,
        decision="HUMAN REVIEW",
        audit_path=audit_path,
    )

    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert first == {
        "screening_id": "RS-AUDIT-1",
        "patient_id": "P-001",
        "timestamp_utc": "2026-11-16T10:00:00Z",
        "grade": 2,
        "decision": "ROUTINE FOLLOW-UP",
        "client_ip": "127.0.0.1",
    }
    assert "patient_name" not in first
    assert "clinical_notes" not in first

    second = json.loads(lines[1])
    assert second["screening_id"] == "RS-AUDIT-2"
    assert "client_ip" not in second