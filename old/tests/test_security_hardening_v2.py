"""Security hardening: API key compare, report confinement, delete, and audit."""
from __future__ import annotations

import importlib
import json
import logging
import sqlite3
import sys
import threading

import hmac
import pytest
from fastapi import HTTPException

from src.db.audit_log import append_screening_audit
from src.db.screening_db import ScreeningDB


def _sample_result(screening_id: str, **patient_extra):
    patient = {"patient_id": "P-1", "patient_name": "ShouldNotLeak"}
    patient.update(patient_extra)
    return {
        "screening_id": screening_id,
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "patient": patient,
        "summary": {
            "grade": 2,
            "grade_name": "Moderate",
            "confidence": 0.8,
            "decision": "REFER",
            "quality": 90,
            "ood": "low",
            "model_version": "v1",
        },
        "grading": {"p_referable": 0.7},
    }


def test_require_api_key_uses_compare_digest(client, monkeypatch):
    import backend.main as main_mod

    monkeypatch.setenv("RETINASCAN_API_KEY", "secret-key")
    calls = []
    real_compare = hmac.compare_digest

    def _spy(left, right):
        calls.append((left, right))
        return real_compare(left, right)

    monkeypatch.setattr(main_mod.hmac, "compare_digest", _spy)
    denied = client.get("/api/stats", headers={"X-API-Key": "wrong-key!"})
    assert denied.status_code == 401
    assert calls
    assert calls[0] == (b"wrong-key!", b"secret-key")

    allowed = client.get("/api/stats", headers={"X-API-Key": "secret-key"})
    assert allowed.status_code == 200


def test_security_headers_on_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "no-referrer"
    csp = res.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert "style-src 'self'" in csp
    assert "img-src 'self' data:" in csp


def test_report_download_confines_path(tmp_path, monkeypatch):
    import backend.main as main_mod

    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(main_mod, "REPORT_DIR", reports)
    inside = reports / "ok.pdf"
    inside.write_bytes(b"%PDF")
    assert main_mod._resolve_report_download(str(inside)) == inside.resolve()
    assert main_mod._resolve_report_download("ok.pdf") == inside.resolve()

    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"%PDF")
    with pytest.raises(HTTPException) as exc:
        main_mod._resolve_report_download(str(outside))
    assert exc.value.status_code == 400

    with pytest.raises(HTTPException) as escaped:
        main_mod._resolve_report_download("../secret.pdf")
    assert escaped.value.status_code == 400


def test_download_report_rejects_path_outside_reports(client, monkeypatch, tmp_path):
    import backend.main as main_mod

    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(main_mod, "REPORT_DIR", reports)
    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(
        main_mod.db,
        "get_screening",
        lambda screening_id: {"screening_id": screening_id, "report_path": str(outside)},
    )
    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)
    res = client.get("/api/screenings/RS-OUT/report")
    assert res.status_code == 400


def test_delete_screening_removes_row_files_and_audits(client, monkeypatch, tmp_path):
    import backend.main as main_mod

    artifacts = tmp_path / "artifacts"
    reports = tmp_path / "reports"
    artifacts.mkdir()
    reports.mkdir()
    monkeypatch.setattr(main_mod, "ARTIFACT_DIR", artifacts)
    monkeypatch.setattr(main_mod, "REPORT_DIR", reports)
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr("src.db.audit_log.DEFAULT_AUDIT_PATH", audit_path)
    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)

    screening_id = "RS-DEL-1"
    pdf = reports / f"{screening_id}.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    art = artifacts / screening_id
    art.mkdir()
    (art / "fundus.jpg").write_bytes(b"jpg")

    db = ScreeningDB(tmp_path / "delete.db")
    db.save_screening(_sample_result(screening_id, laterality="OD", encounter_id="E-1"), report_path=str(pdf))
    monkeypatch.setattr(main_mod, "db", db)

    res = client.delete(f"/api/screenings/{screening_id}")
    assert res.status_code == 200
    assert res.json()["deleted"] is True
    assert db.get_screening(screening_id) is None
    assert not art.exists()
    assert not pdf.exists()

    lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["event_type"] == "delete"
    assert lines[-1]["screening_id"] == screening_id
    assert "patient_name" not in lines[-1]
    assert "clinical_notes" not in lines[-1]
    assert "ShouldNotLeak" not in audit_path.read_text(encoding="utf-8")


def test_audit_endpoint_shape_strips_phi(client, monkeypatch, tmp_path):
    audit_path = tmp_path / "screenings.jsonl"
    append_screening_audit(
        screening_id="RS-AUD-1",
        patient_id="P-9",
        grade=1,
        decision="ROUTINE",
        timestamp_utc="2026-11-16T10:00:00Z",
        model_version="v1",
        laterality="OS",
        event_type="screen",
        audit_path=audit_path,
    )
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "screening_id": "RS-AUD-2",
                    "patient_id": "P-9",
                    "timestamp_utc": "2026-11-16T11:00:00Z",
                    "grade": 0,
                    "decision": "ROUTINE",
                    "patient_name": "Hidden Name",
                    "clinical_notes": "secret note",
                }
            )
            + "\n"
        )
    monkeypatch.setattr("src.db.audit_log.DEFAULT_AUDIT_PATH", audit_path)
    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)

    res = client.get("/api/audit?limit=200")
    assert res.status_code == 200
    body = res.json()
    assert set(body) >= {"events", "count", "limit"}
    assert body["limit"] == 200
    assert body["count"] == len(body["events"]) == 2
    assert body["events"][0]["event_type"] == "screen"
    assert body["events"][0]["laterality"] == "OS"
    serialized = json.dumps(body)
    assert "patient_name" not in serialized
    assert "clinical_notes" not in serialized
    assert "Hidden Name" not in serialized
    assert "secret note" not in serialized


def test_non_loopback_without_key_requires_auth_and_logs(client, monkeypatch, caplog):
    import backend.main as main_mod

    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)
    app_cfg = dict(main_mod.CONFIG.get("app") or {})
    app_cfg["host"] = "0.0.0.0"
    monkeypatch.setitem(main_mod.CONFIG, "app", app_cfg)

    with caplog.at_level(logging.CRITICAL, logger="backend.main"):
        main_mod._warn_if_public_bind_without_api_key()
    assert any(record.levelno >= logging.CRITICAL for record in caplog.records)
    assert "0.0.0.0" in caplog.text

    denied = client.get("/api/stats")
    assert denied.status_code == 401
    assert client.get("/api/health").status_code == 200


def test_rate_limiter_lock_bounds_concurrent_allows():
    from backend.main import _SlidingWindowRateLimiter

    limiter = _SlidingWindowRateLimiter(20, window_seconds=60)
    assert isinstance(limiter._lock, type(threading.Lock()))
    outcomes = []
    outcomes_lock = threading.Lock()

    def worker():
        local = [limiter.allow("10.0.0.8") for _ in range(10)]
        with outcomes_lock:
            outcomes.extend(local)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(1 for allowed in outcomes if allowed) == 20
    assert sum(1 for allowed in outcomes if not allowed) == 60


def test_schema_migration_adds_columns_and_wal(tmp_path):
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE screenings (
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
                result_json TEXT NOT NULL
            )
            """
        )
        conn.commit()

    ScreeningDB(db_path)
    with sqlite3.connect(db_path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(screenings)")}
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert {"laterality", "encounter_id", "p_referable"} <= columns
    assert str(mode).lower() == "wal"


def test_legacy_backend_app_is_quarantined(monkeypatch):
    monkeypatch.delenv("RETINASCAN_ALLOW_LEGACY_APP", raising=False)
    sys.modules.pop("backend.app", None)
    with pytest.raises(RuntimeError, match="backend.main:app"):
        importlib.import_module("backend.app")
    sys.modules.pop("backend.app", None)


def test_drift_empty_below_30_and_psi_when_windows_differ(client, monkeypatch, tmp_path):
    import backend.main as main_mod

    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)
    db = ScreeningDB(tmp_path / "drift.db")
    monkeypatch.setattr(main_mod, "db", db)

    early = client.get("/api/drift")
    assert early.status_code == 200
    empty = early.json()
    assert empty["available"] is False
    assert empty["total"] == 0
    assert empty["label"] == "local sample drift research metric"
    assert empty["psi_grade"] is None

    for index in range(60):
        grade = 0 if index < 30 else 4
        db.save_screening(
            {
                "screening_id": f"RS-DRIFT-{index:02d}",
                "timestamp_utc": f"2026-01-01T00:{index:02d}:00+00:00",
                "patient": {"patient_id": f"P-{index}"},
                "summary": {
                    "grade": grade,
                    "grade_name": "grade",
                    "decision": "ROUTINE" if grade == 0 else "REFER",
                    "model_version": "v1",
                },
            }
        )

    res = client.get("/api/drift")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is True
    assert body["total"] == 60
    assert body["label"] == "local sample drift research metric"
    assert body["recent"]["count"] == 50
    assert body["previous"]["count"] == 10
    assert body["psi_grade"] is not None
    assert body["psi_grade"] > 0
    assert "by_decision" in body["recent"]
    assert "by_grade" in body["previous"]
