"""CSV export omits PHI and fills eye fields from stored JSON when needed."""
from __future__ import annotations

import json
import sqlite3

from src.db.screening_db import SCREENING_CSV_COLUMNS, ScreeningDB


def test_csv_content_type_columns_and_api_key(client, monkeypatch, tmp_path):
    import backend.main as main_mod

    db = ScreeningDB(tmp_path / "csv.db")
    db.save_screening(
        {
            "screening_id": "RS-CSV-1",
            "timestamp_utc": "2026-02-02T00:00:00+00:00",
            "patient": {
                "patient_id": "PID-1",
                "patient_name": "ShouldNotLeak",
                "clinical_notes": "NoteShouldNotLeak",
                "laterality": "OD",
                "encounter_id": "ENC-1",
            },
            "summary": {
                "grade": 2,
                "grade_name": "Moderate",
                "confidence": 0.81,
                "decision": "REFER",
                "quality": 88,
                "ood": "low",
                "model_version": "grading_fusion_v1",
            },
            "grading": {"p_referable": 0.42},
        }
    )
    monkeypatch.setattr(main_mod, "db", db)

    monkeypatch.setenv("RETINASCAN_API_KEY", "csv-key")
    assert client.get("/api/screenings.csv").status_code == 401

    res = client.get("/api/screenings.csv", headers={"X-API-Key": "csv-key"})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/csv")
    lines = res.text.splitlines()
    assert lines[0] == ",".join(SCREENING_CSV_COLUMNS)
    assert "patient_name" not in res.text
    assert "clinical_notes" not in res.text
    assert "ShouldNotLeak" not in res.text
    assert "NoteShouldNotLeak" not in res.text
    assert "RS-CSV-1" in lines[1]
    assert "OD" in lines[1]
    assert "ENC-1" in lines[1]
    assert "0.42" in lines[1]


def test_csv_fills_missing_columns_from_result_json(tmp_path):
    db = ScreeningDB(tmp_path / "fallback.db")
    payload = {
        "patient": {
            "patient_id": "PID-2",
            "patient_name": "StillHidden",
            "clinical_notes": "AlsoHidden",
            "laterality": "OS",
            "encounter_id": "ENC-9",
        },
        "grading": {"p_referable": 0.15},
        "summary": {"grade": 1, "decision": "ROUTINE"},
    }
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(
            """
            INSERT INTO screenings (
                screening_id, created_at, patient_id, grade, grade_name, confidence,
                decision, quality, ood, model_version, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "RS-CSV-JSON",
                "2026-03-03T00:00:00+00:00",
                "PID-2",
                1,
                "Mild",
                0.5,
                "ROUTINE",
                70,
                "medium",
                "v1",
                json.dumps(payload),
            ),
        )
        conn.commit()

    rows = db.export_csv_rows()
    assert len(rows) == 1
    row = rows[0]
    assert list(row) == list(SCREENING_CSV_COLUMNS)
    assert row["laterality"] == "OS"
    assert row["encounter_id"] == "ENC-9"
    assert row["p_referable"] == 0.15
    assert "patient_name" not in row
    assert "clinical_notes" not in row
    assert "StillHidden" not in json.dumps(row)
