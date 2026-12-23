"""Batch job store and sequential screening with a mocked pipeline."""
from __future__ import annotations

import cv2
import numpy as np

from src.db.batch_jobs import BatchJobStore
from src.db.screening_db import ScreeningDB


def _png_bytes() -> bytes:
    image = np.full((80, 80, 3), 48, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def _fake_result(patient, screening_id):
    return {
        "screening_id": screening_id,
        "timestamp_utc": "2026-11-16T12:00:00+00:00",
        "patient": patient,
        "summary": {
            "grade": 0,
            "grade_name": "No DR",
            "confidence": 0.9,
            "decision": "ROUTINE FOLLOW-UP",
            "model_version": "test",
        },
        "grading": {},
    }


def test_store_roundtrip(tmp_path):
    store = BatchJobStore(tmp_path / "batches.db")
    job = store.create_job(
        [
            {"filename": "a.png", "patient_id": "P-001", "laterality": "OD"},
            {"filename": "b.png", "patient_id": "P-002", "laterality": "OS"},
        ]
    )
    assert job["status"] == "queued"
    assert job["total"] == 2
    assert job["done"] == 0
    loaded = store.get_job(job["id"])
    assert loaded is not None
    assert [item["patient_id"] for item in loaded["items"]] == ["P-001", "P-002"]
    assert store.get_job("missing") is None


def test_process_batch_job_is_sequential_and_records_failures(tmp_path):
    from backend.batch_routes import process_batch_job

    store = BatchJobStore(tmp_path / "batches.db")
    screening_db = ScreeningDB(tmp_path / "screenings.db")
    job = store.create_job(
        [
            {"filename": "a.png", "patient_id": "P-001", "laterality": "OD"},
            {"filename": "b.png", "patient_id": "P-002", "laterality": "OD"},
        ]
    )
    calls = []

    def fake_run_screening(**kwargs):
        patient = kwargs["patient"]
        calls.append(patient["patient_id"])
        if patient["patient_id"] == "P-002":
            raise RuntimeError("decoder failed")
        image = tmp_path / "a.png"
        image.write_bytes(_png_bytes())
        return _fake_result(patient, "RS-BATCH-OK")

    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(_png_bytes())
    second.write_bytes(_png_bytes())
    prepared = [
        {
            "item_id": job["items"][0]["id"],
            "path": str(first),
            "patient_id": "P-001",
            "laterality": "OD",
            "screening_date": "2026-11-16",
        },
        {
            "item_id": job["items"][1]["id"],
            "path": str(second),
            "patient_id": "P-002",
            "laterality": "OD",
            "screening_date": "2026-11-16",
        },
    ]
    process_batch_job(
        job_id=job["id"],
        store=store,
        screening_db=screening_db,
        prepared=prepared,
        run_screening_fn=fake_run_screening,
    )
    finished = store.get_job(job["id"])
    assert calls == ["P-001", "P-002"]
    assert finished["done"] == 1
    assert finished["failed"] == 1
    assert finished["status"] == "done"
    assert finished["items"][0]["status"] == "done"
    assert finished["items"][0]["screening_id"] == "RS-BATCH-OK"
    assert finished["items"][1]["status"] == "failed"
    assert "decoder failed" in finished["items"][1]["error"]
    assert screening_db.get_screening("RS-BATCH-OK") is not None
    assert not first.exists()
    assert not second.exists()


def test_batch_api_screens_in_order_with_mocked_pipeline(client, monkeypatch, tmp_path):
    import backend.batch_routes as routes
    import backend.main as main_mod

    store = BatchJobStore(tmp_path / "batches.db")
    screening_db = ScreeningDB(tmp_path / "screenings.db")
    calls = []

    def fake_run_screening(**kwargs):
        patient = kwargs["patient"]
        calls.append(patient["patient_id"])
        return _fake_result(patient, f"RS-{patient['patient_id']}")

    class ImmediateThread:
        def __init__(self, target=None, args=(), kwargs=None, daemon=None):
            self._target = target
            self._args = args
            self._kwargs = kwargs or {}

        def start(self):
            self._target(*self._args, **self._kwargs)

    monkeypatch.setattr(routes, "run_screening", fake_run_screening)
    monkeypatch.setattr(routes, "Thread", ImmediateThread)
    main_mod.app.state.batch_store = store
    main_mod.app.state.batch_screening_db = screening_db
    main_mod.app.state.batch_upload_dir = tmp_path / "uploads"
    main_mod.app.state.batch_run_screening = routes._live_run_screening

    monkeypatch.setenv("RETINASCAN_API_KEY", "batch-key")
    png = _png_bytes()
    denied = client.post(
        "/api/batches",
        files=[("files", ("eye.png", png, "image/png"))],
    )
    assert denied.status_code == 401

    created = client.post(
        "/api/batches",
        data={"patient_id_prefix": "CLINIC", "laterality": "OS"},
        files=[
            ("files", ("eye1.png", png, "image/png")),
            ("files", ("eye2.png", png, "image/png")),
        ],
        headers={"X-API-Key": "batch-key"},
    )
    assert created.status_code == 200
    body = created.json()
    assert body["processing"] == "sequential"
    job_id = body["job"]["id"]
    loaded = client.get(f"/api/batches/{job_id}", headers={"X-API-Key": "batch-key"})
    assert loaded.status_code == 200
    job = loaded.json()
    assert calls == ["CLINIC-001", "CLINIC-002"]
    assert job["status"] == "done"
    assert job["done"] == 2
    assert job["failed"] == 0
    assert [item["screening_id"] for item in job["items"]] == [
        "RS-CLINIC-001",
        "RS-CLINIC-002",
    ]
    assert job["items"][0]["laterality"] == "OS"
    assert screening_db.get_screening("RS-CLINIC-001")["patient_id"] == "CLINIC-001"

    missing = client.get("/api/batches/does-not-exist", headers={"X-API-Key": "batch-key"})
    assert missing.status_code == 404

    bad_eye = client.post(
        "/api/batches",
        data={"laterality": "both"},
        files=[("files", ("eye.png", png, "image/png"))],
        headers={"X-API-Key": "batch-key"},
    )
    assert bad_eye.status_code == 400
    assert calls == ["CLINIC-001", "CLINIC-002"]
