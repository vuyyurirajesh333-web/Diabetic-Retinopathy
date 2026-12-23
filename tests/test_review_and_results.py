"""Clinician review and the accuracy endpoint."""
import json

import pytest

from src.db.screening_db import ScreeningDB


@pytest.fixture
def saved(client, monkeypatch, tmp_path):
    import backend.main as m

    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)
    monkeypatch.setattr("src.db.audit_log.DEFAULT_AUDIT_PATH", tmp_path / "audit.jsonl")
    db = ScreeningDB(tmp_path / "a.db")
    monkeypatch.setattr(m, "db", db)
    for i, g in enumerate((2, None)):
        db.save_screening({"screening_id": f"RS-{i}", "patient": {"patient_id": "P"}, "summary": {"grade": g, "decision": "HUMAN REVIEW"}, "grading": {}})
    return client


def test_review_is_saved_shown_and_counted(saved):
    r = saved.post("/api/screenings/RS-0/review", data={"outcome": "change", "grade": "3", "reviewer": "Dr T", "comment": "more bleeds"})
    assert r.status_code == 200 and r.json()["reviewer_grade"] == 3
    assert saved.get("/api/screenings/RS-0").json()["review"]["comment"] == "more bleeds"
    assert saved.get("/api/stats").json()["reviews"]["model_too_low"] == 1
    assert {s["screening_id"]: s["review"] for s in saved.get("/api/screenings").json()["screenings"]}["RS-0"] == "change"


@pytest.mark.parametrize("sid,data,code", [("RS-0", {"outcome": "nonsense"}, 400), ("RS-0", {"outcome": "change"}, 400), ("RS-0", {"outcome": "change", "grade": "9"}, 422),
                                           ("RS-1", {"outcome": "agree"}, 400), ("none", {"outcome": "agree"}, 404)])
def test_bad_reviews_are_refused(saved, sid, data, code):
    assert saved.post(f"/api/screenings/{sid}/review", data=data).status_code == code


def test_deleting_a_record_deletes_its_review(saved):
    import backend.main as m

    saved.post("/api/screenings/RS-0/review", data={"outcome": "agree"})
    m.db.delete_screening("RS-0")
    assert m.db.get_review("RS-0") is None


def test_accuracy_reads_only_measured_files(client, monkeypatch, tmp_path):
    import backend.main as m

    monkeypatch.setattr(m, "ROOT", tmp_path)
    assert client.get("/api/evaluation").json()["available"] is False
    folder = tmp_path / "outputs/evaluation"
    folder.mkdir(parents=True)
    (folder / "test_metrics.json").write_text(json.dumps({"n": 5, "model_version": "other", "workflow": {"missed_referable_ids": ["x"]}}))
    body = client.get("/api/evaluation").json()
    assert body["available"] and body["matches_current_model"] is False
    assert "missed_referable_ids" not in body["results"]["test_metrics"]["workflow"]
