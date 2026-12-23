"""Tests for GET /api/evaluation."""
from __future__ import annotations

import json
from pathlib import Path


def test_evaluation_available(client, monkeypatch, tmp_path):
    metrics = {
        "accuracy": 0.8,
        "cohen_kappa": 0.75,
        "confusion_matrix": [[1, 0], [0, 1]],
        "classification_report": {},
        "referable_dr_metrics": {"sensitivity": 0.9, "specificity": 0.85},
        "wilson_intervals": {
            "referable_sensitivity": {
                "successes": 9,
                "n": 10,
                "point": 0.9,
                "lower": 0.6,
                "upper": 0.98,
            }
        },
        "per_class_wilson_recall": {"0": {"point": 1.0, "lower": 0.5, "upper": 1.0}},
        "calibration": {"ece": None, "note": "ECE requires per-image probabilities."},
        "metadata": {
            "n_samples": 10,
            "validation_scope": "INTERNAL_HOLDOUT",
            "note": "test note",
        },
    }
    path = tmp_path / "external_metrics.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")

    import backend.main as m

    monkeypatch.setattr(m, "ROOT", tmp_path.parent)
    # Place file where endpoint expects: ROOT/outputs/external_metrics.json
    out = tmp_path.parent / "outputs"
    out.mkdir(exist_ok=True)
    (out / "external_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    res = client.get("/api/evaluation")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is True
    assert body["accuracy"] == 0.8
    assert body["validation_scope"] == "INTERNAL_HOLDOUT"
    assert body["wilson_intervals"]["referable_sensitivity"]["point"] == 0.9
    assert body["per_class_wilson_recall"]["0"]["point"] == 1.0
    assert body["calibration"]["ece"] is None


def test_evaluation_missing(client, monkeypatch, tmp_path):
    import backend.main as m

    monkeypatch.setattr(m, "ROOT", tmp_path)
    (tmp_path / "outputs").mkdir(exist_ok=True)
    res = client.get("/api/evaluation")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is False
