"""Quality scoring status vs config thresholds."""
from __future__ import annotations

import numpy as np

from src.core.grading_ops import compute_quality


class _StubRegistry:
    def get(self, key):
        return None


def _fundus_stub() -> np.ndarray:
    return np.zeros((128, 128, 3), dtype=np.uint8)


def _patch_heuristic_scores(monkeypatch, score: float) -> None:
    monkeypatch.setattr(
        "src.core.grading_ops.assess_fundus_plausibility",
        lambda img: (True, "", None),
    )
    monkeypatch.setattr("src.core.grading_ops.get_registry", lambda: _StubRegistry())
    monkeypatch.setattr("src.quality.focus.compute_focus_score", lambda g: score)
    monkeypatch.setattr("src.quality.illumination.compute_illumination_score", lambda g: score)
    monkeypatch.setattr("src.quality.fov.compute_fov_score", lambda g: score)
    monkeypatch.setattr("src.quality.contrast.compute_contrast_score", lambda g: score)
    monkeypatch.setattr("src.quality.artifact_detection.compute_artifact_level", lambda g: 0.0)
    monkeypatch.setattr(
        "src.core.grading_ops.quality_runtime_options",
        lambda cfg=None: {"accept_threshold": 50.0, "borderline_threshold": 40.0},
    )


def test_compute_quality_borderline_review(monkeypatch):
    _patch_heuristic_scores(monkeypatch, 45.0)
    out = compute_quality(_fundus_stub())
    assert out["overall"] == 45.0
    assert out["label"] == "BORDERLINE"
    assert out["status"] == "REVIEW"


def test_compute_quality_below_borderline_reject(monkeypatch):
    _patch_heuristic_scores(monkeypatch, 35.0)
    out = compute_quality(_fundus_stub())
    assert out["label"] == "BAD"
    assert out["status"] == "REJECT"