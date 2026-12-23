"""Tests for GET /api/ready (grading model readiness)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch


def _registry_with_summary(summary: dict) -> MagicMock:
    reg = MagicMock()
    reg.summary.return_value = summary
    return reg


def test_ready_true_when_grading_loaded(client):
    reg = _registry_with_summary({"grading": "loaded", "quality": "loaded"})
    with patch("backend.main.get_registry", return_value=reg):
        res = client.get("/api/ready")
    assert res.status_code == 200
    body = res.json()
    assert body["ready"] is True
    assert body["grading"] == "loaded"
    assert body["models"]["grading"] == "loaded"


def test_ready_false_when_grading_missing(client):
    reg = _registry_with_summary(
        {"grading": "missing: grading_fusion.pth", "quality": "loaded"}
    )
    with patch("backend.main.get_registry", return_value=reg):
        res = client.get("/api/ready")
    assert res.status_code == 200
    body = res.json()
    assert body["ready"] is False
    assert "missing" in body["grading"]


def test_ready_true_when_grading_loaded_with_checkpoint_name(client):
    reg = _registry_with_summary(
        {"grading": "loaded (grading_fusion.pth)", "quality": "loaded"}
    )
    with patch("backend.main.get_registry", return_value=reg):
        res = client.get("/api/ready")
    assert res.status_code == 200
    body = res.json()
    assert body["ready"] is True
    assert body["grading"] == "loaded (grading_fusion.pth)"


def test_ready_false_when_grading_error(client):
    reg = _registry_with_summary({"grading": "error: corrupt checkpoint"})
    with patch("backend.main.get_registry", return_value=reg):
        res = client.get("/api/ready")
    body = res.json()
    assert body["ready"] is False