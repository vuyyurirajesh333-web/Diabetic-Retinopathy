"""Unit tests for upload validation, plausibility heuristics, and health API."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.image_utils import assess_fundus_plausibility, validate_upload


def _png_bytes_from_array(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def test_validate_upload_rejects_tiny_image():
    tiny = np.zeros((32, 32, 3), dtype=np.uint8)
    data = _png_bytes_from_array(tiny)
    ok, msg = validate_upload("tiny.png", data)
    assert not ok
    assert "too low" in msg.lower()


def test_validate_upload_rejects_empty_data():
    ok, msg = validate_upload("empty.png", b"")
    assert not ok
    assert "empty" in msg.lower()


def test_validate_upload_rejects_non_image_extension():
    ok, msg = validate_upload("notes.txt", b"not an image")
    assert not ok
    assert "unsupported" in msg.lower() or "format" in msg.lower()


def test_assess_fundus_plausibility_rejects_blank_black_image():
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    plausible, reason, score = assess_fundus_plausibility(black)
    assert not plausible
    assert score == 0.0
    assert "black" in reason.lower() or "blank" in reason.lower()


def test_health_returns_200(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body.get("status") == "ok"
    assert "model_version" in body
    assert "disclaimer" in body