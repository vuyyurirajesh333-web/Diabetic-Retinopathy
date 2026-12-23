"""Unit tests for neovascularization heuristic helpers."""
from __future__ import annotations

import cv2
import numpy as np

from src.core.nv_estimation import (
    _count_nv_components,
    estimate_nv_heuristic_v1,
    estimate_neovascularization,
)


def _blank_fundus(h: int = 256, w: int = 256) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 2), h // 3, (40, 80, 40), -1)
    return img


def test_heuristic_nv_zero_on_uniform_vessel_field():
    img = _blank_fundus()
    vessel_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.circle(vessel_mask, (128, 128), 90, 255, 6)
    disc = (128, 128, 35)
    est = estimate_nv_heuristic_v1(img, vessel_mask, disc=disc)
    assert est.method == "heuristic_v1"
    assert est.available
    assert est.count == 0


def test_count_nv_components_on_synthetic_mask():
    mask = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(mask, (40, 64), 11, 255, -1)
    cv2.circle(mask, (88, 64), 11, 255, -1)
    cv2.circle(mask, (64, 44), 6, 255, -1)
    total, high, medium, low = _count_nv_components(mask)
    assert total == 3
    assert high >= 1
    assert medium + low >= 1


def test_heuristic_nv_merges_hemorrhage_overlap():
    img = _blank_fundus()
    vessel_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    disc = (128, 128, 30)
    he_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.circle(he_mask, (170, 128), 14, 255, -1)
    est = estimate_nv_heuristic_v1(img, vessel_mask, disc=disc, hemorrhage_mask=he_mask)
    assert est.method == "heuristic_v1"


def test_estimate_neovascularization_without_model_uses_heuristic():
    img = _blank_fundus()
    vessel_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    est = estimate_neovascularization(img, vessel_mask, disc=(128, 128, 30))
    assert est.method == "heuristic_v1"
    assert "heuristic" in est.note.lower()


def test_mock_unet_nv_path():
    img = _blank_fundus()
    h, w = img.shape[:2]
    vessel_mask = np.zeros((h, w), dtype=np.uint8)

    def fake_unet(_model, _img, threshold=0.5):
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (128, 80), 12, 255, -1)
        return mask

    est = estimate_neovascularization(
        img,
        vessel_mask,
        disc=(128, 128, 30),
        nv_model=object(),
        unet_predict_fn=fake_unet,
    )
    assert est.method == "nv_unet"
    assert est.count >= 1