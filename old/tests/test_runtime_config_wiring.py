"""Config keys wired into screening runtime helpers."""
from __future__ import annotations

import cv2
import numpy as np

from src.core.grading_ops import extract_clinical_features
from src.core.image_utils import validate_upload
from src.core.model_registry import ModelRegistry
from src.core.pipeline import run_screening
from src.core.runtime_config import grading_runtime_options, resolve_models_dir, uploads_runtime_options


def _png_bytes_from_array(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def test_grading_runtime_options_resize_defaults():
    assert grading_runtime_options({})["display_max_width"] == 1000
    assert grading_runtime_options({})["clinical_resize_max_width"] == 512
    custom = grading_runtime_options(
        {"grading": {"display_max_width": 800, "clinical_resize_max_width": 400}}
    )
    assert custom["display_max_width"] == 800
    assert custom["clinical_resize_max_width"] == 400


def test_uploads_runtime_options_and_validate_upload():
    opts = uploads_runtime_options(
        {"uploads": {"allowed_extensions": [".png"], "min_resolution": 80}}
    )
    ok_img = np.zeros((80, 80, 3), dtype=np.uint8)
    tiny = np.zeros((40, 40, 3), dtype=np.uint8)
    assert validate_upload(
        "x.png",
        _png_bytes_from_array(ok_img),
        allowed_extensions=opts["allowed_extensions"],
        min_resolution=opts["min_resolution"],
    )[0]
    ok, msg = validate_upload(
        "x.jpg",
        _png_bytes_from_array(ok_img),
        allowed_extensions=opts["allowed_extensions"],
        min_resolution=opts["min_resolution"],
    )
    assert not ok and "unsupported" in msg.lower()
    ok, msg = validate_upload(
        "x.png",
        _png_bytes_from_array(tiny),
        allowed_extensions=opts["allowed_extensions"],
        min_resolution=opts["min_resolution"],
    )
    assert not ok and "80" in msg


def test_resolve_models_dir_from_config():
    path = resolve_models_dir({"paths": {"models_dir": "custom_models"}})
    assert path.name == "custom_models"
    assert path.is_absolute()


def test_model_registry_uses_config_models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("src.core.model_registry.ModelRegistry._load_all", lambda self: None)
    reg = ModelRegistry(runtime_config={"paths": {"models_dir": str(tmp_path)}})
    assert reg.models_dir.resolve() == tmp_path.resolve()


def test_extract_clinical_features_uses_clinical_resize_max_width(monkeypatch):
    monkeypatch.setattr(
        "src.core.grading_ops.grading_runtime_options",
        lambda cfg=None: {"clinical_resize_max_width": 128},
    )
    captured: list[int] = []

    def _resize(img_bgr, max_width=512):
        captured.append(max_width)
        return img_bgr

    monkeypatch.setattr("src.core.grading_ops.resize_for_clinical", _resize)
    monkeypatch.setattr(
        "src.core.grading_ops.segment_vessels",
        lambda img: (np.zeros(img.shape[:2], dtype=np.uint8), "heuristic"),
    )
    monkeypatch.setattr(
        "src.core.grading_ops.locate_optic_disc",
        lambda img: (0.0, np.zeros(img.shape[:2], dtype=np.uint8), "heuristic"),
    )
    monkeypatch.setattr(
        "src.core.grading_ops.detect_lesion_masks",
        lambda *a, **k: {
            "microaneurysms": {"total": 0, "mask": None, "source": "mock"},
            "hemorrhages": {"total": 0, "mask": None, "source": "mock"},
            "exudates": {"total": 0, "mask": None, "source": "mock"},
            "neovascularization": {"total": 0, "available": False, "note": ""},
        },
    )
    monkeypatch.setattr("src.core.grading_ops.estimate_retinal_area", lambda img: 1.0)
    monkeypatch.setattr("src.core.grading_ops.compute_density", lambda total, area: 0.0)
    extract_clinical_features(np.zeros((256, 256, 3), dtype=np.uint8))
    assert captured == [128]


def test_run_screening_uses_display_max_width(monkeypatch):
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    captured: list[int] = []

    monkeypatch.setattr(
        "src.core.pipeline.grading_runtime_options",
        lambda cfg=None: {"display_max_width": 320},
    )

    def _resize(image, max_width=1000):
        captured.append(max_width)
        return image

    monkeypatch.setattr("src.core.pipeline.resize_image", _resize)
    monkeypatch.setattr(
        "src.core.pipeline.compute_quality",
        lambda *a, **k: {"label": "GOOD", "status": "ACCEPT", "overall": 90},
    )
    monkeypatch.setattr(
        "src.core.pipeline.extract_clinical_features",
        lambda *a, **k: (
            np.zeros(8),
            {
                "cache_image": img,
                "vessel_mask": np.zeros(img.shape[:2], dtype=np.uint8),
                "disc_mask": None,
                "disc": 0.0,
                "lesions": {
                    "microaneurysms": {"total": 0, "mask": None},
                    "hemorrhages": {"total": 0, "mask": None},
                    "exudates": {"total": 0, "mask": None},
                    "neovascularization": {"total": 0, "available": False, "note": ""},
                },
                "sources": {"vessel": "t", "disc": "t"},
            },
        ),
    )
    monkeypatch.setattr(
        "src.core.pipeline.grade_image",
        lambda *a, **k: {"available": False, "grade": None, "probabilities": None},
    )
    monkeypatch.setattr("src.core.pipeline.compute_ood", lambda *a, **k: {"level": "LOW"})
    monkeypatch.setattr("src.core.pipeline.compute_domain_shift", lambda *a, **k: {"level": "LOW"})
    monkeypatch.setattr("src.core.pipeline.get_registry", lambda: type("R", (), {"summary": lambda s: {}})())

    run_screening(img_bgr=img, include_gradcam=False)
    assert captured == [320]