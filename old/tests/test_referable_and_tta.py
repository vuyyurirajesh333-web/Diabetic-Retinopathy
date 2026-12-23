"""Referable probability, triage operating point, TTA, and ensemble."""
from __future__ import annotations

import threading

import numpy as np
import pytest
import torch

from src.core.grading_ops import compute_gradcam, grade_image
from src.core.model_registry import ModelRegistry
from src.core.pipeline import _triage_decision, run_screening
from src.core.runtime_config import (
    grading_runtime_options,
    load_config,
    quality_runtime_options,
    triage_runtime_options,
)

_PROB_ON = {
    "referable_grade_min": 2,
    "use_referable_probability": True,
    "referable_probability_threshold": 0.5,
}
_PROB_OFF = {
    "referable_grade_min": 2,
    "use_referable_probability": False,
    "referable_probability_threshold": 0.5,
}
_IMG = np.zeros((16, 16, 3), dtype=np.uint8)
_FEATS = np.zeros(8, dtype=np.float32)


class _Lock:
    def __init__(self):
        self.enters = 0
        self._inner = threading.RLock()

    def __enter__(self):
        self.enters += 1
        return self._inner.__enter__()

    def __exit__(self, exc_type, exc, tb):
        return self._inner.__exit__(exc_type, exc, tb)


class _Registry:
    def __init__(self, model, ensemble=None, temperature=1.0, lock=None):
        self.device = "cpu"
        self.temperature = temperature
        self.grading_inference_backend = "pytorch"
        self.inference_lock = lock or threading.RLock()
        self._model = model
        self._ensemble = ensemble

    def get(self, key):
        if key == "grading":
            return self._model
        return None

    def run_grading_onnx(self, *_args, **_kwargs):
        return None

    def load_ensemble_model(self, checkpoint=None):
        return self._ensemble


def _ref_energy(logits, temperature) -> float:
    temp = max(float(temperature), 1e-6)
    scaled = np.asarray(logits, dtype=np.float64).reshape(-1) / temp
    peak = float(np.max(scaled))
    logsumexp = peak + np.log(np.sum(np.exp(scaled - peak)))
    return float(-temp * logsumexp)


def _refuse_clinical_extract(*_args, **_kwargs):
    raise AssertionError("clinical extract should not run")


def _patch_grade_options(monkeypatch, *, tta="none", ensemble=False, referable_min=2):
    monkeypatch.setattr(
        "src.core.grading_ops.grading_runtime_options",
        lambda cfg=None: {
            "tta": tta,
            "ensemble": ensemble,
            "ensemble_checkpoint": "models/grading_fusion_weighted.pth",
            "load_fovea": False,
        },
    )
    monkeypatch.setattr(
        "src.core.grading_ops.triage_runtime_options",
        lambda cfg=None: {
            "referable_grade_min": referable_min,
            "use_referable_probability": True,
            "referable_probability_threshold": 0.5,
        },
    )


def _install_grader(monkeypatch, model, **kwargs):
    reg = _Registry(model, **kwargs)
    monkeypatch.setattr("src.core.grading_ops.get_registry", lambda: reg)
    return reg


def _triage_case(grade=0, p_referable=None, lesion_evidence="WEAK", **quality):
    body = {
        "quality": {"label": "GOOD", "status": "ACCEPT"},
        "uncertainty": {"uncertainty_level": "LOW"},
        "ood": {"level": "LOW"},
        "domain_shift": {"level": "LOW"},
        "grading": {"grade": grade},
        "lesion_evidence": lesion_evidence,
    }
    if p_referable is not None:
        body["grading"]["p_referable"] = p_referable
    if quality:
        body["quality"].update(quality)
    return body


def test_config_yaml_exposes_new_grading_and_triage_keys():
    cfg = load_config()
    assert cfg["grading"]["tta"] == "none"
    assert cfg["grading"]["ensemble"] is False
    assert cfg["grading"]["ensemble_checkpoint"] == "models/grading_fusion_weighted.pth"
    assert cfg["grading"]["load_fovea"] is False
    assert cfg["triage"]["use_referable_probability"] is True
    assert cfg["triage"]["referable_probability_threshold"] == 0.5
    assert cfg["triage"]["referable_grade_min"] == 2


def test_runtime_options_defaults_and_overrides():
    grading = grading_runtime_options({})
    assert grading["tta"] == "none"
    assert grading["ensemble"] is False
    assert grading["ensemble_checkpoint"] == "models/grading_fusion_weighted.pth"
    assert grading["load_fovea"] is False

    custom = grading_runtime_options(
        {
            "grading": {
                "tta": "HFLIP",
                "ensemble": True,
                "ensemble_checkpoint": "models/other.pth",
                "load_fovea": False,
            },
            "models": {"load_fovea": True},
        }
    )
    assert custom["tta"] == "hflip"
    assert custom["ensemble"] is True
    assert custom["ensemble_checkpoint"] == "models/other.pth"
    assert custom["load_fovea"] is True
    assert grading_runtime_options({"grading": {"tta": "rotate90"}})["tta"] == "none"

    triage = triage_runtime_options({})
    assert triage["referable_grade_min"] == 2
    assert triage["use_referable_probability"] is True
    assert triage["referable_probability_threshold"] == 0.5
    assert quality_runtime_options({"quality": {"accept_threshold": 70}})["accept_threshold"] == 70.0


def test_quality_and_triage_follow_configured_runtime(monkeypatch):
    monkeypatch.setattr(
        "src.core.model_registry.get_configured_runtime",
        lambda: {
            "quality": {"accept_threshold": 77, "borderline_threshold": 33},
            "triage": {
                "referable_grade_min": 4,
                "use_referable_probability": False,
                "referable_probability_threshold": 0.8,
            },
        },
    )
    quality = quality_runtime_options()
    triage = triage_runtime_options()
    assert quality["accept_threshold"] == 77.0
    assert quality["borderline_threshold"] == 33.0
    assert triage["referable_grade_min"] == 4
    assert triage["use_referable_probability"] is False
    assert triage["referable_probability_threshold"] == 0.8
    assert quality_runtime_options({"quality": {"accept_threshold": 10}})["accept_threshold"] == 10.0


def test_p_referable_sums_and_energy_matches_logits(monkeypatch):
    def _forward(_image, _clinical):
        return torch.zeros((1, 5))

    lock = _Lock()
    _install_grader(monkeypatch, _forward, temperature=2.0, lock=lock)
    _patch_grade_options(monkeypatch, tta="none", ensemble=False, referable_min=2)
    monkeypatch.setattr(
        "src.core.grading_ops.preprocess_fundus_tensor",
        lambda _img: torch.zeros((1, 3, 4, 4)),
    )
    monkeypatch.setattr("src.core.grading_ops.extract_clinical_features", _refuse_clinical_extract)

    out = grade_image(_IMG, clinical_feats=_FEATS)
    probs = np.asarray(out["probabilities"], dtype=np.float64)
    assert out["available"] is True
    assert out["tta_mode"] == "none"
    assert out["ensemble"] is False
    assert out["ensemble_note"] is None
    assert lock.enters >= 1
    assert probs.sum() == pytest.approx(1.0)
    assert out["p_referable"] == pytest.approx(float(probs[2:].sum()))
    assert out["p_vt"] == pytest.approx(float(probs[3:].sum()))
    assert out["p_referable"] == pytest.approx(0.6)
    assert out["p_vt"] == pytest.approx(0.4)
    assert out["energy_score"] == pytest.approx(_ref_energy(out["logits"], out["temperature"]))
    assert out["energy_score"] == pytest.approx(-2.0 * np.log(5.0))
    assert np.allclose(out["clinical_vector"], _FEATS)

    _patch_grade_options(monkeypatch, referable_min=3)
    sliced = grade_image(_IMG, clinical_feats=_FEATS)
    sliced_probs = np.asarray(sliced["probabilities"], dtype=np.float64)
    assert sliced["p_referable"] == pytest.approx(float(sliced_probs[3:].sum()))
    assert sliced["p_referable"] == pytest.approx(0.4)
    assert float(sliced_probs[2:].sum()) == pytest.approx(0.6)


def test_energy_score_is_finite_for_large_logits(monkeypatch):
    def _forward(_image, _clinical):
        return torch.tensor([[1000.0, 0.0, 0.0, 0.0, 0.0]])

    _install_grader(monkeypatch, _forward, temperature=1.0)
    _patch_grade_options(monkeypatch)
    monkeypatch.setattr(
        "src.core.grading_ops.preprocess_fundus_tensor",
        lambda _img: torch.zeros((1, 3, 4, 4)),
    )
    out = grade_image(_IMG, clinical_feats=_FEATS)
    assert np.isfinite(out["energy_score"])
    assert out["energy_score"] == pytest.approx(-1000.0, abs=1e-3)
    assert out["p_referable"] == pytest.approx(0.0, abs=1e-6)
    assert out["energy_score"] == pytest.approx(_ref_energy(out["logits"], out["temperature"]))


def test_tta_none_and_hflip_average_logits(monkeypatch):
    calls = {"n": 0}

    def _forward(image, _clinical):
        calls["n"] += 1
        left = float(image[0, 0, 0, 0])
        right = float(image[0, 0, 0, -1])
        return torch.tensor([[left, right, 0.0, 0.0, 0.0]])

    def _tensor(_img):
        tensor = torch.zeros((1, 3, 4, 4))
        tensor[..., 0] = 2.0
        return tensor

    lock = _Lock()
    _install_grader(monkeypatch, _forward, lock=lock)
    monkeypatch.setattr("src.core.grading_ops.preprocess_fundus_tensor", _tensor)
    monkeypatch.setattr("src.core.grading_ops.extract_clinical_features", _refuse_clinical_extract)

    _patch_grade_options(monkeypatch, tta="none")
    none_out = grade_image(_IMG, clinical_feats=_FEATS)
    assert calls["n"] == 1
    assert lock.enters == 1
    assert none_out["tta_mode"] == "none"
    np.testing.assert_allclose(none_out["logits"], [2.0, 0.0, 0.0, 0.0, 0.0])

    calls["n"] = 0
    lock.enters = 0
    _patch_grade_options(monkeypatch, tta="hflip")
    flip_out = grade_image(_IMG, clinical_feats=_FEATS)
    assert calls["n"] == 2
    assert lock.enters == 1
    assert flip_out["tta_mode"] == "hflip"
    np.testing.assert_allclose(flip_out["logits"], [1.0, 1.0, 0.0, 0.0, 0.0])
    assert np.allclose(none_out["clinical_vector"], flip_out["clinical_vector"])
    assert none_out["clinical_features"] == flip_out["clinical_features"]


def test_ensemble_averages_softmax_and_missing_checkpoint_falls_back(monkeypatch):
    def _primary(_image, _clinical):
        return torch.tensor([[10.0, 0.0, 0.0, 0.0, 0.0]])

    def _secondary(_image, _clinical):
        return torch.tensor([[0.0, 0.0, 0.0, 0.0, 10.0]])

    _install_grader(monkeypatch, _primary, ensemble=_secondary)
    _patch_grade_options(monkeypatch, ensemble=True)
    monkeypatch.setattr(
        "src.core.grading_ops.preprocess_fundus_tensor",
        lambda _img: torch.zeros((1, 3, 4, 4)),
    )

    mixed = grade_image(_IMG, clinical_feats=_FEATS)
    assert mixed["ensemble"] is True
    assert mixed["ensemble_note"] is None
    assert mixed["p_referable"] == pytest.approx(0.5, abs=1e-3)
    assert mixed["p_vt"] == pytest.approx(0.5, abs=1e-3)
    probs = np.asarray(mixed["probabilities"], dtype=np.float64)
    assert mixed["p_referable"] == pytest.approx(float(probs[2:].sum()))
    primary_probs = np.exp(np.asarray(mixed["logits"], dtype=np.float64))
    primary_probs = primary_probs / primary_probs.sum()
    assert not np.allclose(probs, primary_probs)
    assert mixed["energy_score"] == pytest.approx(_ref_energy(mixed["logits"], mixed["temperature"]))

    _install_grader(monkeypatch, _primary, ensemble=None)
    fallback = grade_image(_IMG, clinical_feats=_FEATS)
    assert fallback["ensemble"] is False
    assert fallback["ensemble_note"] is not None
    assert "primary grader only" in fallback["ensemble_note"]
    assert fallback["p_referable"] == pytest.approx(0.0, abs=1e-3)


def test_triage_uses_referable_probability():
    refer = _triage_decision(
        _triage_case(grade=0, p_referable=0.5, lesion_evidence="MODERATE"),
        triage_opts=_PROB_ON,
    )
    assert refer["decision"] == "REFER TO OPHTHALMOLOGIST"

    review = _triage_decision(
        _triage_case(grade=4, p_referable=0.8, lesion_evidence="WEAK"),
        triage_opts=_PROB_ON,
    )
    assert review["decision"] == "HUMAN REVIEW"

    disagree = _triage_decision(
        _triage_case(grade=3, p_referable=0.2, lesion_evidence="STRONG"),
        triage_opts=_PROB_ON,
    )
    assert disagree["decision"] == "HUMAN REVIEW"

    routine = _triage_decision(
        _triage_case(grade=1, p_referable=0.2, lesion_evidence="STRONG"),
        triage_opts=_PROB_ON,
    )
    assert routine["decision"] == "ROUTINE FOLLOW-UP"

    grade_only = _triage_decision(
        _triage_case(grade=2, p_referable=0.1, lesion_evidence="STRONG"),
        triage_opts=_PROB_OFF,
    )
    assert grade_only["decision"] == "REFER TO OPHTHALMOLOGIST"

    ignored = _triage_decision(
        _triage_case(grade=0, p_referable=0.95, lesion_evidence="STRONG"),
        triage_opts=_PROB_OFF,
    )
    assert ignored["decision"] == "ROUTINE FOLLOW-UP"

    recapture = _triage_decision(
        _triage_case(grade=4, p_referable=0.99, lesion_evidence="STRONG", label="BAD", status="REJECT"),
        triage_opts=_PROB_ON,
    )
    assert recapture["decision"] == "RECAPTURE"


def _run_screening_case(monkeypatch, grading, total_lesions, triage_opts):
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    feats = np.zeros(8, dtype=np.float32)
    feats[4] = total_lesions
    monkeypatch.setattr(
        "src.core.pipeline.grading_runtime_options",
        lambda cfg=None: {"display_max_width": 64},
    )
    monkeypatch.setattr("src.core.pipeline.resize_image", lambda image, max_width=1000: image)
    monkeypatch.setattr(
        "src.core.pipeline.compute_quality",
        lambda *_a, **_k: {"label": "GOOD", "status": "ACCEPT", "overall": 90},
    )
    monkeypatch.setattr(
        "src.core.pipeline.extract_clinical_features",
        lambda *_a, **_k: (
            feats,
            {
                "cache_image": img,
                "vessel_mask": np.zeros(img.shape[:2], dtype=np.uint8),
                "disc_mask": None,
                "disc": None,
                "lesions": {
                    "microaneurysms": {"total": 0, "mask": None},
                    "hemorrhages": {"total": 0, "mask": None},
                    "exudates": {"total": 0, "mask": None},
                    "neovascularization": {
                        "total": None,
                        "available": False,
                        "note": "",
                        "method": None,
                    },
                },
                "sources": {"vessel": "t", "disc": "t"},
            },
        ),
    )
    monkeypatch.setattr("src.core.pipeline.grade_image", lambda *_a, **_k: grading)
    monkeypatch.setattr("src.core.pipeline.compute_ood", lambda *_a, **_k: {"level": "LOW"})
    monkeypatch.setattr("src.core.pipeline.compute_domain_shift", lambda *_a, **_k: {"level": "LOW"})
    monkeypatch.setattr(
        "src.core.pipeline.get_registry",
        lambda: type("R", (), {"summary": lambda self: {}})(),
    )
    monkeypatch.setattr("src.core.pipeline.triage_runtime_options", lambda cfg=None: triage_opts)
    return run_screening(img_bgr=img, include_gradcam=False)


def _screening_grade(grade, p_referable):
    # Peaked probabilities keep predictive entropy LOW so the probability rule is reached.
    return {
        "available": True,
        "grade": grade,
        "grade_name": "grade",
        "probabilities": np.array([0.9, 0.025, 0.025, 0.025, 0.025]),
        "p_referable": p_referable,
        "p_vt": 0.15,
        "energy_score": -1.25,
        "clinical_features": {"microaneurysms": 0},
        "confidence": 0.9,
    }


def test_run_screening_referable_dr_follows_probability(monkeypatch):
    high = _run_screening_case(monkeypatch, _screening_grade(0, 0.62), 80, _PROB_ON)
    assert high["referable_dr"] is True
    assert high["decision"] == "REFER TO OPHTHALMOLOGIST"
    assert high["summary"]["p_referable"] == 0.62
    assert high["summary"]["p_vt"] == 0.15
    assert high["summary"]["energy_score"] == -1.25

    low = _run_screening_case(monkeypatch, _screening_grade(4, 0.2), 80, _PROB_ON)
    assert low["referable_dr"] is False
    assert low["decision"] == "HUMAN REVIEW"
    assert low["summary"]["p_referable"] == 0.2


def test_run_screening_grade_flag_when_probability_mode_off(monkeypatch):
    result = _run_screening_case(monkeypatch, _screening_grade(2, 0.1), 80, _PROB_OFF)
    assert result["referable_dr"] is True
    assert result["decision"] == "REFER TO OPHTHALMOLOGIST"


def test_registry_skips_fovea_unless_requested(tmp_path):
    missing = tmp_path / "grading_fusion.pth"
    skipped = ModelRegistry(
        runtime_config={
            "paths": {"models_dir": str(tmp_path)},
            "grading": {
                "checkpoint": str(missing),
                "use_onnx": False,
                "load_fovea": False,
                "ensemble": False,
            },
        }
    )
    assert skipped.status["fovea"] == "skipped: not used by pipeline"
    assert skipped.get("fovea") is None
    assert hasattr(skipped.inference_lock, "acquire")

    loaded = ModelRegistry(
        runtime_config={
            "paths": {"models_dir": str(tmp_path)},
            "grading": {"checkpoint": str(missing), "use_onnx": False, "load_fovea": False},
            "models": {"load_fovea": True},
        }
    )
    assert loaded.status["fovea"].startswith("missing")
    assert loaded.load_fovea is True


def test_load_ensemble_does_not_replace_primary(tmp_path, monkeypatch):
    primary = tmp_path / "grading_fusion.pth"
    secondary = tmp_path / "grading_fusion_weighted.pth"
    primary.write_bytes(b"primary")
    secondary.write_bytes(b"secondary")

    def _fake(self, path):
        return {"name": path.name}

    monkeypatch.setattr(ModelRegistry, "_load_grading", _fake)
    reg = ModelRegistry(
        runtime_config={
            "paths": {"models_dir": str(tmp_path)},
            "grading": {
                "checkpoint": str(primary),
                "use_onnx": False,
                "load_fovea": False,
                "ensemble": True,
                "ensemble_checkpoint": str(secondary),
            },
        }
    )
    assert reg.get("grading") == {"name": primary.name}
    assert reg.get("grading_ensemble") is None

    loaded = reg.load_ensemble_model()
    assert loaded == {"name": secondary.name}
    assert reg.get("grading") == {"name": primary.name}
    assert reg.get("grading_ensemble") is loaded
    assert reg.load_ensemble_model() is loaded

    missing = reg.load_ensemble_model(checkpoint=tmp_path / "absent.pth")
    assert missing is None
    assert reg.get("grading") == {"name": primary.name}
    assert reg.status["grading_ensemble"].startswith("missing")


def test_compute_gradcam_acquires_inference_lock(monkeypatch):
    class _CNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer4 = torch.nn.Identity()

        def forward(self, image):
            return self.layer4(image)

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = _CNN()

        def forward(self, image, _clinical):
            return self.cnn(image).mean() * torch.ones((1, 5), dtype=image.dtype)

    net = _Net()
    lock = _Lock()
    reg = _Registry(net, lock=lock)
    monkeypatch.setattr("src.core.grading_ops.get_registry", lambda: reg)
    monkeypatch.setattr(
        "src.core.grading_ops.preprocess_fundus_tensor",
        lambda _img: torch.zeros((1, 3, 4, 4)),
    )
    out = compute_gradcam(_IMG, _FEATS)
    assert lock.enters >= 1
    assert out["available"] is True
    assert out["heatmap"].shape == _IMG.shape[:2]
