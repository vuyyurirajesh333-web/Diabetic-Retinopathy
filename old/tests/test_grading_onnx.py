"""ONNX grading fallback and temperature scaling."""
from __future__ import annotations

import numpy as np

from src.core.grading_ops import uncertainty_from_probabilities
from src.core.model_registry import ModelRegistry


def test_registry_defaults_to_pytorch_when_onnx_disabled():
    reg = ModelRegistry(runtime_config={"grading": {"use_onnx": False}})
    image = np.zeros((1, 3, 224, 224), dtype=np.float32)
    clinical = np.zeros((1, 8), dtype=np.float32)
    assert reg.run_grading_onnx(image, clinical) is None


def test_temperature_scaling_on_logits():
    logits = np.array([2.0, 1.0, 0.5, 0.1, 0.0], dtype=np.float32)
    temperature = 2.0
    scaled = logits / temperature
    scaled = scaled - np.max(scaled)
    probs = np.exp(scaled)
    probs = probs / np.sum(probs)
    unc = uncertainty_from_probabilities(probs)
    assert unc["confidence"] > 0.2
    assert np.isclose(probs.sum(), 1.0)