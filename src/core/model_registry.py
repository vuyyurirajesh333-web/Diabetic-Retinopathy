"""Loads each model once and shares it across the application.

Models are packages (weights + JSON, see ``src/models/packages.py``). Replacing a
package's two files in ``models/`` and restarting the website is all that is
needed to use a newly trained model.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from src.models.packages import load_package

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_LOG = logging.getLogger(__name__)

# role in the app -> package name on disk
PACKAGES = {
    "grading": "dr_grader",
    "quality": "quality_check",
    "lesions": "lesion_segmenter",
    "vessel": "vessel_segmenter",
    "landmarks": "landmarks",
}

_lock = threading.RLock()
_REGISTRY: Optional["ModelRegistry"] = None
_RUNTIME_CONFIG: Optional[Dict[str, Any]] = None


class ModelRegistry:
    def __init__(self, models_dir: Optional[Path] = None, runtime_config: Optional[Dict[str, Any]] = None):
        from src.core.runtime_config import grading_runtime_options, resolve_models_dir

        opts = grading_runtime_options(runtime_config)
        self.runtime_config = runtime_config
        self.models_dir = resolve_models_dir(runtime_config, models_dir)
        self.device = DEVICE
        self.inference_lock = threading.RLock()
        self.status: Dict[str, str] = {}
        self.meta: Dict[str, dict] = {}
        self._models: Dict[str, Any] = {}
        self.use_onnx = bool(opts["use_onnx"])
        self.grader_name = opts["grader_package"]
        self.ood_stats: Optional[dict] = None
        self._onnx_session: Any = None
        self.grading_inference_backend = "pytorch"
        self._load_all()

    def _load_all(self) -> None:
        for role, name in PACKAGES.items():
            if role == "grading":
                name = self.grader_name
            self._load_role(role, name)
        self._load_ood()
        if self.use_onnx:
            self._load_onnx()
        else:
            self.status["onnx"] = "off (grading.use_onnx is false)"

    def _load_role(self, role: str, name: str) -> None:
        self._models[role] = None
        if not (self.models_dir / f"{name}.pth").exists() or not (self.models_dir / f"{name}.json").exists():
            self.status[role] = f"missing: {name}"
            return
        try:
            self._models[role], self.meta[role] = load_package(name, self.device, self.models_dir)
            self.status[role] = f"loaded ({name})"
        except Exception as exc:  # a broken file must not stop the website
            _LOG.exception("Could not load model package %s", name)
            self.status[role] = f"error: {exc}"

    def _load_ood(self) -> None:
        """Reference statistics are only valid for the exact grader they came from."""
        path = self.models_dir / f"{self.grader_name}_reference.npz"
        if not path.exists():
            self.status["reference_statistics"] = "missing"
            return
        data = np.load(path)
        self.ood_stats = {k: data[k] for k in data.files}
        self.status["reference_statistics"] = "loaded"

    def _load_onnx(self) -> None:
        path = self.models_dir / f"{self.grader_name}.onnx"
        if not path.exists():
            self.status["onnx"] = "missing; using PyTorch"
            return
        try:
            import onnxruntime as ort

            self._onnx_session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.grading_inference_backend = f"onnx:{path.name}"
            self.status["onnx"] = f"loaded: {path.name}"
        except Exception as exc:
            self.status["onnx"] = f"failed ({exc}); using PyTorch"

    def run_grading_onnx(self, batch: np.ndarray) -> Optional[np.ndarray]:
        """Four ordinal logits per image, or None when ONNX is off."""
        if self._onnx_session is None:
            return None
        return self._onnx_session.run(None, {"image": np.asarray(batch, dtype=np.float32)})[0]

    def get(self, role: str):
        return self._models.get(role)

    def available(self, role: str) -> bool:
        return self._models.get(role) is not None

    def summary(self) -> Dict[str, str]:
        return dict(self.status)

    @property
    def model_version(self) -> str:
        """Name plus a short fingerprint, so a stored result says which model made it."""
        path = self.models_dir / f"{self.grader_name}.json"
        if not path.exists():
            return "no grader"
        meta = json.loads(path.read_text(encoding="utf-8"))
        return str(meta.get("version") or self.grader_name)


def get_configured_runtime() -> Optional[Dict[str, Any]]:
    return _RUNTIME_CONFIG


def configure_registry(runtime_config: Optional[Dict[str, Any]] = None) -> None:
    """Set the runtime configuration. A loaded registry is rebuilt if it changed."""
    global _RUNTIME_CONFIG, _REGISTRY
    with _lock:
        changed = runtime_config != _RUNTIME_CONFIG
        _RUNTIME_CONFIG = runtime_config
        if _REGISTRY is not None and changed:
            _REGISTRY = ModelRegistry(runtime_config=runtime_config)


def get_registry(force_reload: bool = False) -> ModelRegistry:
    global _REGISTRY
    with _lock:
        if _REGISTRY is None or force_reload:
            _REGISTRY = ModelRegistry(runtime_config=_RUNTIME_CONFIG)
        return _REGISTRY
