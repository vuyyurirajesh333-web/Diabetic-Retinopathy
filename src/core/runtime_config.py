"""Shared runtime configuration loader (canonical: configs/config.yaml)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> Dict[str, Any]:
    path = path or (PROJECT_ROOT / "configs" / "config.yaml")
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    try:
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


def _effective_config(config: Dict[str, Any] | None) -> Dict[str, Any]:
    if config is not None:
        return config
    try:
        from src.core.model_registry import get_configured_runtime

        configured = get_configured_runtime()
        if configured is not None:
            return configured
    except ImportError:
        pass
    return load_config()


def grading_runtime_options(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    grading = _effective_config(config).get("grading") or {}
    tta = str(grading.get("tta", "hflip") or "none").strip().lower()
    return {
        "grader_package": str(grading.get("grader_package") or "dr_grader"),
        "use_onnx": bool(grading.get("use_onnx", False)),
        "tta": tta if tta in {"none", "hflip"} else "none",
    }


def uploads_runtime_options(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = _effective_config(config)
    uploads = cfg.get("uploads") or {}
    raw_exts = uploads.get("allowed_extensions") or [".jpg", ".jpeg", ".png"]
    return {
        "allowed_extensions": {str(ext).lower() for ext in raw_exts},
        "min_resolution": int(uploads.get("min_resolution", 64)),
        "max_bytes": int(uploads.get("max_bytes", 20 * 1024 * 1024)),
    }


def paths_runtime_options(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = _effective_config(config)
    paths = cfg.get("paths") or {}
    return {
        "models_dir": str(paths.get("models_dir") or "models"),
    }


def resolve_models_dir(
    runtime_config: Dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> Path:
    if models_dir is not None:
        return Path(models_dir)
    rel = paths_runtime_options(runtime_config)["models_dir"]
    path = Path(rel)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def quality_runtime_options(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = _effective_config(config)
    quality = cfg.get("quality") or {}
    return {
        "accept_threshold": float(quality.get("accept_threshold", 50)),
        "borderline_threshold": float(quality.get("borderline_threshold", 40)),
    }


def triage_runtime_options(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """``None`` means: use the threshold stored with the grading model."""
    triage = _effective_config(config).get("triage") or {}
    value = triage.get("referable_probability_threshold")
    return {"referable_probability_threshold": None if value is None else float(value)}
