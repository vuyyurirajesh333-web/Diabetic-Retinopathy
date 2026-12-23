"""Persist screening visual artifacts for the web API."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = PROJECT_ROOT / "outputs" / "screenings"


def _save_bgr(path: Path, img: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def save_screening_artifacts(result: Dict[str, Any]) -> Dict[str, str]:
    """
    Write fundus + overlay images for a screening. Returns relative URL paths.
    """
    sid = result["screening_id"]
    out = ARTIFACT_ROOT / sid
    out.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, str] = {}
    image = result.get("image") or {}
    visuals = result.get("visuals") or {}
    xai = result.get("explainability") or {}

    mapping = {
        "fundus": image.get("display_bgr"),
        "lesion_overlay": visuals.get("lesion_overlay"),
        "red_free": visuals.get("red_free"),
        "anatomy_overlay": visuals.get("anatomy_overlay"),
        "gradcam_overlay": xai.get("overlay"),
    }
    for name, arr in mapping.items():
        if arr is None:
            continue
        fp = out / f"{name}.jpg"
        _save_bgr(fp, arr)
        paths[name] = f"/api/artifacts/{sid}/{name}.jpg"

    result["artifact_paths"] = paths
    result["artifact_dir"] = str(out)
    return paths
