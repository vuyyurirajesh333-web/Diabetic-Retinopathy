"""Clearer views of the photo for people to look at. The models never use these."""
from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np


def red_free(img_bgr: np.ndarray) -> np.ndarray:
    """Green channel with local contrast. Small bleeds and vessels stand out, as with a green filter."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return cv2.cvtColor(clahe.apply(img_bgr[..., 1]), cv2.COLOR_GRAY2BGR)


def enhance_image(img_bgr: np.ndarray, target_mean: float = 0.42) -> np.ndarray:
    """Even out brightness, then raise local contrast a little. Colours are kept."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    inside = gray > 12
    mean = float(gray[inside].mean()) / 255 if inside.any() else 0.0
    out = img_bgr
    if 0.02 < mean < 0.98:
        gamma = float(np.clip(np.log(target_mean) / np.log(mean), 0.5, 2.0))
        out = cv2.LUT(img_bgr, (((np.arange(256) / 255.0) ** gamma) * 255).astype(np.uint8))
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def check_enhancement(img_bgr: np.ndarray) -> Dict[str, Any]:
    """Does enhancing the photo add or remove lesion marks? Runs the real lesion model twice."""
    from src.core.grading_ops import compute_quality
    from src.core.segmentation_ops import LESION_KEYS, analyse_retina

    enhanced = enhance_image(img_bgr)
    a, b = analyse_retina(img_bgr), analyse_retina(enhanced)
    lesions = {}
    for key in LESION_KEYS:
        ma, mb = a["lesions"][key]["mask"], b["lesions"][key]["mask"]
        both = ma.sum() + mb.sum()
        lesions[key] = {"before": a["lesions"][key]["total"], "after": b["lesions"][key]["total"],
                        "overlap": None if both == 0 else round(float(2 * (ma & mb).sum() / both), 3)}
    return {"quality_before": compute_quality(img_bgr)["overall"], "quality_after": compute_quality(enhanced)["overall"],
            "lesions": lesions, "enhanced": enhanced}
