"""What if a type of lesion were not there? Paint it out and grade the photo again."""
from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np

from src.core.grading_ops import grade_image
from src.core.segmentation_ops import LESION_KEYS, analyse_retina


def paint_out(square: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace the marked areas with the colour of the retina around them."""
    wide = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
    return cv2.inpaint(square, wide, 7, cv2.INPAINT_TELEA)


def counterfactual(img_bgr: np.ndarray) -> Dict[str, Any]:
    retina = analyse_retina(img_bgr)
    square = retina["square"]
    start = grade_image(square)
    out: Dict[str, Any] = {"grade": start["grade"], "p_referable": start["p_referable"], "without": {}}
    masks = {k: retina["lesions"][k]["mask"] for k in LESION_KEYS if retina["lesions"][k]["total"]}
    if len(masks) > 1:
        masks["all marked lesions"] = np.any(list(masks.values()), axis=0)
    for name, mask in masks.items():
        g = grade_image(paint_out(square, mask))
        out["without"][name] = {"grade": g["grade"], "p_referable": g["p_referable"],
                                "change": round(g["p_referable"] - start["p_referable"], 4)}
    out["note"] = "Shows what this model reacts to. It does not prove what causes disease."
    return out
