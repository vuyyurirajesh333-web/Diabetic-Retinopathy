"""Lesions, vessels, optic disc and fovea, all drawn on one square retina picture."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from src.core.fundus_preprocess import retina_mask, square_retina, to_model_input
from src.core.model_registry import get_registry

LESION_KEYS = ("microaneurysms", "hemorrhages", "hard_exudates", "soft_exudates")
# Smallest blob that is counted, in pixels on the lesion model's 1280-pixel canvas.
MIN_AREA = {"microaneurysms": 12, "hemorrhages": 40, "hard_exudates": 20, "soft_exudates": 80}


def _segment(role: str, square: np.ndarray) -> np.ndarray:
    reg = get_registry()
    x = torch.from_numpy(to_model_input(square))[None].to(reg.device)
    with reg.inference_lock, torch.no_grad(), torch.autocast(reg.device.type, enabled=reg.device.type == "cuda"):
        p = torch.sigmoid(reg.get(role)(x))
    return p[0].float().cpu().numpy()


def _keep_large(mask: np.ndarray, min_area: int) -> Tuple[np.ndarray, int, np.ndarray]:
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return np.isin(labels, keep), len(keep), centres[keep] if keep else np.zeros((0, 2))


def find_landmarks(img_bgr: np.ndarray) -> Dict[str, Any]:
    """Optic disc and fovea centres as fractions of the square picture."""
    reg = get_registry()
    model = reg.get("landmarks")
    if model is None:
        return {"available": False, "optic_disc": None, "fovea": None}
    square, _ = square_retina(img_bgr, int(reg.meta["landmarks"]["input_size"]))
    x = torch.from_numpy(to_model_input(square))[None].to(reg.device)
    with reg.inference_lock, torch.no_grad():
        a, b = model(torch.cat([x, x.flip(-1)])).float().cpu().numpy()
    b = b * [-1, 1, -1, 1] + [1, 0, 1, 0]
    disc_x, disc_y, fov_x, fov_y = (float(v) for v in (a + b) / 2)
    return {"available": True, "optic_disc": (disc_x, disc_y), "fovea": (fov_x, fov_y)}


def segment_vessels(img_bgr: np.ndarray, out_size: Optional[int] = None) -> Tuple[Optional[np.ndarray], str]:
    """Vessel mask (0/255) on the square picture."""
    reg = get_registry()
    if reg.get("vessel") is None:
        return None, "missing"
    meta = reg.meta["vessel"]
    square, _ = square_retina(img_bgr, int(meta["input_size"]))
    prob = _segment("vessel", square)[0]
    if out_size:
        prob = cv2.resize(prob, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return ((prob > meta["thresholds"]["vessels"]) * 255).astype(np.uint8), "model"


def analyse_retina(img_bgr: np.ndarray) -> Dict[str, Any]:
    """Everything the lesion, vessel and landmark models can say about one photo."""
    reg = get_registry()
    result: Dict[str, Any] = {"available": reg.get("lesions") is not None}
    size = int(reg.meta["lesions"]["input_size"]) if result["available"] else 1280
    square, _ = square_retina(img_bgr, size)
    retina = retina_mask(square)
    result.update(square=square, size=size, retina_pixels=int(retina.sum()))
    marks = find_landmarks(img_bgr)
    result["landmarks"] = marks

    disc_diameter = None
    disc_mask = np.zeros((size, size), bool)
    lesions: Dict[str, Any] = {}
    if result["available"]:
        meta = reg.meta["lesions"]
        prob = _segment("lesions", square)
        channel = {c: i for i, c in enumerate(meta["classes"])}
        disc_mask = _one_disc(prob[channel["optic_disc"]] > meta["thresholds"]["optic_disc"], marks)
        if disc_mask.any():
            disc_diameter = 2 * float(np.sqrt(disc_mask.sum() / np.pi)) / size
        near_disc = cv2.dilate(disc_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        for key in LESION_KEYS:
            raw = (prob[channel[key]] > meta["thresholds"][key]) & retina & ~near_disc
            mask, count, centres = _keep_large(raw, MIN_AREA[key])
            lesions[key] = {"total": count, "mask": mask, "centres": centres / size,
                            "area_percent": 100.0 * float(mask.sum()) / max(int(retina.sum()), 1)}
    # Typical disc width is about 1/7 of a 45-50 degree photo; used only if no disc was outlined.
    disc_width = disc_diameter if disc_diameter and 0.07 < disc_diameter < 0.25 else 0.14
    result.update(lesions=lesions, disc_mask=disc_mask, disc_diameter=disc_diameter)
    result["macula"] = _macula(lesions, marks, disc_width, (reg.meta.get("lesions") or {}).get("macula_smallest_area", 0.0))
    result["hemorrhage_quadrants"] = _quadrants(lesions, marks)
    vessels, _ = segment_vessels(img_bgr, size)
    result["vessel_mask"] = vessels
    result["vessel_density"] = None if vessels is None else float((vessels > 0)[retina].mean())
    return result


def _one_disc(mask: np.ndarray, marks: Dict[str, Any], smallest: int = 2000) -> np.ndarray:
    """An eye has one optic disc. Keep the outline nearest the located disc, else the largest."""
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= smallest]
    if not keep:
        return np.zeros(mask.shape, bool)
    if marks["available"]:
        target = np.array(marks["optic_disc"]) * mask.shape[0]
        best = min(keep, key=lambda i: float(np.linalg.norm(centres[i] - target)))
    else:
        best = max(keep, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    return labels == best


def _macula(lesions: Dict[str, Any], marks: Dict[str, Any], disc_width: float, smallest: float = 0.0) -> Dict[str, Any]:
    """Hard exudates within one disc diameter of the fovea: a sign that suggests macular oedema.

    `smallest` is the marked area, as a share of the disc area, below which marks are ignored.
    It is set on validation photos, because the model puts a few tiny marks on healthy eyes.
    """
    if not lesions or not marks["available"]:
        return {"available": False, "exudates_near_fovea": None, "nearest_disc_diameters": None}
    ys, xs = np.nonzero(lesions["hard_exudates"]["mask"])
    if len(xs) == 0:
        return {"available": True, "exudates_near_fovea": False, "nearest_disc_diameters": None}
    size = lesions["hard_exudates"]["mask"].shape[0]
    fx, fy = marks["fovea"]
    away = np.hypot(xs / size - fx, ys / size - fy) / disc_width
    area = float((away <= 1.0).sum()) / (np.pi / 4 * (disc_width * size) ** 2)
    return {"available": True, "exudates_near_fovea": area > smallest, "nearest_disc_diameters": round(float(away.min()), 2),
            "area_near_fovea": round(area, 5)}


def _quadrants(lesions: Dict[str, Any], marks: Dict[str, Any]) -> Optional[list]:
    """Hemorrhage count in the four quadrants around the fovea (upper-left, upper-right, lower-left, lower-right)."""
    if not lesions or not marks["available"]:
        return None
    fx, fy = marks["fovea"]
    counts = [0, 0, 0, 0]
    for x, y in lesions["hemorrhages"]["centres"]:
        counts[(2 if y > fy else 0) + (1 if x > fx else 0)] += 1
    return counts
