"""
Neovascularization (NV) estimation for clinical feature extraction.

When ``nv_unet.pth`` is present in the model registry, a U-Net mask is used.
Otherwise a conservative **heuristic_v1** score is derived from vessel and
hemorrhage masks (documented heuristic — not a trained NV detector).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class NVEstimate:
    count: int
    high: int
    medium: int
    low: int
    mask: Optional[np.ndarray]
    available: bool
    method: str
    note: str


def _annulus_mask(
    shape: Tuple[int, int],
    disc: Optional[Tuple[int, int, int]],
    inner_factor: float = 0.85,
    outer_factor: float = 2.6,
) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if disc is not None:
        cx, cy, r = disc
    else:
        cx, cy, r = w // 2, h // 2, min(h, w) // 8
    r = max(int(r), 8)
    cv2.circle(mask, (cx, cy), int(r * outer_factor), 255, -1)
    cv2.circle(mask, (cx, cy), int(r * inner_factor), 0, -1)
    return mask


def _count_nv_components(mask: np.ndarray) -> Tuple[int, int, int, int]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = high = medium = low = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 6:
            continue
        total += 1
        if area > 120:
            high += 1
        elif area > 40:
            medium += 1
        else:
            low += 1
    return total, high, medium, low


def estimate_nv_heuristic_v1(
    img_bgr: np.ndarray,
    vessel_mask: np.ndarray,
    disc_mask: Optional[np.ndarray] = None,
    disc: Optional[Tuple[int, int, int]] = None,
    hemorrhage_mask: Optional[np.ndarray] = None,
) -> NVEstimate:
    """
    Conservative NV proxy: fine vessel-like responses in the peripapillary ring
    that are weakly aligned with the main vessel tree, optionally co-localized
    with hemorrhagic signal. Intended to avoid false confidence — counts are capped.
    """
    h, w = img_bgr.shape[:2]
    annulus = _annulus_mask((h, w), disc)
    if disc_mask is not None:
        annulus = cv2.bitwise_and(annulus, cv2.bitwise_not(disc_mask))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    green_tophat = cv2.morphologyEx(clahe.apply(img_bgr[:, :, 1]), cv2.MORPH_TOPHAT, kernel)
    red_tophat = cv2.morphologyEx(clahe.apply(img_bgr[:, :, 2]), cv2.MORPH_TOPHAT, kernel)
    combined_tophat = cv2.addWeighted(green_tophat, 0.75, red_tophat, 0.25, 0)
    _, fine = cv2.threshold(combined_tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    vessel_core = cv2.dilate(vessel_mask, np.ones((5, 5), np.uint8), iterations=2)
    fringe = cv2.bitwise_and(vessel_mask, annulus)
    fringe = cv2.bitwise_and(fringe, cv2.bitwise_not(vessel_core))

    candidate = cv2.bitwise_and(fine, annulus)
    candidate = cv2.bitwise_or(candidate, fringe)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    if hemorrhage_mask is not None:
        he_dilated = cv2.dilate(hemorrhage_mask, np.ones((5, 5), np.uint8), iterations=2)
        overlap = cv2.bitwise_and(candidate, he_dilated)
        candidate = cv2.bitwise_or(candidate, overlap)
        candidate = cv2.bitwise_or(candidate, cv2.bitwise_and(fine, he_dilated))

    total, high, medium, low = _count_nv_components(candidate)
    total = min(total, 15)

    note = (
        "Neovascularization count is a conservative heuristic (heuristic_v1) from "
        "vessel fringe and peripapillary fine structure; not a trained NV detector."
    )
    return NVEstimate(
        count=total,
        high=high,
        medium=medium,
        low=low,
        mask=candidate if total > 0 else None,
        available=True,
        method="heuristic_v1",
        note=note,
    )


def estimate_neovascularization(
    img_bgr: np.ndarray,
    vessel_mask: np.ndarray,
    disc_mask: Optional[np.ndarray] = None,
    disc: Optional[Tuple[int, int, int]] = None,
    hemorrhage_mask: Optional[np.ndarray] = None,
    nv_model: Any = None,
    unet_predict_fn=None,
) -> NVEstimate:
    """Model-based NV when checkpoint exists; otherwise heuristic_v1."""
    if nv_model is not None and unet_predict_fn is not None:
        try:
            mask = unet_predict_fn(nv_model, img_bgr, threshold=0.45)
            mask = cv2.bitwise_and(mask, annulus := _annulus_mask(img_bgr.shape[:2], disc))
            if disc_mask is not None:
                mask = cv2.bitwise_and(mask, cv2.bitwise_not(disc_mask))
            total, high, medium, low = _count_nv_components(mask)
            total = min(total, 50)
            return NVEstimate(
                count=total,
                high=high,
                medium=medium,
                low=low,
                mask=mask if total > 0 else None,
                available=True,
                method="nv_unet",
                note="Neovascularization estimated from nv_unet.pth segmentation (research checkpoint).",
            )
        except Exception as exc:
            note = f"NV U-Net failed ({exc}); fell back to heuristic_v1."
            est = estimate_nv_heuristic_v1(
                img_bgr,
                vessel_mask,
                disc_mask=disc_mask,
                disc=disc,
                hemorrhage_mask=hemorrhage_mask,
            )
            return NVEstimate(
                count=est.count,
                high=est.high,
                medium=est.medium,
                low=est.low,
                mask=est.mask,
                available=est.available,
                method="heuristic_v1",
                note=note,
            )

    return estimate_nv_heuristic_v1(
        img_bgr, vessel_mask, disc_mask=disc_mask, disc=disc, hemorrhage_mask=hemorrhage_mask
    )


def nv_dict_from_estimate(est: NVEstimate) -> Dict[str, Any]:
    return {
        "mask": est.mask,
        "total": est.count,
        "high": est.high,
        "medium": est.medium,
        "low": est.low,
        "source": est.method if est.available else "unavailable",
        "available": est.available,
        "note": est.note,
        "method": est.method,
    }