"""Explainability — genuine Grad-CAM + lesion overlays (no Sobel-as-Grad-CAM)."""
from __future__ import annotations

import cv2
import numpy as np

from src.core.grading_ops import compute_gradcam, extract_clinical_features, grade_image
from src.core.segmentation_ops import detect_lesion_masks, segment_vessels


def get_combined_lesion_mask(img_bgr: np.ndarray) -> np.ndarray:
    vessel_mask, _ = segment_vessels(img_bgr)
    lesions = detect_lesion_masks(img_bgr, vessel_mask=vessel_mask)
    combined = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    for key in ("microaneurysms", "hemorrhages", "exudates"):
        m = lesions[key]["mask"]
        if m is not None:
            combined = cv2.bitwise_or(combined, m)
    return combined


def create_evidence_map(gradcam_heatmap, lesion_mask, vessel_mask, img_bgr=None):
    if gradcam_heatmap is None:
        base = np.zeros((*lesion_mask.shape, 3), dtype=np.uint8)
    else:
        heat_u8 = np.uint8(255 * np.clip(gradcam_heatmap, 0, 1))
        base = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    lesion_color = np.zeros_like(base)
    lesion_color[lesion_mask > 0] = (0, 0, 255)
    vessel_color = np.zeros_like(base)
    vessel_color[vessel_mask > 0] = (0, 255, 0)
    evidence = cv2.addWeighted(base, 0.55, lesion_color, 0.35, 0)
    evidence = cv2.addWeighted(evidence, 0.75, vessel_color, 0.25, 0)
    if img_bgr is not None:
        evidence = cv2.addWeighted(img_bgr, 0.35, evidence, 0.65, 0)
    return evidence


def compute_explanation_consistency(gradcam, lesion_mask, threshold=0.5):
    if gradcam is None:
        return {"iou": None, "dice": None, "coverage": None, "available": False}
    gradcam_bin = (gradcam > threshold).astype(np.uint8)
    lesion_bin = (lesion_mask > 0).astype(np.uint8)
    intersection = np.logical_and(gradcam_bin, lesion_bin).sum()
    union = np.logical_or(gradcam_bin, lesion_bin).sum()
    gradcam_area = gradcam_bin.sum()
    lesion_area = lesion_bin.sum()
    return {
        "iou": float(intersection / (union + 1e-6)),
        "dice": float(2 * intersection / (gradcam_area + lesion_area + 1e-6)),
        "coverage": float(intersection / (lesion_area + 1e-6)),
        "available": True,
        "note": "IoU between Grad-CAM saliency and lesion segmentation (related but not equivalent concepts).",
    }


def run_explainability_analysis(img_bgr: np.ndarray) -> dict:
    feats, details = extract_clinical_features(img_bgr)
    grading = grade_image(img_bgr, clinical_feats=feats)
    target = grading["grade"] if grading.get("available") else None
    grad = compute_gradcam(img_bgr, feats, target_class=target)
    vessel_mask = details["vessel_mask"]
    lesion_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    # Resize masks if clinical path used smaller image
    vis = details["cache_image"]
    for key in ("microaneurysms", "hemorrhages", "exudates"):
        m = details["lesions"][key]["mask"]
        if m is None:
            continue
        if m.shape[:2] != img_bgr.shape[:2]:
            m = cv2.resize(m, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        lesion_mask = cv2.bitwise_or(lesion_mask, m)
    if vessel_mask.shape[:2] != img_bgr.shape[:2]:
        vessel_mask = cv2.resize(
            vessel_mask, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    heatmap = grad.get("heatmap")
    evidence_map = create_evidence_map(heatmap, lesion_mask, vessel_mask, img_bgr=img_bgr)
    consistency = compute_explanation_consistency(heatmap, lesion_mask)

    return {
        "gradcam": heatmap,
        "gradcam_overlay": grad.get("overlay"),
        "lesion_mask": lesion_mask,
        "vessel_mask": vessel_mask,
        "evidence_map": evidence_map,
        "consistency": consistency,
        "available": bool(grad.get("available")),
        "method": grad.get("method"),
        "note": grad.get("note"),
        "target_class": grad.get("target_class"),
    }


# Deprecated alias — kept so old imports do not call Sobel Grad-CAM
def generate_gradcam_approximation(img_bgr: np.ndarray) -> np.ndarray:
    """Deprecated. Use run_explainability_analysis / compute_gradcam."""
    result = run_explainability_analysis(img_bgr)
    if result["gradcam"] is None:
        return np.zeros(img_bgr.shape[:2], dtype=np.float32)
    return result["gradcam"]
