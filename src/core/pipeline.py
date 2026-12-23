"""The screening pipeline: one photo in, one structured result out."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import uuid4

import cv2
import numpy as np

from src.core.constants import DISCLAIMER, GRADE_DESCRIPTIONS, LESION_COLOURS
from src.core.fundus_preprocess import square_retina
from src.core.grading_ops import (
    compute_gradcam, compute_ood, compute_quality, grade_image, uncertainty_from_probabilities, uncertainty_mc_dropout,
)
from src.core.image_utils import load_image
from src.core.model_registry import get_registry
from src.core.runtime_config import triage_runtime_options
from src.core.segmentation_ops import LESION_KEYS, analyse_retina
from src.enhancement.enhance import red_free
from src.quality.recapture_instructions import recapture_advice
from src.triage.rules import RECAPTURE, decide

DISPLAY = 1000


def _to_display(mask: np.ndarray) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), (DISPLAY, DISPLAY), interpolation=cv2.INTER_NEAREST)


def draw_lesions(photo: np.ndarray, retina: Dict[str, Any]) -> np.ndarray:
    """Outline every lesion blob, one colour per type. The photo stays readable."""
    out = photo.copy()
    for key in LESION_KEYS:
        lesion = retina["lesions"].get(key)
        if lesion is None or not lesion["total"]:
            continue
        grown = cv2.dilate(_to_display(lesion["mask"]), np.ones((5, 5), np.uint8))
        lines, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, lines, -1, LESION_COLOURS[key]["bgr"], 2, cv2.LINE_AA)
    return out


def draw_anatomy(photo: np.ndarray, retina: Dict[str, Any]) -> np.ndarray:
    out = photo.copy()
    if retina["vessel_mask"] is not None:
        on = _to_display(retina["vessel_mask"]) > 0
        out[on] = (0.45 * out[on] + 0.55 * np.array([200, 120, 40])).astype(np.uint8)
    if retina["disc_mask"].any():
        lines, _ = cv2.findContours(_to_display(retina["disc_mask"]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, lines, -1, (255, 255, 255), 3, cv2.LINE_AA)
    if retina["landmarks"]["fovea"]:
        x, y = (int(v * DISPLAY) for v in retina["landmarks"]["fovea"])
        width = retina["disc_diameter"] or 0.14
        cv2.drawMarker(out, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 28, 3, cv2.LINE_AA)
        cv2.circle(out, (x, y), int(width * DISPLAY), (255, 255, 255), 2, cv2.LINE_AA)
    return out


def lesion_conflict(grade: Optional[int], retina: Dict[str, Any], limits: Dict[str, Any]) -> bool:
    """True when a photo graded 'no DR' has more lesion marks than healthy photos usually get."""
    if grade != 0 or not retina["lesions"] or not limits:
        return False
    return any(retina["lesions"][k]["total"] > limits.get(k, 1e9) for k in LESION_KEYS)


def run_screening(
    image_path: Optional[str] = None,
    img_bgr: Optional[np.ndarray] = None,
    patient: Optional[Dict[str, Any]] = None,
    include_gradcam: bool = True,
    include_mc_dropout: bool = False,
) -> Dict[str, Any]:
    if img_bgr is None:
        if not image_path:
            raise ValueError("Either image_path or img_bgr is required.")
        img_bgr = load_image(image_path)

    registry = get_registry()
    photo, _ = square_retina(img_bgr, DISPLAY)
    quality = compute_quality(img_bgr, image_path=image_path)
    usable = quality["status"] != "REJECT"

    if usable:
        grading = grade_image(img_bgr)
    else:
        # A grade on an unusable photo would look like a real result. Do not make one.
        grading = {"available": False, "error": "Not graded: the photo is not usable.", "grade": None, "grade_name": None,
                   "probabilities": None, "p_any_dr": None, "p_referable": None, "p_vt": None, "confidence": None}
    if grading["available"]:
        uncertainty = uncertainty_from_probabilities(grading["probabilities"])
        mc = uncertainty_mc_dropout(img_bgr) if include_mc_dropout else {"available": False, "note": "Not requested."}
        ood = compute_ood(img_bgr)
    else:
        uncertainty = {"entropy": None, "normalized_entropy": None, "confidence": None,
                       "uncertainty_level": "Not available", "method": "none"}
        mc = {"available": False, "note": "Not graded."}
        ood = {"available": False, "score": None, "level": "Not available", "note": "Not graded."}

    retina = analyse_retina(img_bgr) if usable else None
    heatmap = {"available": False, "overlay": None, "note": "Not computed."}
    if include_gradcam and grading["available"]:
        try:
            heatmap = compute_gradcam(img_bgr, grading["grade"])
        except Exception as exc:
            heatmap = {"available": False, "overlay": None, "note": f"The heatmap could not be made: {exc}"}

    lesions: Dict[str, Any] = {"available": bool(retina and retina["lesions"])}
    if lesions["available"]:
        for key in LESION_KEYS:
            lesions[key] = retina["lesions"][key]["total"]
        lesions["area_percent"] = {k: round(retina["lesions"][k]["area_percent"], 3) for k in LESION_KEYS}
        lesions["total_lesions"] = sum(lesions[k] for k in LESION_KEYS)
        lesions["hemorrhage_quadrants"] = retina["hemorrhage_quadrants"]
    lesions["neovascularization"] = "Not assessed"
    lesions["neovascularization_note"] = (
        "No labelled examples of new vessels are available to this project, so the lesion model cannot mark them. "
        "The overall grade can still point to proliferative disease."
    )
    macula = retina["macula"] if retina else {"available": False, "exudates_near_fovea": None}
    limits = (registry.meta.get("lesions") or {}).get("healthy_limits") or {}

    now = datetime.now(timezone.utc)
    result: Dict[str, Any] = {
        "screening_id": f"RS-{now.strftime('%Y%m%d')}-{uuid4().hex[:8].upper()}",
        "timestamp_utc": now.isoformat(),
        "model_version": registry.model_version,
        "patient": patient or {},
        "image": {"path": image_path, "shape": list(img_bgr.shape), "display_bgr": photo},
        "quality": quality,
        "photo_advice": [] if quality["label"] == "GOOD" else recapture_advice(quality),
        "grading": grading,
        "uncertainty": uncertainty,
        "uncertainty_mc": mc,
        "ood": ood,
        "lesions": lesions,
        "macula": macula,
        "lesion_conflict": bool(retina) and lesion_conflict(grading["grade"], retina, limits),
        "anatomy": {
            "vessel_density": retina["vessel_density"] if retina else None,
            "disc_diameter": retina["disc_diameter"] if retina else None,
            "optic_disc": retina["landmarks"]["optic_disc"] if retina else None,
            "fovea": retina["landmarks"]["fovea"] if retina else None,
        },
        "visuals": {
            "lesion_overlay": draw_lesions(photo, retina) if lesions["available"] else None,
            "red_free": red_free(photo) if usable else None,
            "anatomy_overlay": draw_anatomy(photo, retina)
            if retina and (retina["landmarks"]["available"] or retina["vessel_mask"] is not None) else None,
        },
        "explainability": heatmap,
        "model_status": registry.summary(),
        "disclaimer": DISCLAIMER,
        "grade_description": GRADE_DESCRIPTIONS.get(grading["grade"]),
    }

    options = triage_runtime_options()
    if options["referable_probability_threshold"] is None:
        options["referable_probability_threshold"] = (registry.meta.get("grading") or {}).get("referable_threshold", 0.5)
    triage = decide(result, options)
    result.update(
        decision=triage["decision"], decision_reason=triage["reason"], urgency=triage["urgency"],
        timing=triage["timing"], flags=triage["flags"],
        referable_threshold=options["referable_probability_threshold"],
        referable_dr=None if triage["decision"] == RECAPTURE or grading["p_referable"] is None
        else bool(grading["grade"] >= 2 or grading["p_referable"] >= options["referable_probability_threshold"]),
    )
    result["summary"] = {
        "screening_id": result["screening_id"], "grade": grading["grade"], "grade_name": grading["grade_name"],
        "confidence": uncertainty["confidence"], "uncertainty": uncertainty["uncertainty_level"], "ood": ood["level"],
        "quality": quality["overall"], "quality_label": quality["label"], "decision": result["decision"],
        "timestamp_utc": result["timestamp_utc"], "model_version": result["model_version"],
        "p_referable": grading["p_referable"], "p_vt": grading["p_vt"],
    }
    return result
