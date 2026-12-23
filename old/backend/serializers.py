"""Convert screening pipeline results into JSON-safe API payloads."""
from __future__ import annotations

import base64
from typing import Any, Dict, Optional

import cv2
import numpy as np


def _b64_image(img_bgr: Optional[np.ndarray], max_width: int = 720, quality: int = 85) -> Optional[str]:
    if img_bgr is None:
        return None
    img = img_bgr
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(h * scale)))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(x) for x in obj]
    if isinstance(obj, np.ndarray):
        if obj.size <= 64:
            return obj.tolist()
        return None
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def serialize_screening(result: Dict[str, Any], include_images: bool = True) -> Dict[str, Any]:
    grading = result.get("grading") or {}
    probs = grading.get("probabilities")
    if probs is not None:
        probs = [float(x) for x in np.asarray(probs).tolist()]

    payload: Dict[str, Any] = {
        "screening_id": result.get("screening_id"),
        "timestamp_utc": result.get("timestamp_utc"),
        "model_version": result.get("model_version"),
        "patient": result.get("patient") or {},
        "quality": _clean(result.get("quality") or {}),
        "grading": {
            "available": grading.get("available"),
            "error": grading.get("error"),
            "grade": grading.get("grade"),
            "grade_name": grading.get("grade_name"),
            "probabilities": probs,
            "confidence": float(grading["confidence"]) if grading.get("confidence") is not None else None,
            "temperature": grading.get("temperature"),
            "clinical_features": grading.get("clinical_features"),
        },
        "uncertainty": _clean(result.get("uncertainty") or {}),
        "ood": _clean({k: v for k, v in (result.get("ood") or {}).items() if k != "thresholds"}),
        "domain_shift": _clean(result.get("domain_shift") or {}),
        "lesions": _clean(result.get("lesions") or {}),
        "anatomy": _clean(
            {
                k: v
                for k, v in (result.get("anatomy") or {}).items()
                if k != "disc" or not isinstance(v, np.ndarray)
            }
        ),
        "decision": result.get("decision"),
        "decision_reason": result.get("decision_reason"),
        "referable_dr": result.get("referable_dr"),
        "grade_description": result.get("grade_description"),
        "disclaimer": result.get("disclaimer"),
        "summary": _clean(result.get("summary") or {}),
        "report_path": result.get("report_path"),
        "explainability": {
            "available": (result.get("explainability") or {}).get("available"),
            "method": (result.get("explainability") or {}).get("method"),
            "note": (result.get("explainability") or {}).get("note"),
            "target_class": (result.get("explainability") or {}).get("target_class"),
        },
        "model_status": result.get("model_status") or {},
    }

    if include_images:
        visuals = result.get("visuals") or {}
        xai = result.get("explainability") or {}
        image = result.get("image") or {}
        payload["images"] = {
            "fundus": _b64_image(image.get("display_bgr")),
            "lesion_overlay": _b64_image(visuals.get("lesion_overlay")),
            "vessel_overlay": _b64_image(visuals.get("vessel_overlay")),
            "disc_overlay": _b64_image(visuals.get("disc_overlay")),
            "gradcam_overlay": _b64_image(xai.get("overlay")),
        }
    return payload
