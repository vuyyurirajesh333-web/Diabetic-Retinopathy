"""Backwards-compatible ordinal grading wrapper → core grading pipeline."""
from src.core.constants import GRADE_NAMES
from src.core.grading_ops import grade_image


def grade_with_ordinal(img_bgr, use_temperature=True):
    """
    Predict DR grade using evidence-aware model with optional temperature scaling.
    Never returns random predictions — fails closed if model unavailable.
    """
    result = grade_image(img_bgr, use_temperature=use_temperature)
    if not result["available"]:
        return {
            "grade": None,
            "grade_name": None,
            "probabilities": None,
            "clinical_features": {},
            "available": False,
            "error": result.get("error") or "Grading model unavailable.",
        }
    return {
        "grade": result["grade"],
        "grade_name": result["grade_name"],
        "probabilities": result["probabilities"],
        "clinical_features": result["clinical_features"],
        "available": True,
        "error": None,
        "temperature": result.get("temperature"),
        "confidence": result.get("confidence"),
    }


# Re-export names used elsewhere
__all__ = ["grade_with_ordinal", "GRADE_NAMES"]
