"""OOD detection compatibility layer."""
from src.core.grading_ops import compute_ood


def compute_ood_score(img_bgr):
    """
    Returns OOD score in [0, 1] (empirical percentile), or 0.5 if unavailable.
    Expects a BGR numpy image — not a clinical feature dict.
    """
    if not hasattr(img_bgr, "shape"):
        raise TypeError(
            "compute_ood_score expects a BGR image ndarray, not "
            f"{type(img_bgr).__name__}."
        )
    result = compute_ood(img_bgr)
    if not result["available"]:
        return 0.5
    return float(result["score"])


def ood_level(score):
    if score is None:
        return "Not available"
    if isinstance(score, str):
        return score
    if score < 0.90:
        return "LOW"
    if score < 0.99:
        return "MEDIUM"
    return "HIGH"
