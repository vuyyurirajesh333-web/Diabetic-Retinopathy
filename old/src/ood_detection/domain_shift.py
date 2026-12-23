"""Domain-shift detection compatibility layer."""
from src.core.grading_ops import compute_domain_shift


def compute_domain_shift_score(img_bgr):
    if not hasattr(img_bgr, "shape"):
        raise TypeError(
            "compute_domain_shift_score expects a BGR image ndarray, not "
            f"{type(img_bgr).__name__}."
        )
    result = compute_domain_shift(img_bgr)
    if not result["available"]:
        return 0.5
    return float(result["score"])


def domain_shift_level(score):
    if score is None:
        return "Not available"
    if isinstance(score, str):
        return score
    if score < 0.90:
        return "LOW"
    if score < 0.99:
        return "MEDIUM"
    return "HIGH"
