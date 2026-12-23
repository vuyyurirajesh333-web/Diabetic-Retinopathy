"""Human-readable trust panel from a single screening result."""
from src.core.pipeline import run_screening


def generate_trust_panel(image_path: str) -> str:
    result = run_screening(image_path=image_path, include_gradcam=True)
    grading = result["grading"]
    quality = result["quality"]
    unc = result["uncertainty"]
    ood = result["ood"]
    domain = result["domain_shift"]
    lesions = result["lesions"]
    xai = result["explainability"]

    positives, negatives = [], []

    if quality["label"] == "GOOD":
        positives.append("Image quality is good")
    elif quality["label"] == "BORDERLINE":
        negatives.append("Image quality is borderline")
    else:
        negatives.append("Poor image quality")

    conf = unc.get("confidence")
    if conf is not None and conf >= 0.8:
        positives.append("High prediction confidence")
    elif conf is not None and conf < 0.5:
        negatives.append("Low prediction confidence")

    if unc.get("uncertainty_level") == "LOW":
        positives.append("Low predictive entropy")
    elif unc.get("uncertainty_level") == "MEDIUM":
        negatives.append("Moderate predictive entropy")
    elif unc.get("uncertainty_level") == "HIGH":
        negatives.append("High predictive entropy")

    if ood.get("level") == "LOW":
        positives.append("Within training distribution (OOD low)")
    elif ood.get("level") == "MEDIUM":
        negatives.append("Possible out-of-distribution (OOD medium)")
    elif ood.get("level") == "HIGH":
        negatives.append("High out-of-distribution score")

    if domain.get("level") == "LOW":
        positives.append("Low domain-shift score")
    elif domain.get("level") in ("MEDIUM", "HIGH"):
        negatives.append(f"Domain-shift level: {domain.get('level')}")

    if lesions.get("evidence") == "STRONG":
        positives.append("Strong lesion evidence from segmentation models")
    elif lesions.get("evidence") == "WEAK":
        negatives.append("Weak lesion evidence")

    if xai.get("available"):
        positives.append(f"Grad-CAM available ({xai.get('method')})")
    else:
        negatives.append("Model attribution unavailable")

    lines = [
        "WHY REVIEW THIS RESULT?",
        "=" * 40,
        f"Decision: {result['decision']}",
        f"Reason: {result['decision_reason']}",
        "",
        "Supporting factors:",
    ]
    lines += [f"  + {p}" for p in positives] or ["  (none)"]
    lines.append("Caution factors:")
    lines += [f"  - {n}" for n in negatives] or ["  (none)"]
    lines += ["", result["disclaimer"]]
    return "\n".join(lines)
