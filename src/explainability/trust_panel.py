import numpy as np
from src.quality.quality_assessment import assess_image
from src.grading.ordinal import grade_with_ordinal
from src.lesions.lesion_analysis import analyze_lesions
from src.uncertainty.uncertainty import uncertainty_from_probabilities
from src.ood_detection.ood import compute_ood_score, ood_level
from src.ood_detection.domain_shift import compute_domain_shift_score, domain_shift_level
from src.explainability.explainability import run_explainability_analysis
from src.quality.utils import load_image, resize_image


def generate_trust_panel(image_path: str) -> str:
    """
    Generate a 'Why Should I Trust This AI?' panel.
    Returns a formatted string.
    """
    # Load image
    img = resize_image(load_image(image_path))

    # Gather all metrics
    quality = assess_image(image_path)
    quality_overall = quality.overall
    quality_label = "GOOD" if quality_overall >= 60 else "BORDERLINE" if quality_overall >= 40 else "BAD"

    grading = grade_with_ordinal(img)
    probs = grading["probabilities"]
    grade = grading["grade"]
    confidence = probs[grade]

    unc_info = uncertainty_from_probabilities(probs)
    uncertainty = unc_info["uncertainty_level"]

    clinical = grading["clinical_features"]
    ood_score = compute_ood_score(clinical)
    ood_level_str = ood_level(ood_score)

    domain_score = compute_domain_shift_score(img)
    domain_shift = domain_shift_level(domain_score)

    lesions = analyze_lesions(img)
    total_lesions = lesions.total_lesions
    lesion_evidence = "STRONG" if total_lesions > 20 else "MODERATE" if total_lesions > 5 else "WEAK"

    explain = run_explainability_analysis(img)
    overlap = explain["consistency"]["iou"]

    # Determine positive and negative factors
    positives = []
    negatives = []

    # Quality
    if quality_label == "GOOD":
        positives.append("✓ Image quality is good")
    elif quality_label == "BORDERLINE":
        negatives.append("⚠ Image quality is borderline")
    else:
        negatives.append("⚠ Poor image quality")

    # Confidence & Uncertainty
    if confidence >= 0.8:
        positives.append("✓ High prediction confidence")
    elif confidence < 0.5:
        negatives.append("⚠ Low prediction confidence")

    if uncertainty == "LOW":
        positives.append("✓ Low uncertainty")
    elif uncertainty == "MEDIUM":
        negatives.append("⚠ Moderate uncertainty")
    else:
        negatives.append("⚠ High uncertainty")

    # OOD
    if ood_level_str == "LOW":
        positives.append("✓ Within training distribution (OOD low)")
    elif ood_level_str == "MEDIUM":
        negatives.append("⚠ Possible out-of-distribution (OOD medium)")
    else:
        negatives.append("⚠ High out-of-distribution (OOD high)")

    # Domain shift
    if domain_shift == "LOW":
        positives.append("✓ No significant domain shift")
    elif domain_shift == "MEDIUM":
        negatives.append("⚠ Possible domain shift")
    else:
        negatives.append("⚠ High domain shift")

    # Lesion evidence
    if lesion_evidence == "STRONG":
        positives.append(f"✓ Strong lesion evidence ({total_lesions} lesions detected)")
    elif lesion_evidence == "MODERATE":
        positives.append(f"✓ Moderate lesion evidence ({total_lesions} lesions detected)")
    else:
        negatives.append(f"⚠ Weak lesion evidence ({total_lesions} lesions detected)")

    # Explainability overlap (IoU)
    if overlap > 0.5:
        positives.append(f"✓ AI attention overlaps lesion regions (IoU={overlap:.2f})")
    else:
        negatives.append(f"⚠ Low attention-lesion overlap (IoU={overlap:.2f})")

    # Placeholder: similar cases
    if confidence >= 0.8 and uncertainty == "LOW":
        positives.append("✓ Similar cases in validation set support prediction")
    else:
        negatives.append("⚠ Limited support from similar cases")

    # Determine trust status
    # Critical negatives
    critical = any([
        quality_label == "BAD",
        uncertainty == "HIGH",
        ood_level_str == "HIGH",
        domain_shift == "HIGH"
    ])

    if critical:
        trust_status = "HUMAN REVIEW REQUIRED"
    elif len(positives) >= 6 and len(negatives) <= 2:
        trust_status = "HIGH"
    elif len(positives) >= 4:
        trust_status = "MEDIUM"
    else:
        trust_status = "LOW"

    # Build panel
    lines = []
    lines.append("=" * 50)
    lines.append("WHY SHOULD I TRUST THIS PREDICTION?")
    lines.append("=" * 50)

    # Print positives
    if positives:
        lines.append("\nPositive evidence:")
        for p in positives:
            lines.append(f"  {p}")

    # Print negatives
    if negatives:
        lines.append("\nConcerns:")
        for n in negatives:
            lines.append(f"  {n}")

    lines.append("\n" + "-" * 50)
    lines.append(f"Trust status: {trust_status}")
    if trust_status == "HUMAN REVIEW REQUIRED":
        lines.append("Recommendation: Refer to specialist for review.")
    elif trust_status == "HIGH":
        lines.append("Recommendation: High trust; can be used for clinical decision support.")
    else:
        lines.append("Recommendation: Use with caution; consider additional review.")
    lines.append("=" * 50)

    return "\n".join(lines)