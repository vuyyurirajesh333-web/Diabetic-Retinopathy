import numpy as np
from src.quality.quality_assessment import assess_image
from src.lesions.lesion_analysis import analyze_lesions
from src.grading.ordinal import grade_with_ordinal
from src.uncertainty.uncertainty import uncertainty_from_probabilities
from src.ood_detection.ood import compute_ood_score, ood_level
from src.ood_detection.domain_shift import compute_domain_shift_score, domain_shift_level
from src.explainability.explainability import get_combined_lesion_mask


def assess_lesion_evidence(lesion_result) -> str:
    """
    Determine lesion evidence strength based on total lesions and density.
    Returns 'STRONG', 'MODERATE', or 'WEAK'.
    """
    total = lesion_result.total_lesions
    density = lesion_result.density_per_million
    if total > 50 or density > 300:
        return "STRONG"
    elif total > 10 or density > 100:
        return "MODERATE"
    else:
        return "WEAK"


def run_triage(image_path: str) -> dict:
    """
    Run the full triage engine:
    - Load image
    - Quality assessment
    - Lesion analysis
    - Grading with uncertainty
    - OOD / domain shift
    - Triage decision
    """
    from src.quality.utils import load_image, resize_image

    # Load image
    img = resize_image(load_image(image_path))

    # 1. Image quality
    quality_result = assess_image(image_path)  # uses file path
    quality_overall = quality_result.overall
    quality_status = quality_result.status  # "ACCEPT" or "REJECT"
    # For triage, consider "BAD" if overall < 40
    if quality_overall < 40:
        quality_label = "BAD"
    elif quality_overall < 60:
        quality_label = "BORDERLINE"
    else:
        quality_label = "GOOD"

    # 2. Lesions
    lesion_result = analyze_lesions(img)
    lesion_evidence = assess_lesion_evidence(lesion_result)

    # 3. Grading + probabilities
    grading_result = grade_with_ordinal(img)
    grade = grading_result["grade"]
    grade_name = grading_result["grade_name"]
    probs = grading_result["probabilities"]
    clinical = grading_result["clinical_features"]

    # 4. Uncertainty
    uncertainty_info = uncertainty_from_probabilities(probs)
    uncertainty_level = uncertainty_info["uncertainty_level"]
    confidence = uncertainty_info["confidence"]

    # 5. OOD
    ood_score = compute_ood_score(clinical)
    ood_level_str = ood_level(ood_score)

    # 6. Domain shift
    domain_score = compute_domain_shift_score(img)
    domain_level_str = domain_shift_level(domain_score)

    # 7. Triage decision rules
    if quality_label == "BAD":
        decision = "RECAPTURE"
        reason = "Image quality is too poor for reliable assessment."
    elif (uncertainty_level == "HIGH") or (ood_level_str == "HIGH") or (domain_level_str == "HIGH"):
        decision = "HUMAN REVIEW"
        reason = "High uncertainty or domain shift detected."
    elif quality_label == "BORDERLINE" or uncertainty_level == "MEDIUM" or ood_level_str == "MEDIUM":
        decision = "HUMAN REVIEW"
        reason = "Borderline quality or moderate uncertainty."
    else:
        # Quality good, uncertainty low, OOD low, domain shift low
        if grade >= 2 and lesion_evidence != "WEAK":
            decision = "REFER TO DOCTOR"
            reason = "Moderate or severe DR suspected with strong evidence."
        else:
            decision = "HUMAN REVIEW"
            reason = "Mild or no DR, but confirmation by specialist recommended."

    # Compile result
    result = {
        "quality": {
            "overall": quality_overall,
            "label": quality_label
        },
        "grade": grade,
        "grade_name": grade_name,
        "confidence": confidence,
        "uncertainty": uncertainty_level,
        "ood": ood_level_str,
        "domain_shift": domain_level_str,
        "lesion_evidence": lesion_evidence,
        "decision": decision,
        "reason": reason,
        "clinical_features": clinical
    }
    return result


def print_triage_summary(result: dict):
    """Pretty print triage output."""
    print("\n" + "="*50)
    print("TRIAGE ENGINE")
    print("="*50)
    print(f"Image quality       {result['quality']['label']} (overall: {result['quality']['overall']:.0f}%)")
    print(f"DR severity         LEVEL {result['grade']} ({result['grade_name']})")
    print(f"Confidence          {result['confidence']*100:.0f}%")
    print(f"Uncertainty         {result['uncertainty']}")
    print(f"OOD                 {result['ood']}")
    print(f"Domain shift        {result['domain_shift']}")
    print(f"Lesion evidence     {result['lesion_evidence']}")
    print("-"*50)
    print(f"DECISION: {result['decision']}")
    print(f"Reason: {result['reason']}")
    print("="*50)