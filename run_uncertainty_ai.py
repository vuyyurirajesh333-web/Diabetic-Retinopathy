import sys
from src.quality.utils import load_image, resize_image
from src.grading.ordinal import grade_with_ordinal
from src.uncertainty.uncertainty import uncertainty_from_probabilities
from src.ood_detection.ood import compute_ood_score, ood_level

def assess_with_uncertainty(image_path):
    # Load image
    img = resize_image(load_image(image_path))

    # Get ordinal grading result (contains probabilities and clinical features)
    grading_result = grade_with_ordinal(img)
    probs = grading_result["probabilities"]
    grade = grading_result["grade"]
    grade_name = grading_result["grade_name"]
    clinical = grading_result["clinical_features"]

    # Uncertainty from probabilities
    uncertainty_info = uncertainty_from_probabilities(probs)

    # OOD score from clinical features
    ood_score = compute_ood_score(clinical)
    ood_level_str = ood_level(ood_score)

    # Decision rule
    # Trust if uncertainty LOW and OOD LOW
    # Human review if uncertainty HIGH or OOD HIGH
    if uncertainty_info["uncertainty_level"] == "LOW" and ood_level_str == "LOW":
        decision = "AI prediction trusted"
    else:
        decision = "⚠️ HUMAN REVIEW REQUIRED"

    # Output
    print(f"DR Level: {grade} ({grade_name})")
    print(f"Confidence = {uncertainty_info['confidence']*100:.1f}%")
    print(f"Uncertainty = {uncertainty_info['uncertainty_level']}")
    print(f"OOD score = {ood_level_str} (score={ood_score:.2f})")
    print(f"\nDecision: {decision}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_uncertainty_ai.py <path_to_image>")
        sys.exit(1)
    assess_with_uncertainty(sys.argv[1])