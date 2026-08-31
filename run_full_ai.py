import sys
from src.quality.utils import load_image, resize_image
from src.grading.ordinal import grade_with_ordinal
from src.uncertainty.uncertainty import uncertainty_from_probabilities
from src.ood_detection.ood import compute_ood_score, ood_level
from src.ood_detection.domain_shift import compute_domain_shift_score, domain_shift_level

def assess_full(image_path):
    # Load image
    img = resize_image(load_image(image_path))

    # 1. Grading with ordinal probabilities
    grading_result = grade_with_ordinal(img)
    probs = grading_result["probabilities"]
    grade = grading_result["grade"]
    grade_name = grading_result["grade_name"]
    clinical = grading_result["clinical_features"]

    # 2. Uncertainty from probabilities
    uncertainty_info = uncertainty_from_probabilities(probs)

    # 3. OOD score from clinical features
    ood_score = compute_ood_score(clinical)
    ood_level_str = ood_level(ood_score)

    # 4. Domain shift score from image statistics
    domain_score = compute_domain_shift_score(img)
    domain_level_str = domain_shift_level(domain_score)

    # 5. Decision logic
    # Trust only if uncertainty LOW, OOD LOW, and domain shift LOW
    if (uncertainty_info["uncertainty_level"] == "LOW" and
        ood_level_str == "LOW" and
        domain_level_str == "LOW"):
        decision = "AI prediction trusted"
    else:
        decision = "⚠️ HUMAN REVIEW REQUIRED"

    # Print results
    print(f"DR Level: {grade} ({grade_name})")
    print(f"Confidence = {uncertainty_info['confidence']*100:.1f}%")
    print(f"Uncertainty = {uncertainty_info['uncertainty_level']}")
    print(f"OOD score = {ood_level_str} (score={ood_score:.2f})")
    print(f"Domain shift = {domain_level_str} (score={domain_score:.2f})")
    print(f"\nDecision: {decision}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_full_ai.py <path_to_image>")
        sys.exit(1)
    assess_full(sys.argv[1])