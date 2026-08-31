import sys
from src.quality.utils import load_image, resize_image
from src.grading.ordinal import grade_with_ordinal

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_ordinal_grading.py <path_to_image>")
        sys.exit(1)

    img = resize_image(load_image(sys.argv[1]))
    result = grade_with_ordinal(img)

    print(f"Predicted: Level {result['grade']} ({result['grade_name']})")
    print("\nProbability:")
    level_names = ["Level 0: No DR", "Level 1: Mild", "Level 2: Moderate",
                   "Level 3: Severe", "Level 4: Proliferative"]
    for i, prob in enumerate(result['probabilities']):
        print(f"{level_names[i]}: {prob*100:.1f}%")

    print("\nClinical features used:")
    for k, v in result['clinical_features'].items():
        print(f"  {k}: {v}")