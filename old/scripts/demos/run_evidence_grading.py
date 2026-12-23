
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

from src.quality.utils import load_image, resize_image
from src.grading.evidence_aware import grade_with_evidence

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_evidence_grading.py <path_to_image>")
        sys.exit(1)

    img = resize_image(load_image(sys.argv[1]))
    result = grade_with_evidence(img)

    print(f"DR Grade: {result['grade']} ({result['grade_name']})")
    print("\nClass probabilities (No DR, Mild, Moderate, Severe, Proliferative):")
    for i, prob in enumerate(result['probabilities']):
        print(f"  {i}: {prob:.4f}")
    print("\nClinical features used:")
    for k, v in result['clinical_features'].items():
        print(f"  {k}: {v}")