
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

from src.core.pipeline import run_screening


def assess_full(image_path):
    result = run_screening(image_path=image_path, include_gradcam=False)
    grading = result["grading"]
    unc = result["uncertainty"]
    ood = result["ood"]
    domain = result["domain_shift"]

    if not grading.get("available"):
        print(f"Grading unavailable: {grading.get('error')}")
        sys.exit(2)

    print(f"DR Level: {grading['grade']} ({grading['grade_name']})")
    print(f"Confidence = {(unc['confidence'] or 0)*100:.1f}%")
    print(f"Uncertainty = {unc['uncertainty_level']}")
    if ood.get("score") is not None:
        print(f"OOD score = {ood['level']} (score={ood['score']:.3f})")
    else:
        print(f"OOD score = {ood['level']}")
    if domain.get("score") is not None:
        print(f"Domain shift = {domain['level']} (score={domain['score']:.3f})")
    else:
        print(f"Domain shift = {domain['level']}")
    print(f"\nDecision: {result['decision']}")
    print(f"Reason: {result['decision_reason']}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_full_ai.py <path_to_image>")
        sys.exit(1)
    assess_full(sys.argv[1])
