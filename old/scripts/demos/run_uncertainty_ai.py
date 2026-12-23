
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

from src.core.pipeline import run_screening


def main(image_path: str):
    result = run_screening(image_path=image_path, include_gradcam=False, include_mc_dropout=True)
    grading = result["grading"]
    if not grading.get("available"):
        print(f"Grading unavailable: {grading.get('error')}")
        sys.exit(2)

    print(f"Grade: {grading['grade']} ({grading['grade_name']})")
    print(f"Entropy uncertainty: {result['uncertainty']['uncertainty_level']}")
    mc = result["uncertainty_mc"]
    if mc.get("available"):
        print(f"MC dropout uncertainty: {mc['uncertainty_level']} (var={mc['variance']:.4f})")
    else:
        print(f"MC dropout: {mc.get('note', 'Not available')}")
    print(f"OOD: {result['ood']['level']}")
    print(f"Domain shift: {result['domain_shift']['level']}")
    print(f"Decision: {result['decision']}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_uncertainty_ai.py <path_to_image>")
        sys.exit(1)
    main(sys.argv[1])
