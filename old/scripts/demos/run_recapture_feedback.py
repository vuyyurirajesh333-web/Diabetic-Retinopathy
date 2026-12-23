
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

from src.quality.quality_assessment import assess_image
from src.quality.recapture_instructions import generate_recapture_instructions

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_recapture_feedback.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    quality = assess_image(image_path)

    print("IMAGE QUALITY ASSESSMENT")
    print(f"Focus: {quality.focus}%")
    print(f"Illumination: {quality.illumination}%")
    print(f"FOV: {quality.fov}%")
    print(f"Contrast: {quality.contrast}%")
    print(f"Artifact level: {quality.artifact_level}%")
    print(f"Overall: {quality.overall}%")
    print(f"STATUS: {quality.status}")

    if quality.status == "REJECT":
        print("\n" + "="*50)
        print("IMAGE REJECTED")
        feedback = generate_recapture_instructions(quality)
        print("Reasons:")
        for reason in feedback["reasons"]:
            print(f"  - {reason}")
        print("\nInstructions:")
        for instruction in feedback["instructions"]:
            print(f"  - {instruction}")
        print("="*50)
    else:
        print("\nImage quality acceptable.")