
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import cv2
from src.quality.utils import load_image, resize_image
from src.lesions.lesion_analysis import analyze_lesions

def print_lesion_type(name, result):
    print(f"\n{name}:")
    print(f"  {result.total} detected")
    print(f"  High confidence:   {result.high}")
    print(f"  Medium confidence: {result.medium}")
    print(f"  Low confidence:    {result.low}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_lesion_detection.py <path_to_image>")
        sys.exit(1)

    img = resize_image(load_image(sys.argv[1]))
    result = analyze_lesions(img)

    print(f"Retinal area (pixels): {result.retinal_area:.0f}")
    print(f"Total lesions: {result.total_lesions}")
    print(f"Lesion density (per million pixels): {result.density_per_million:.2f}")

    print_lesion_type("Microaneurysms", result.microaneurysms)
    print_lesion_type("Exudates", result.exudates)
    print_lesion_type("Hemorrhages", result.hemorrhages)
    print_lesion_type("Neovascularization", result.neovascularization)