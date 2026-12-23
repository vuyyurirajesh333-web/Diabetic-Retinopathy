
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import cv2
import numpy as np
from src.quality.utils import load_image, resize_image
from src.explainability.explainability import run_explainability_analysis

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_explainability.py <path_to_image>")
        sys.exit(1)

    img = resize_image(load_image(sys.argv[1]))
    result = run_explainability_analysis(img)

    # Print consistency metrics
    print("Explanation consistency metrics:")
    print(f"  IoU between Grad-CAM and lesions: {result['consistency']['iou']:.3f}")
    print(f"  Dice coefficient: {result['consistency']['dice']:.3f}")
    print(f"  Lesion coverage by attention: {result['consistency']['coverage']*100:.1f}%")

    # Save evidence map
    output_path = "outputs/evidence_map.jpg"
    cv2.imwrite(output_path, result["evidence_map"])
    print(f"Evidence map saved to: {output_path}")