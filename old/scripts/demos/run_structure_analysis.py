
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
from src.segmentation.retinal_structure import analyze_retinal_structure

def draw_results(img, result):
    img_out = img.copy()

    # Draw vessels (green overlay)
    vessel_mask = result["vessel_mask"]
    img_out[vessel_mask > 0] = (0, 255, 0)

    # Draw optic disc (blue circle)
    if result["disc_center"] is not None:
        cx, cy = result["disc_center"]
        r = result["disc_radius"]
        cv2.circle(img_out, (cx, cy), r, (255, 0, 0), 2)

    # Draw fovea (red circle)
    if result["fovea_center"] is not None:
        fx, fy = result["fovea_center"]
        cv2.circle(img_out, (fx, fy), 5, (0, 0, 255), -1)

    # Draw region boundaries (optional)
    # We'll draw a cross through disc center using region axes
    if result["disc_center"] is not None:
        cx, cy = result["disc_center"]
        # Use region_mapper? We don't have axes stored, but we can skip for now.

    return img_out

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_structure_analysis.py <path_to_image>")
        sys.exit(1)

    img = resize_image(load_image(sys.argv[1]))
    result = analyze_retinal_structure(img)

    print(f"Disc center: {result['disc_center']}")
    print(f"Disc radius: {result['disc_radius']}")
    print(f"Fovea center: {result['fovea_center']}")

    # Example: classify a point
    if result['region_mapper']:
        point = (100, 100)  # example
        region = result['region_mapper'](*point)
        print(f"Point {point} is in region: {region}")

    # Save visualization
    vis = draw_results(img, result)
    output_path = "outputs/structure_analysis.jpg"
    cv2.imwrite(output_path, vis)
    print(f"Visualization saved to {output_path}")