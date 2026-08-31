import sys
import cv2
import numpy as np
from src.quality.utils import load_image, resize_image
from src.explainability.explainability import run_explainability_analysis

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_explainability.py <path_to_image>")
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