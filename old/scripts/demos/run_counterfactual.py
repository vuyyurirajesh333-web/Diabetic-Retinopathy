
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
from src.grading.ordinal import grade_with_ordinal
from src.explainability.explainability import get_combined_lesion_mask


def mask_lesion_regions(img_bgr: np.ndarray, lesion_mask: np.ndarray) -> np.ndarray:
    """
    Replace lesion regions with the median intensity of the surrounding area.
    For simplicity, we fill with the mean color of the whole image.
    """
    # Compute mean BGR color of the entire image (excluding black background if possible)
    mask_nonblack = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) > 10
    mean_color = cv2.mean(img_bgr, mask=mask_nonblack.astype(np.uint8))[:3]
    mean_color = tuple(int(c) for c in mean_color)

    masked_img = img_bgr.copy()
    masked_img[lesion_mask > 0] = mean_color  # set to mean color
    return masked_img


def run_counterfactual(image_path: str):
    # Load and resize
    img = resize_image(load_image(image_path))

    # 1. Original prediction
    print("--- Original Prediction ---")
    result_original = grade_with_ordinal(img)
    grade_original = result_original["grade"]
    grade_name_original = result_original["grade_name"]
    probs_original = result_original["probabilities"]
    print(f"DR Level: {grade_original} ({grade_name_original})")
    print("Probabilities (0-4):", np.round(probs_original, 3))

    # 2. Get lesion mask
    lesion_mask = get_combined_lesion_mask(img)
    lesion_frac = np.mean(lesion_mask > 0)
    print(f"\nLesion mask coverage: {lesion_frac*100:.2f}% of image")
    if lesion_frac == 0:
        print("No lesions detected; counterfactual cannot be performed.")
        return

    # 3. Mask lesions and re-predict
    masked_img = mask_lesion_regions(img, lesion_mask)

    print("\n--- Prediction After Masking Lesions ---")
    result_masked = grade_with_ordinal(masked_img)
    grade_masked = result_masked["grade"]
    grade_name_masked = result_masked["grade_name"]
    probs_masked = result_masked["probabilities"]
    print(f"DR Level: {grade_masked} ({grade_name_masked})")
    print("Probabilities (0-4):", np.round(probs_masked, 3))

    # 4. Compare
    if grade_masked != grade_original:
        print("\n✅ Prediction changed after masking the detected lesion region.")
        print("This suggests the model is using those regions for its decision.")
    else:
        print("\n❌ Prediction did not change after masking lesions.")
        print("The model may not be relying heavily on these regions, or the lesion mask is inaccurate.")

    # Optional: save masked image
    output_path = "outputs/counterfactual_masked.jpg"
    cv2.imwrite(output_path, masked_img)
    print(f"\nMasked image saved to: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_counterfactual.py <path_to_image>")
        sys.exit(1)
    run_counterfactual(sys.argv[1])