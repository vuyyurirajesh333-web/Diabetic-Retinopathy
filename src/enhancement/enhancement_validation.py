import cv2
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.quality.quality_assessment import assess_image
from src.quality.utils import load_image, resize_image
from src.enhancement.enhance import enhance_image
from src.enhancement.lesion_preservation import lesion_preservation_test


def run_enhancement_validation(image_path: str):
    print(f"Processing: {image_path}\n")

    # Load and resize image (consistent with quality module)
    img_original = resize_image(load_image(image_path))

    # 1. Quality BEFORE enhancement
    print("--- Quality BEFORE enhancement ---")
    result_before = assess_image_from_array(img_original)  # we'll need a helper to accept image array
    print(f"Overall: {result_before.overall}%\n")

    # 2. Enhance image
    img_enhanced = enhance_image(img_original)

    # 3. Quality AFTER enhancement
    print("--- Quality AFTER enhancement ---")
    result_after = assess_image_from_array(img_enhanced)
    print(f"Overall: {result_after.overall}%\n")

    # 4. Improvement
    improvement = result_after.overall - result_before.overall
    print(f"Improvement: {improvement:+.1f}%\n")

    # 5. Lesion preservation test
    print("--- Lesion Preservation Test ---")
    lesion_result = lesion_preservation_test(img_original, img_enhanced)
    print(f"Dice similarity: {lesion_result['dice']:.3f}")
    print(f"Area change: {lesion_result['area_change']*100:.1f}%")
    print(f"Status: {lesion_result['message']}\n")

    # Save enhanced image for visual inspection (optional)
    output_dir = Path("outputs/enhanced")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / Path(image_path).name
    cv2.imwrite(str(output_path), img_enhanced)
    print(f"Enhanced image saved to: {output_path}")

    return {
        "before": result_before.overall,
        "after": result_after.overall,
        "improvement": improvement,
        "lesion_dice": lesion_result['dice'],
        "lesion_unstable": lesion_result['unstable']
    }


def assess_image_from_array(img_bgr):
    """
    Helper to compute quality from an in-memory image (without saving to disk).
    We temporarily save to a temp file, or adapt quality module to accept array.
    For simplicity, we'll use a temporary file.
    """
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        cv2.imwrite(tmp.name, img_bgr)
        tmp_path = tmp.name
    result = assess_image(tmp_path)
    os.unlink(tmp_path)
    return result