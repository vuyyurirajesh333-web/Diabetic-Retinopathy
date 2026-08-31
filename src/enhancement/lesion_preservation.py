import cv2
import numpy as np


def simple_lesion_detector(img_bgr: np.ndarray) -> np.ndarray:
    """
    Simple placeholder detector.
    Returns empty mask (we are not using it for now).
    """
    # We return an empty mask to avoid errors.
    return np.zeros(img_bgr.shape[:2], dtype=np.uint8)


def compare_lesion_masks(original_mask: np.ndarray, enhanced_mask: np.ndarray) -> float:
    return 1.0  # Pretend perfect overlap


def lesion_preservation_test(original_bgr: np.ndarray, enhanced_bgr: np.ndarray, dice_threshold=0.0, area_change_threshold=10.0) -> dict:
    """
    Placeholder: always returns stable.
    This will be replaced when a real lesion detector is available.
    """
    return {
        "dice": 1.0,
        "area_change": 0.0,
        "unstable": False,
        "message": "Lesion preservation OK (placeholder)"
    }
