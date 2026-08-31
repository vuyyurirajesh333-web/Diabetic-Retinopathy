import cv2
import numpy as np


def segment_vessels(img_bgr: np.ndarray) -> np.ndarray:
    """
    Segment blood vessels using green channel thresholding and morphology.
    Returns binary mask (255 for vessels, 0 otherwise).
    """
    # Use green channel (best contrast for vessels)
    green = img_bgr[:, :, 1]

    # Enhance contrast with CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(green)

    # Adaptive thresholding to highlight vessels
    thresh = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 2
    )

    # Remove small noise
    kernel = np.ones((3,3), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    # Optional: remove large connected components that are not vessels (e.g., optic disc)
    # We'll keep it simple.

    return cleaned