import cv2
import numpy as np

def estimate_retinal_area(img_bgr: np.ndarray) -> float:
    """
    Estimate the area of the retinal fundus (non‑black region) in pixels.
    Returns area as float.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Find largest contour (fundus)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    return float(cv2.contourArea(largest))

def compute_density(count: int, area: float) -> float:
    """
    Compute lesion density = count / area (per pixel).
    Multiply by 1e6 to get lesions per million pixels (more readable).
    """
    if area == 0:
        return 0.0
    return (count / area) * 1e6