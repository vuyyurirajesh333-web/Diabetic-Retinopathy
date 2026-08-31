import cv2
import numpy as np

def compute_fov_score(gray: np.ndarray) -> float:
    """
    Detect the circular fundus mask and compute its coverage.
    Returns percentage [0,100] of image covered by the fundus.
    Calibrated: coverage >= 0.6 -> 100.
    """
    h, w = gray.shape
    # Apply Otsu threshold to separate fundus from black background
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Clean up with morphological operations
    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    # Find contours and keep the largest (assuming it's the fundus)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    coverage = area / (h * w)
    # Accept coverage >= 0.6 as full score
    score = min(100.0, coverage * 100 / 0.6)
    return score
