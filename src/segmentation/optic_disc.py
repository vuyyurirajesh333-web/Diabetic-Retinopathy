import cv2
import numpy as np


def locate_optic_disc(img_bgr: np.ndarray) -> tuple:
    """
    Locate the optic disc as the brightest large region.
    Returns (center_x, center_y, radius).
    """
    # Convert to grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Bright regions correspond to optic disc
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Usually disc is the brightest, so invert if necessary? Actually Otsu may include other bright areas.
    # Use high threshold to isolate very bright areas
    _, bright_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    # Find contours of bright regions
    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Select largest contour (assumed to be optic disc)
    largest = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(largest)
    return (int(x), int(y), int(radius))