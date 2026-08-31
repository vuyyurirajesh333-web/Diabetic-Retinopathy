import cv2
import numpy as np

def _apply_exclusions(mask, vessel_mask=None, disc_mask=None):
    """Remove vessel and optic disc regions from a lesion mask."""
    if vessel_mask is not None:
        # Dilate vessel mask slightly to remove nearby false positives
        kernel = np.ones((3,3), np.uint8)
        vessel_dilated = cv2.dilate(vessel_mask, kernel, iterations=1)
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(vessel_dilated))
    if disc_mask is not None:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(disc_mask))
    return mask

def detect_microaneurysms(img_bgr: np.ndarray, vessel_mask=None, disc_mask=None) -> tuple:
    """
    Detect microaneurysms (small, dark red dots) after excluding vessels and optic disc.
    Returns (count, high_conf, medium_conf, low_conf)
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Dark red: low value, moderate saturation
    mask = cv2.inRange(hsv, (0, 50, 20), (10, 255, 100))
    # Apply exclusions
    mask = _apply_exclusions(mask, vessel_mask, disc_mask)
    # Clean up
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = 0
    high = medium = low = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 5 < area < 100:  # size range for MA
            total += 1
            perimeter = cv2.arcLength(cnt, True)
            circularity = 4 * np.pi * area / (perimeter**2 + 1e-6)
            x, y, w, h = cv2.boundingRect(cnt)
            roi = img_bgr[y:y+h, x:x+w]
            mean_intensity = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
            # Confidence: high if very round and dark
            if circularity > 0.8 and mean_intensity < 50:
                high += 1
            elif circularity > 0.6 or mean_intensity < 70:
                medium += 1
            else:
                low += 1
    return total, high, medium, low

def detect_exudates(img_bgr: np.ndarray, vessel_mask=None, disc_mask=None) -> tuple:
    """
    Detect exudates (bright yellow/white patches) after excluding optic disc.
    Returns (count, high_conf, medium_conf, low_conf)
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Bright yellow/white: high value, low to moderate saturation
    mask = cv2.inRange(hsv, (10, 30, 150), (40, 200, 255))
    # Remove optic disc (most common false positive)
    if disc_mask is not None:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(disc_mask))
    # Also remove vessels? Exudates near vessels may be real, so we keep vessels for now.
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = 0
    high = medium = low = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 200:
            total += 1
            x, y, w, h = cv2.boundingRect(cnt)
            roi = img_bgr[y:y+h, x:x+w]
            mean_brightness = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
            # High confidence if large and very bright
            if area > 500 and mean_brightness > 180:
                high += 1
            elif area > 300 and mean_brightness > 150:
                medium += 1
            else:
                low += 1
    return total, high, medium, low

def detect_hemorrhages(img_bgr: np.ndarray, vessel_mask=None, disc_mask=None) -> tuple:
    """
    Detect hemorrhages (dark red, larger than microaneurysms) after excluding vessels and disc.
    Returns (count, high_conf, medium_conf, low_conf)
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 50, 10), (10, 255, 80))
    mask = _apply_exclusions(mask, vessel_mask, disc_mask)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = 0
    high = medium = low = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 100 < area < 1000:
            total += 1
            x, y, w, h = cv2.boundingRect(cnt)
            roi = img_bgr[y:y+h, x:x+w]
            mean_intensity = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
            # Confidence based on area and darkness
            if area > 300 and mean_intensity < 40:
                high += 1
            elif area > 150 and mean_intensity < 60:
                medium += 1
            else:
                low += 1
    return total, high, medium, low

def detect_neovascularization(img_bgr: np.ndarray, vessel_mask=None, disc_mask=None) -> tuple:
    """
    Placeholder for neovascularization detection.
    Returns zeros.
    """
    return 0, 0, 0, 0
