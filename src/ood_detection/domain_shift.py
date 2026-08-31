import cv2
import numpy as np

# Reference statistics for the training distribution (APTOS-like).
# These are dummy values; in practice, compute from your training set.
REFERENCE_STATS = {
    "mean_brightness": 120.0,
    "std_brightness": 50.0,
    "mean_saturation": 80.0,
    "std_saturation": 30.0,
    "mean_hue": 10.0,   # hue in degrees, but we'll use circular mean later
    "std_hue": 20.0
}

def compute_image_statistics(img_bgr: np.ndarray) -> dict:
    """
    Compute simple global statistics from an image.
    Returns dict with mean brightness, std brightness, mean saturation, std saturation.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    brightness = gray / 255.0 * 100  # scale to 0-100
    saturation = hsv[:, :, 1] / 255.0 * 100

    stats = {
        "mean_brightness": float(np.mean(brightness)),
        "std_brightness": float(np.std(brightness)),
        "mean_saturation": float(np.mean(saturation)),
        "std_saturation": float(np.std(saturation)),
    }
    return stats

def compute_domain_shift_score(img_bgr: np.ndarray) -> float:
    """
    Compute a domain shift score between the image and the reference distribution.
    Returns a score in [0,1], where 0 = no shift, 1 = extreme shift.
    Uses a simple distance measure (normalized absolute differences).
    """
    stats = compute_image_statistics(img_bgr)

    # Compute normalized differences for each feature
    diff_mean_bright = abs(stats["mean_brightness"] - REFERENCE_STATS["mean_brightness"]) / 100.0
    diff_std_bright = abs(stats["std_brightness"] - REFERENCE_STATS["std_brightness"]) / 100.0
    diff_mean_sat = abs(stats["mean_saturation"] - REFERENCE_STATS["mean_saturation"]) / 100.0
    diff_std_sat = abs(stats["std_saturation"] - REFERENCE_STATS["std_saturation"]) / 100.0

    # Weighted average (weights can be adjusted)
    score = (0.3 * diff_mean_bright + 0.2 * diff_std_bright +
             0.3 * diff_mean_sat + 0.2 * diff_std_sat)
    # Cap at 1.0
    score = min(score, 1.0)
    return score

def domain_shift_level(score: float) -> str:
    """Map score to LOW/MEDIUM/HIGH."""
    if score < 0.3:
        return "LOW"
    elif score < 0.6:
        return "MEDIUM"
    else:
        return "HIGH"