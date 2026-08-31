import cv2
import numpy as np

def compute_illumination_score(gray: np.ndarray) -> float:
    """
    Evaluate illumination quality using pixel intensity percentiles.
    Avoids harsh penalties for slightly dark/bright but acceptable images.
    Returns score in [0, 100].
    """
    # 5th and 95th percentiles
    p5, p95 = np.percentile(gray, [5, 95])

    score = 100.0

    # Too many very dark pixels
    if p5 < 5:
        score -= (5 - p5) * 2
    # Image is overall too bright (hazy)
    if p5 > 30:
        score -= (p5 - 30) * 1

    # Too few bright pixels (low dynamic range)
    if p95 < 200:
        score -= (200 - p95) * 0.5
    # Overexposed highlights
    if p95 > 250:
        score -= (p95 - 250) * 1

    return max(0.0, min(100.0, score))
