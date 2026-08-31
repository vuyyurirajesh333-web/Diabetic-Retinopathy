import numpy as np
import cv2

def compute_contrast_score(gray: np.ndarray) -> float:
    """
    Compute contrast score using root mean square (RMS) contrast.
    Calibrated: RMS 0.05 -> 0, RMS 0.35 -> 100.
    Returns score in [0,100].
    """
    img_norm = gray / 255.0
    rms = np.sqrt(np.mean((img_norm - np.mean(img_norm)) ** 2))
    score = (rms - 0.05) / (0.35 - 0.05) * 100
    return max(0.0, min(100.0, score))
