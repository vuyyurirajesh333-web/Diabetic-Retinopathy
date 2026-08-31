import cv2
import numpy as np

def compute_focus_score(gray: np.ndarray) -> float:
    """
    Compute focus score based on variance of Laplacian.
    Returns a score in [0, 100].
    New mapping: var 0 -> 0, var 100 -> 100.
    This accepts slightly blurry images as acceptable.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    var = lap.var()
    # Linear mapping from 0 to 100
    score = var / 100.0 * 100
    return max(0.0, min(100.0, score))
