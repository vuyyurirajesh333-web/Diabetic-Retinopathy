import cv2
import numpy as np

def detect_eyelids_eyelashes(gray: np.ndarray) -> float:
    """
    Detect dark regions near image borders.
    Returns score 0 (none) to 1 (severe).
    Relaxed: dark < 15, multiplier 1.5.
    """
    h, w = gray.shape
    border_size = int(h * 0.2)
    top = gray[:border_size, :]
    bottom = gray[-border_size:, :]
    border = np.vstack((top, bottom))
    dark_mask = border < 15
    ratio = np.sum(dark_mask) / border.size
    return min(1.0, ratio * 1.5)

def detect_reflections(gray: np.ndarray) -> float:
    """
    Detect very bright saturated regions (reflections).
    Threshold 252, min area 2000.
    """
    _, thresh = cv2.threshold(gray, 252, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    large_reflections = 0
    total_area = gray.shape[0] * gray.shape[1]
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 2000:
            large_reflections += area
    return min(1.0, large_reflections / total_area * 5)

def compute_artifact_level(gray: np.ndarray) -> float:
    """
    Combine the two artifact detectors.
    Weight: eyelids 0.6, reflections 0.4.
    Higher output = fewer artifacts.
    """
    eyelid_score = detect_eyelids_eyelashes(gray)
    reflection_score = detect_reflections(gray)
    artifact_score = eyelid_score * 0.6 + reflection_score * 0.4
    artifact_level = (1.0 - artifact_score) * 100
    return max(0.0, min(100.0, artifact_level))
