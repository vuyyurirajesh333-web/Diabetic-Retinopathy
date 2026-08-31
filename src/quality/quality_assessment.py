import cv2
import numpy as np
from dataclasses import dataclass
from .utils import load_image, to_gray, resize_image
from . import focus, illumination, fov, contrast, artifact_detection

@dataclass
class QualityResult:
    focus: float
    illumination: float
    fov: float
    contrast: float
    artifact_level: float
    overall: float
    status: str

def assess_image(image_path: str) -> QualityResult:
    """
    Run full quality assessment on a single image.
    Returns QualityResult with all scores and status.
    """
    img = load_image(image_path)
    img = resize_image(img)          # optional speedup
    gray = to_gray(img)

    # Compute individual scores (0-100)
    focus_score = focus.compute_focus_score(gray)
    illumination_score = illumination.compute_illumination_score(gray)
    fov_score = fov.compute_fov_score(gray)
    contrast_score = contrast.compute_contrast_score(gray)
    artifact_level = artifact_detection.compute_artifact_level(gray)

    # Overall score = weighted average
    weights = {
        'focus': 0.25,
        'illumination': 0.20,
        'fov': 0.20,
        'contrast': 0.15,
        'artifact': 0.20,
    }
    overall = (focus_score * weights['focus'] +
               illumination_score * weights['illumination'] +
               fov_score * weights['fov'] +
               contrast_score * weights['contrast'] +
               artifact_level * weights['artifact'])

    # Decision threshold (lowered to 50)
    ACCEPT_THRESHOLD = 40.0
    status = "ACCEPT" if overall >= ACCEPT_THRESHOLD else "REJECT"

    # Round for display
    focus_score = round(focus_score, 1)
    illumination_score = round(illumination_score, 1)
    fov_score = round(fov_score, 1)
    contrast_score = round(contrast_score, 1)
    artifact_level = round(artifact_level, 1)
    overall = round(overall, 1)

    return QualityResult(
        focus=focus_score,
        illumination=illumination_score,
        fov=fov_score,
        contrast=contrast_score,
        artifact_level=artifact_level,
        overall=overall,
        status=status
    )
