"""Image quality assessment — CNN score + heuristic fundus plausibility veto."""
from dataclasses import dataclass

from src.core.grading_ops import compute_quality
from src.core.image_utils import load_image, resize_image
from src.core.model_registry import get_registry


@dataclass
class QualityResult:
    focus: float
    illumination: float
    fov: float
    contrast: float
    artifact_level: float
    overall: float
    status: str


MODEL_AVAILABLE = get_registry().available("quality")
if MODEL_AVAILABLE:
    print("Quality model loaded successfully.")
else:
    print("Quality model not loaded.")


def compute_quality_score_from_model(img_bgr):
    result = compute_quality(img_bgr)
    if result["model_score"] is None:
        return 50.0
    return float(result["model_score"])


def assess_image(image_path: str) -> QualityResult:
    img = resize_image(load_image(image_path))
    result = compute_quality(img, image_path=image_path)
    return QualityResult(
        focus=result["focus"],
        illumination=result["illumination"],
        fov=result["fov"],
        contrast=result["contrast"],
        artifact_level=result["artifact_level"],
        overall=result["overall"],
        status=result["status"],
    )
