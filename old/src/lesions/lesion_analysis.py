import cv2
import numpy as np
from dataclasses import dataclass
from .detectors import detect_microaneurysms, detect_exudates, detect_hemorrhages, detect_neovascularization
from .utils import estimate_retinal_area, compute_density
from src.segmentation.vessel_segmentation import segment_vessels
from src.segmentation.optic_disc import locate_optic_disc

@dataclass
class LesionTypeResult:
    total: int
    high: int
    medium: int
    low: int

@dataclass
class LesionAnalysisResult:
    microaneurysms: LesionTypeResult
    exudates: LesionTypeResult
    hemorrhages: LesionTypeResult
    neovascularization: LesionTypeResult
    retinal_area: float
    total_lesions: int
    density_per_million: float

def _create_disc_mask(img_shape, disc_center, disc_radius):
    """Create a binary mask with the optic disc area as white."""
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    if disc_center is not None and disc_radius > 0:
        cv2.circle(mask, disc_center, disc_radius, 255, -1)
    return mask

def analyze_lesions(img_bgr: np.ndarray) -> LesionAnalysisResult:
    # Get anatomical context
    vessel_mask = segment_vessels(img_bgr)
    disc = locate_optic_disc(img_bgr)
    if disc:
        disc_center = (disc[0], disc[1])
        disc_radius = disc[2]
    else:
        disc_center = None
        disc_radius = 0
    disc_mask = _create_disc_mask(img_bgr.shape, disc_center, disc_radius)

    # Retinal area
    area = estimate_retinal_area(img_bgr)

    # Detect lesions with context
    ma_total, ma_high, ma_med, ma_low = detect_microaneurysms(img_bgr, vessel_mask, disc_mask)
    ex_total, ex_high, ex_med, ex_low = detect_exudates(img_bgr, vessel_mask, disc_mask)
    he_total, he_high, he_med, he_low = detect_hemorrhages(img_bgr, vessel_mask, disc_mask)
    nv_total, nv_high, nv_med, nv_low = detect_neovascularization(img_bgr, vessel_mask, disc_mask)

    ma_result = LesionTypeResult(ma_total, ma_high, ma_med, ma_low)
    ex_result = LesionTypeResult(ex_total, ex_high, ex_med, ex_low)
    he_result = LesionTypeResult(he_total, he_high, he_med, he_low)
    nv_result = LesionTypeResult(nv_total, nv_high, nv_med, nv_low)

    total_lesions = ma_total + ex_total + he_total + nv_total
    density = compute_density(total_lesions, area)

    return LesionAnalysisResult(
        microaneurysms=ma_result,
        exudates=ex_result,
        hemorrhages=he_result,
        neovascularization=nv_result,
        retinal_area=area,
        total_lesions=total_lesions,
        density_per_million=density
    )
