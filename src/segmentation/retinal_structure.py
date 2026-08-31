import cv2
import numpy as np
from .vessel_segmentation import segment_vessels
from .optic_disc import locate_optic_disc
from .fovea import locate_fovea
from .anatomical_regions import define_anatomical_regions


def analyze_retinal_structure(img_bgr: np.ndarray) -> dict:
    """
    Run full retinal structure analysis.
    Returns dict with vessel mask, disc center, fovea center, and region mapper.
    """
    # Vessel segmentation
    vessel_mask = segment_vessels(img_bgr)

    # Optic disc
    disc = locate_optic_disc(img_bgr)
    disc_center = (disc[0], disc[1]) if disc else None
    disc_radius = disc[2] if disc else 0

    # Fovea (only if disc found)
    fovea_center = locate_fovea(img_bgr, disc_center, disc_radius) if disc_center else None

    # Anatomical regions
    region_mapper = define_anatomical_regions(disc_center, fovea_center)

    return {
        "vessel_mask": vessel_mask,
        "disc_center": disc_center,
        "disc_radius": disc_radius,
        "fovea_center": fovea_center,
        "region_mapper": region_mapper
    }