"""Vessel segmentation — uses shared model registry."""
import cv2
import numpy as np

from src.core.segmentation_ops import segment_vessels as _segment
from src.core.model_registry import get_registry

MODEL_AVAILABLE = get_registry().available("vessel")
MODEL = get_registry().get("vessel")
if MODEL_AVAILABLE:
    print("Vessel segmentation model loaded.")
else:
    print("Vessel model not loaded.")


def segment_vessels(img_bgr: np.ndarray) -> np.ndarray:
    mask, _ = _segment(img_bgr)
    return mask
