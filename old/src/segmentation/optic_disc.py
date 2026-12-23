"""Optic disc localization — uses shared model registry."""
from src.core.segmentation_ops import locate_optic_disc as _locate
from src.core.model_registry import get_registry

MODEL_AVAILABLE = get_registry().available("optic_disc")
MODEL = get_registry().get("optic_disc")
if MODEL_AVAILABLE:
    print("Optic disc segmentation model loaded.")
else:
    print("Optic disc model not loaded.")


def locate_optic_disc(img_bgr):
    disc, _, _ = _locate(img_bgr)
    return disc
