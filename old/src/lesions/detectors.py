"""Lesion detectors — shared registry + NV heuristic / optional U-Net."""
from src.core.model_registry import get_registry
from src.core.nv_estimation import estimate_neovascularization
from src.core.segmentation_ops import _unet_predict, detect_lesion_masks, segment_vessels, locate_optic_disc

_reg = get_registry()
MODELS = {
    "ma": _reg.get("ma"),
    "he": _reg.get("he"),
    "ex": _reg.get("ex"),
}
for name, model in MODELS.items():
    print(f"{name} model loaded." if model is not None else f"{name} model not loaded.")

_reg_nv = _reg.get("nv")
NV_DETECTION_AVAILABLE = _reg_nv is not None
NV_DETECTION_NOTE = (
    "Neovascularization via nv_unet.pth when loaded; otherwise heuristic_v1."
)


def detect_microaneurysms(img_bgr, vessel_mask=None, disc_mask=None):
    res = detect_lesion_masks(img_bgr, vessel_mask, disc_mask)["microaneurysms"]
    return res["total"], res["high"], res["medium"], res["low"]


def detect_exudates(img_bgr, vessel_mask=None, disc_mask=None):
    res = detect_lesion_masks(img_bgr, vessel_mask, disc_mask)["exudates"]
    return res["total"], res["high"], res["medium"], res["low"]


def detect_hemorrhages(img_bgr, vessel_mask=None, disc_mask=None):
    res = detect_lesion_masks(img_bgr, vessel_mask, disc_mask)["hemorrhages"]
    return res["total"], res["high"], res["medium"], res["low"]


def detect_neovascularization(img_bgr, vessel_mask=None, disc_mask=None):
    reg = get_registry()
    if vessel_mask is None:
        vessel_mask, _ = segment_vessels(img_bgr)
    disc = None
    if disc_mask is None:
        disc, disc_mask, _ = locate_optic_disc(img_bgr)
    lesions = detect_lesion_masks(img_bgr, vessel_mask, disc_mask)
    est = estimate_neovascularization(
        img_bgr,
        vessel_mask,
        disc_mask=disc_mask,
        disc=disc,
        hemorrhage_mask=lesions["hemorrhages"]["mask"],
        nv_model=reg.get("nv"),
        unet_predict_fn=_unet_predict,
    )
    return est.count, est.high, est.medium, est.low
