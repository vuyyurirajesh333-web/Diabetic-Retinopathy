"""
Evidence-aware grading — thin compatibility layer over src.core.
Preserves previous import paths used by training/eval scripts.
"""
import numpy as np

from src.core.constants import CLINICAL_COLS
from src.core.grading_ops import extract_clinical_features as _extract
from src.core.grading_ops import grade_image
from src.core.model_registry import EvidenceAwareFusion, get_registry

DEVICE = get_registry().device
MODEL = get_registry().get("grading")
MODEL_AVAILABLE = MODEL is not None
if MODEL_AVAILABLE:
    print("Evidence-aware grading model loaded.")
else:
    print("Grading model not loaded.")


def extract_clinical_features(img_bgr):
    feats, _ = _extract(img_bgr)
    return feats


def grade_with_evidence_raw(img_bgr):
    result = grade_image(img_bgr)
    if not result["available"]:
        return None
    return (
        result["grade"],
        result["probabilities"],
        result["logits"],
        result["clinical_vector"],
    )


def grade_with_evidence(img_bgr):
    raw = grade_with_evidence_raw(img_bgr)
    if raw is None:
        return None
    grade, probs, _, _ = raw
    return grade, probs


def enable_dropout(model):
    import torch.nn as nn

    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def grade_with_evidence_mc(img_bgr, num_samples=10):
    from src.core.grading_ops import uncertainty_mc_dropout

    feats = extract_clinical_features(img_bgr)
    mc = uncertainty_mc_dropout(img_bgr, feats, num_samples=num_samples)
    if not mc.get("available"):
        return None
    # Reconstruct sample array approximately via mean only is insufficient;
    # run dedicated sampling path
    from src.core.grading_ops import preprocess_fundus_tensor
    import torch

    reg = get_registry()
    model = reg.get("grading")
    if model is None:
        return None

    def _enable(m):
        if isinstance(m, torch.nn.Dropout):
            m.train()

    model.apply(_enable)
    img_tensor = preprocess_fundus_tensor(img_bgr)
    clinical_tensor = torch.from_numpy(feats).float().unsqueeze(0).to(reg.device)
    probs_list = []
    with torch.no_grad():
        for _ in range(num_samples):
            logits = model(img_tensor, clinical_tensor)
            probs_list.append(torch.softmax(logits, dim=1).cpu().numpy()[0])
    model.eval()
    return np.array(probs_list)
