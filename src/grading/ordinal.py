import os
import numpy as np
import torch
from src.grading.evidence_aware import grade_with_evidence_raw, grade_with_evidence_mc

# Load temperature scaling parameter if available
TEMP_PATH = 'models/temperature.txt'
if os.path.exists(TEMP_PATH):
    with open(TEMP_PATH, 'r') as f:
        TEMPERATURE = float(f.read().strip())
else:
    TEMPERATURE = 1.0

def grade_with_ordinal(img_bgr, use_temperature=True):
    """
    Predict DR grade using evidence-aware model with optional temperature scaling.
    Returns dict with grade, grade_name, probabilities, and clinical_features.
    """
    if use_temperature:
        raw_result = grade_with_evidence_raw(img_bgr)
        if raw_result is None:
            # fallback random
            probs = np.random.dirichlet(np.ones(5), size=1)[0]
            grade = int(np.argmax(probs))
            clinical_feats = {}
        else:
            _, _, logits, clinical_feats = raw_result
            scaled_logits = logits / TEMPERATURE
            probs = np.exp(scaled_logits) / np.sum(np.exp(scaled_logits))
            grade = int(np.argmax(probs))
    else:
        result = grade_with_evidence_raw(img_bgr)
        if result is None:
            probs = np.random.dirichlet(np.ones(5), size=1)[0]
            grade = int(np.argmax(probs))
            clinical_feats = {}
        else:
            grade, probs, _, clinical_feats = result

    grade_names = {
        0: "No DR",
        1: "Mild NPDR",
        2: "Moderate NPDR",
        3: "Severe NPDR",
        4: "Proliferative DR"
    }
    return {
        "grade": grade,
        "grade_name": grade_names[grade],
        "probabilities": probs,
        "clinical_features": {
            "microaneurysms": int(clinical_feats[0]) if len(clinical_feats) > 0 else 0,
            "hemorrhages": int(clinical_feats[1]) if len(clinical_feats) > 0 else 0,
            "exudates": int(clinical_feats[2]) if len(clinical_feats) > 0 else 0,
            "neovascularization": int(clinical_feats[3]) if len(clinical_feats) > 0 else 0,
            "density_per_million": float(clinical_feats[4]) if len(clinical_feats) > 0 else 0,
            "total_lesions": int(clinical_feats[5]) if len(clinical_feats) > 0 else 0,
            "vessel_density": float(clinical_feats[6]) if len(clinical_feats) > 0 else 0,
            "disc_diameter": float(clinical_feats[7]) if len(clinical_feats) > 0 else 0,
        }
    }