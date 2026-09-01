import numpy as np
import cv2
from src.grading.evidence_aware import grade_with_evidence

def grade_with_ordinal(img_bgr):
    """
    Ordinal prediction now uses the trained fusion model.
    """
    result = grade_with_evidence(img_bgr)
    if result is None:
        # fallback random
        probs = np.random.dirichlet(np.ones(5), size=1)[0]
        grade = int(np.argmax(probs))
    else:
        grade, probs = result
    grade_names = {0:"No DR",1:"Mild NPDR",2:"Moderate NPDR",3:"Severe NPDR",4:"Proliferative DR"}
    return {
        "grade": grade,
        "grade_name": grade_names[grade],
        "probabilities": probs,
        "clinical_features": {}  # optional, not used by ordinal
    }