import numpy as np
import cv2

# Reuse feature extraction functions from evidence_aware module
from src.grading.evidence_aware import extract_cnn_features, extract_clinical_features

# Ordinal thresholds (initial guess, will be learned during training)
THRESHOLDS = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def ordinal_predict(cnn_features, clinical_features):
    """
    Predict DR grade using ordinal regression.

    Args:
        cnn_features: numpy array from CNN (512,)
        clinical_features: numpy array of clinical features (7,)

    Returns:
        grade: int (0-4)
        probabilities: numpy array of shape (5,) summing to 1
    """
    # Concatenate features
    combined = np.concatenate([cnn_features, clinical_features])

    # Random linear layer to produce a single latent score
    # In training, these weights would be learned.
    input_dim = combined.shape[0]
    # For reproducibility, seed random
    np.random.seed(42)
    weights = np.random.randn(input_dim, 1).astype(np.float32) * 0.01
    bias = np.zeros(1, dtype=np.float32)

    score = np.dot(combined, weights)[0] + bias[0]

    # Compute cumulative probabilities: P(Y <= k) = sigmoid(threshold_k - score)
    # Actually we use P(Y > k) = sigmoid(score - threshold_k)
    # Then P(Y = 0) = 1 - P(Y > 0) = 1 - sigmoid(score - t0)
    # P(Y = 1) = sigmoid(score - t0) - sigmoid(score - t1)
    # ...
    # P(Y = 4) = sigmoid(score - t3)
    cum_probs = sigmoid(score - THRESHOLDS)  # shape (4,)

    probs = np.zeros(5, dtype=np.float32)
    probs[0] = 1.0 - cum_probs[0]
    for i in range(1, 4):
        probs[i] = cum_probs[i-1] - cum_probs[i]
    probs[4] = cum_probs[3]

    # Ensure non-negative and sum to 1
    probs = np.clip(probs, 0, None)
    probs = probs / probs.sum()

    grade = int(np.argmax(probs))
    return grade, probs


def grade_with_ordinal(img_bgr):
    """
    Full ordinal prediction pipeline:
    1. Extract CNN and clinical features
    2. Use ordinal regression to get grade and probabilities
    """
    cnn_feat = extract_cnn_features(img_bgr)
    clinical_feat = extract_clinical_features(img_bgr)

    grade, probs = ordinal_predict(cnn_feat, clinical_feat)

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
            "microaneurysms": int(clinical_feat[0]),
            "hemorrhages": int(clinical_feat[1]),
            "exudates": int(clinical_feat[2]),
            "neovascularization": int(clinical_feat[3]),
            "density_per_million": float(clinical_feat[4]),
            "total_lesions": int(clinical_feat[5]),
            "vessel_density": float(clinical_feat[6])
        }
    }