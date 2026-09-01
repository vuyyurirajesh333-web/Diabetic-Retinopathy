import numpy as np

def entropy(probs):
    probs = np.clip(probs, 1e-12, 1.0)
    return -np.sum(probs * np.log(probs))

def normalized_entropy(probs):
    max_entropy = np.log(len(probs))
    return entropy(probs) / max_entropy

def uncertainty_from_probabilities(probs):
    ent = entropy(probs)
    norm_ent = normalized_entropy(probs)
    confidence = np.max(probs)
    if norm_ent < 0.5:
        level = "LOW"
    elif norm_ent < 0.8:
        level = "MEDIUM"
    else:
        level = "HIGH"
    return {
        "entropy": ent,
        "normalized_entropy": norm_ent,
        "confidence": confidence,
        "uncertainty_level": level
    }

# New function for MC dropout uncertainty
def uncertainty_from_mc_dropout(probs_array):
    """
    probs_array: shape (num_samples, num_classes)
    Returns uncertainty based on mean entropy and variance.
    """
    mean_probs = np.mean(probs_array, axis=0)
    mean_entropy = entropy(mean_probs)
    # Variance of probabilities (epistemic uncertainty)
    variance = np.mean(np.var(probs_array, axis=0))
    # Combine: high entropy or high variance means high uncertainty
    return {
        "mean_entropy": mean_entropy,
        "variance": variance,
        "uncertainty_level": "HIGH" if (mean_entropy > np.log(5)*0.8 or variance > 0.05) else "MEDIUM" if (mean_entropy > np.log(5)*0.5 or variance > 0.02) else "LOW"
    }