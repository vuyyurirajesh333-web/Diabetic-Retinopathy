import numpy as np

def entropy(probs: np.ndarray) -> float:
    """
    Compute Shannon entropy of a probability distribution.
    Higher entropy = higher uncertainty.
    """
    # Avoid log(0)
    probs = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(probs * np.log(probs)))

def normalized_entropy(probs: np.ndarray) -> float:
    """
    Normalize entropy to [0,1] using maximum entropy for 5 classes (log(5)).
    """
    max_entropy = np.log(len(probs))
    ent = entropy(probs)
    return ent / max_entropy

def uncertainty_from_probabilities(probs: np.ndarray) -> dict:
    """
    Return uncertainty metrics based on the predicted probability distribution.
    """
    ent = entropy(probs)
    norm_ent = normalized_entropy(probs)
    confidence = float(np.max(probs))
    # Simple mapping: if entropy high or confidence low, uncertainty high
    uncertainty_level = "LOW" if norm_ent < 0.5 else "MEDIUM" if norm_ent < 0.8 else "HIGH"
    return {
        "entropy": ent,
        "normalized_entropy": norm_ent,
        "confidence": confidence,
        "uncertainty_level": uncertainty_level
    }