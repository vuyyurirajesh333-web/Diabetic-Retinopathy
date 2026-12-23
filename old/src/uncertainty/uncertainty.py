"""Uncertainty helpers — predictive entropy + optional MC dropout."""
from src.core.grading_ops import uncertainty_from_probabilities, uncertainty_mc_dropout


def entropy(probs):
    import numpy as np

    probs = np.clip(probs, 1e-12, 1.0)
    return -np.sum(probs * np.log(probs))


def normalized_entropy(probs):
    import numpy as np

    return entropy(probs) / np.log(len(probs))


def uncertainty_from_mc_dropout(probs_array):
    import numpy as np

    mean_probs = np.mean(probs_array, axis=0)
    mean_entropy = entropy(mean_probs)
    variance = np.mean(np.var(probs_array, axis=0))
    if mean_entropy > np.log(5) * 0.8 or variance > 0.05:
        level = "HIGH"
    elif mean_entropy > np.log(5) * 0.5 or variance > 0.02:
        level = "MEDIUM"
    else:
        level = "LOW"
    return {
        "mean_entropy": mean_entropy,
        "variance": variance,
        "uncertainty_level": level,
    }
