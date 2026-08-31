import numpy as np

def compute_ood_score(clinical_features: dict) -> float:
    """
    Placeholder OOD score based on clinical feature statistics.
    Returns a score between 0 (in-distribution) and 1 (very OOD).
    We use simple thresholds on lesion counts and vessel density.
    This will be replaced with a real OOD detector later.
    """
    # Extract features
    ma_count = clinical_features.get("microaneurysms", 0)
    he_count = clinical_features.get("hemorrhages", 0)
    ex_count = clinical_features.get("exudates", 0)
    density = clinical_features.get("density_per_million", 0)
    vessel_density = clinical_features.get("vessel_density", 0)

    # Compute abnormality scores
    score = 0.0
    # Microaneurysms: normal range 0-50, >200 very abnormal
    if ma_count > 200:
        score += 0.4
    elif ma_count > 100:
        score += 0.2
    # Hemorrhages: >50 very abnormal
    if he_count > 50:
        score += 0.3
    elif he_count > 20:
        score += 0.15
    # Exudates: >30 very abnormal
    if ex_count > 30:
        score += 0.2
    elif ex_count > 15:
        score += 0.1
    # Density > 600 very abnormal
    if density > 600:
        score += 0.4
    elif density > 400:
        score += 0.2
    # Vessel density outside [0.05, 0.2]
    if vessel_density < 0.03 or vessel_density > 0.25:
        score += 0.3
    elif vessel_density < 0.05 or vessel_density > 0.2:
        score += 0.15

    # Cap at 1.0
    score = min(score, 1.0)
    return score

def ood_level(score: float) -> str:
    if score < 0.3:
        return "LOW"
    elif score < 0.7:
        return "MEDIUM"
    else:
        return "HIGH"