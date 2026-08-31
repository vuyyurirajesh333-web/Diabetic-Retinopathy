import numpy as np

# Placeholder subgroup metrics
SUBGROUP_METRICS = {
    "Group A (e.g., camera type X)": {"sensitivity": 0.93, "specificity": 0.91, "sample_size": 200},
    "Group B (e.g., camera type Y)": {"sensitivity": 0.88, "specificity": 0.90, "sample_size": 180},
    "Group C (e.g., rural site)":    {"sensitivity": 0.85, "specificity": 0.87, "sample_size": 150},
    "Group D (e.g., urban site)":    {"sensitivity": 0.92, "specificity": 0.93, "sample_size": 250}
}

DISPARITY_THRESHOLD = 0.05

def compute_disparity():
    sensitivities = {g: m["sensitivity"] for g, m in SUBGROUP_METRICS.items()}
    max_sens = max(sensitivities.values())
    min_sens = min(sensitivities.values())
    diff = max_sens - min_sens

    warnings = []
    if diff >= DISPARITY_THRESHOLD:
        warnings.append(f"Performance disparity detected: sensitivity difference of {diff*100:.1f}% between subgroups.")
        # Identify pair with largest gap
        pairs = [(g1, g2) for g1 in sensitivities for g2 in sensitivities if g1 < g2]
        largest_pair = None
        largest_diff = 0
        for g1, g2 in pairs:
            d = abs(sensitivities[g1] - sensitivities[g2])
            if d > largest_diff:
                largest_diff = d
                largest_pair = (g1, g2)
        if largest_pair:
            warnings.append(f"Largest gap between '{largest_pair[0]}' ({sensitivities[largest_pair[0]]*100:.0f}%) and '{largest_pair[1]}' ({sensitivities[largest_pair[1]]*100:.0f}%).")
    else:
        warnings.append("No significant performance disparity across subgroups.")

    return {
        "sensitivities": sensitivities,
        "max_sensitivity": max_sens,
        "min_sensitivity": min_sens,
        "difference": diff,
        "warnings": warnings
    }

def print_fairness_report():
    result = compute_disparity()
    print("\n" + "="*60)
    print("FAIRNESS / SUBGROUP EVALUATION")
    print("="*60)
    print("Subgroup Performance (Sensitivity):")
    for group, sens in result["sensitivities"].items():
        print(f"  {group:<30} {sens*100:.0f}%")
    print("-"*60)
    print(f"Highest sensitivity: {result['max_sensitivity']*100:.0f}%")
    print(f"Lowest sensitivity:  {result['min_sensitivity']*100:.0f}%")
    print(f"Difference:          {result['difference']*100:.1f}%")
    print("-"*60)
    print("Disparity Check:")
    for warning in result["warnings"]:
        print(f"  ⚠️  {warning}")
    print("="*60)