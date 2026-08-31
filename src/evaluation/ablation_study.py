import numpy as np

# Placeholder metrics for full system and ablations.
# Each entry: sensitivity, specificity, ECE (calibration), OOD false accept rate
SYSTEMS = {
    "Full system":                 {"sensitivity": 0.93, "specificity": 0.94, "ECE": 0.05, "ood_false_accept": 0.02},
    "Without quality module":      {"sensitivity": 0.88, "specificity": 0.89, "ECE": 0.08, "ood_false_accept": 0.05},
    "Without lesion features":     {"sensitivity": 0.86, "specificity": 0.87, "ECE": 0.09, "ood_false_accept": 0.04},
    "Without calibration":         {"sensitivity": 0.93, "specificity": 0.94, "ECE": 0.15, "ood_false_accept": 0.02},
    "Without OOD detection":       {"sensitivity": 0.93, "specificity": 0.94, "ECE": 0.05, "ood_false_accept": 0.12},
}

def print_ablation_study():
    """
    Print a comparison table of full system vs ablations.
    """
    print("\n" + "="*70)
    print("ABLATION STUDY")
    print("="*70)
    print(f"{'Configuration':<25} {'Sensitivity':<12} {'Specificity':<12} {'ECE':<8} {'OOD False Accept':<15}")
    print("-"*70)

    for system, metrics in SYSTEMS.items():
        print(f"{system:<25} {metrics['sensitivity']*100:.1f}%{'':<8} {metrics['specificity']*100:.1f}%{'':<8} {metrics['ECE']:.3f}{'':<5} {metrics['ood_false_accept']*100:.1f}%")

    print("="*70)

    # Highlight the impact of each removal
    full = SYSTEMS["Full system"]
    print("\nImpact of removing each component:")
    print(f"  Quality module: sensitivity -{(full['sensitivity'] - SYSTEMS['Without quality module']['sensitivity'])*100:.1f}%")
    print(f"  Lesion features: sensitivity -{(full['sensitivity'] - SYSTEMS['Without lesion features']['sensitivity'])*100:.1f}%")
    print(f"  Calibration: ECE increased by {(SYSTEMS['Without calibration']['ECE'] - full['ECE'])*100:.1f}%")
    print(f"  OOD detection: false accept rate increased by {(SYSTEMS['Without OOD detection']['ood_false_accept'] - full['ood_false_accept'])*100:.1f}%")
    print("="*70)

if __name__ == "__main__":
    print_ablation_study()