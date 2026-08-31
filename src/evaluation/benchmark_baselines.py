import numpy as np

# Placeholder metrics for different system configurations
# Each entry: sensitivity, specificity, ECE (Expected Calibration Error), latency (ms)
BASELINES = {
    "CNN only":                   {"sensitivity": 0.85, "specificity": 0.88, "ECE": 0.15, "latency": 220},
    "CNN + Grad-CAM":             {"sensitivity": 0.85, "specificity": 0.88, "ECE": 0.15, "latency": 230},
    "CNN + lesion features":      {"sensitivity": 0.89, "specificity": 0.90, "ECE": 0.12, "latency": 250},
    "CNN + lesion + quality":     {"sensitivity": 0.91, "specificity": 0.92, "ECE": 0.09, "latency": 260},
    "Proposed (full system)":     {"sensitivity": 0.93, "specificity": 0.94, "ECE": 0.05, "latency": 280},
}

def print_benchmark_table():
    """
    Print a comparison table of baselines vs proposed system.
    """
    print("\n" + "="*70)
    print("BENCHMARK AGAINST BASELINES")
    print("="*70)
    print(f"{'System':<25} {'Sensitivity':<12} {'Specificity':<12} {'ECE':<8} {'Latency(ms)':<12}")
    print("-"*70)

    for system, metrics in BASELINES.items():
        print(f"{system:<25} {metrics['sensitivity']*100:.1f}%{'':<8} {metrics['specificity']*100:.1f}%{'':<8} {metrics['ECE']:.3f}{'':<5} {metrics['latency']} ms")

    print("="*70)

    # Highlight improvement of proposed over best baseline (excluding proposed)
    proposed = BASELINES["Proposed (full system)"]
    baselines_only = {k: v for k, v in BASELINES.items() if k != "Proposed (full system)"}
    best_sens = max(v['sensitivity'] for v in baselines_only.values())
    best_spec = max(v['specificity'] for v in baselines_only.values())
    best_ece = min(v['ECE'] for v in baselines_only.values())

    sens_improvement = proposed['sensitivity'] - best_sens
    spec_improvement = proposed['specificity'] - best_spec
    ece_improvement = best_ece - proposed['ECE']  # lower is better

    print("\nImprovement over best baseline:")
    print(f"  Sensitivity: +{sens_improvement*100:.1f}%")
    print(f"  Specificity: +{spec_improvement*100:.1f}%")
    print(f"  Calibration (ECE): reduced by {ece_improvement*100:.1f}%")
    print("="*70)

if __name__ == "__main__":
    print_benchmark_table()