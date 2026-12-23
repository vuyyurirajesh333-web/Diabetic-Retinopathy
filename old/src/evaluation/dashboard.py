"""
Clinical validation dashboard printer.

Only prints metrics when outputs/external_metrics.json exists from a real
evaluation run. Never fabricates accuracy or clinical performance numbers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def load_real_metrics(metrics_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = metrics_path or Path("outputs/external_metrics.json")
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def print_missing_metrics_notice() -> None:
    print("\n" + "=" * 70)
    print("CLINICAL VALIDATION DASHBOARD")
    print("=" * 70)
    print(
        "\nNo validated metrics file found at outputs/external_metrics.json.\n"
        "Placeholder performance numbers are intentionally NOT shown.\n\n"
        "To populate real metrics, run an external evaluation script against\n"
        "a labeled hold-out or external dataset, then write the results JSON.\n"
        "Example entry point: src/evaluation/evaluate_external.py\n\n"
        "Until then, this project must not claim accuracy, kappa, AUROC,\n"
        "or clinical sensitivity/specificity figures."
    )
    print("=" * 70)


def print_clinical_dashboard(metrics_path: Optional[Path] = None) -> None:
    metrics = load_real_metrics(metrics_path)
    if not metrics:
        print_missing_metrics_notice()
        return

    print("\n" + "=" * 70)
    print("CLINICAL VALIDATION DASHBOARD")
    print("=" * 70)
    print("\n--- Metrics from outputs/external_metrics.json ---")
    if "accuracy" in metrics:
        print(f"Accuracy: {float(metrics['accuracy']) * 100:.1f}%")
    if "cohen_kappa" in metrics:
        print(f"Cohen's Kappa: {float(metrics['cohen_kappa']):.3f}")
    if "confusion_matrix" in metrics:
        print("Confusion Matrix:")
        for row in metrics["confusion_matrix"]:
            print("  ", row)
    report = metrics.get("classification_report")
    if isinstance(report, dict):
        print("\nClassification Report (per class):")
        for cls, vals in report.items():
            if isinstance(vals, dict):
                print(
                    f"  Class {cls}: Precision {vals.get('precision', float('nan')):.2f}, "
                    f"Recall {vals.get('recall', float('nan')):.2f}, "
                    f"F1 {vals.get('f1-score', float('nan')):.2f}"
                )
    print("=" * 70)


if __name__ == "__main__":
    print_clinical_dashboard()
