#!/usr/bin/env python3
"""Add Wilson score intervals to the locked hold-out metrics artifact.

Reads ``outputs/external_metrics.json`` and adds interval fields computed from
the confusion counts already stored there. Accuracy, quadratic kappa, and the
confusion matrix are left unchanged. This is not a new experiment.

Wilson score interval (95%)
---------------------------
For k successes in n trials, p = k/n, and z equal to the standard normal
quantile at 0.975 (about 1.959963984540054):

    center = (p + z^2 / (2n)) / (1 + z^2 / n)
    half   = z * sqrt(p*(1-p)/n + z^2/(4n^2)) / (1 + z^2 / n)
    interval = [center - half, center + half], clipped to [0, 1]

Referable sensitivity uses TP / (TP + FN). Referable specificity uses
TN / (TN + FP). Counts come from ``referable_dr_metrics.confusion_matrix_binary``
([[TN, FP], [FN, TP]]). If that matrix is absent, the same counts are derived
from ``confusion_matrix`` with referable defined as grade >= 2.

Per-class recall uses the confusion-matrix diagonal divided by that row's
support (true-class count) for grades 0-4.

Expected calibration error (ECE) is computed only when a sibling artifact
contains per-image class probabilities aligned with labels. The locked metrics
file stores aggregate counts only, so ECE is left null in that case.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS = PROJECT_ROOT / "outputs" / "external_metrics.json"
DEFAULT_ENRICHED = PROJECT_ROOT / "outputs" / "external_metrics_enriched.json"

Z_95 = float(NormalDist().inv_cdf(0.975))
WILSON_FORMULA = (
    "Wilson score interval at 95% confidence. "
    "z is the standard-normal quantile at 0.975. "
    "For k successes in n trials and p = k/n: "
    "center = (p + z^2/(2n)) / (1 + z^2/n); "
    "half = z * sqrt(p*(1-p)/n + z^2/(4n^2)) / (1 + z^2/n); "
    "bounds = clip(center ± half, 0, 1). "
    "Referable sensitivity uses k=TP, n=TP+FN. "
    "Referable specificity uses k=TN, n=TN+FP. "
    "Per-class recall uses k=confusion_matrix[c][c], n=sum(confusion_matrix[c])."
)
INTERVALS_NOTE = (
    "Wilson score 95% intervals are exact binomial intervals on the counts "
    "in the stored confusion matrix. They are not a new experiment and do "
    "not replace accuracy or kappa."
)
ECE_ABSENT_NOTE = (
    "ECE requires per-image probabilities; not present in locked metrics artifact."
)
PROTECTED_KEYS = (
    "accuracy",
    "cohen_kappa",
    "confusion_matrix",
    "classification_report",
    "referable_dr_metrics",
)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> dict:
    """Wilson score interval for k successes in n Bernoulli trials."""
    successes = int(successes)
    n = int(n)
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"Invalid binomial counts k={successes}, n={n}.")
    if n == 0:
        return {
            "successes": successes,
            "n": 0,
            "point": None,
            "lower": None,
            "upper": None,
        }
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    return {
        "successes": successes,
        "n": n,
        "point": p,
        "lower": lower,
        "upper": upper,
    }


def binary_counts_from_referable(referable: dict) -> tuple[int, int, int, int] | None:
    matrix = referable.get("confusion_matrix_binary") if isinstance(referable, dict) else None
    if not _is_matrix(matrix, 2):
        return None
    tn = int(matrix[0][0])
    fp = int(matrix[0][1])
    fn = int(matrix[1][0])
    tp = int(matrix[1][1])
    return tn, fp, fn, tp


def binary_counts_from_grades(confusion: list) -> tuple[int, int, int, int]:
    """Referable = true or predicted grade >= 2."""
    if not _is_matrix(confusion, 5):
        raise ValueError("confusion_matrix must be 5x5 to derive referable counts.")
    tn = fp = fn = tp = 0
    for true_grade, row in enumerate(confusion):
        for pred_grade, count in enumerate(row):
            value = int(count)
            true_ref = true_grade >= 2
            pred_ref = pred_grade >= 2
            if true_ref and pred_ref:
                tp += value
            elif true_ref and not pred_ref:
                fn += value
            elif (not true_ref) and pred_ref:
                fp += value
            else:
                tn += value
    return tn, fp, fn, tp


def _is_matrix(value, size: int) -> bool:
    if not isinstance(value, list) or len(value) != size:
        return False
    return all(isinstance(row, list) and len(row) == size for row in value)


def referable_wilson(payload: dict) -> dict:
    referable = payload.get("referable_dr_metrics") or {}
    stored = binary_counts_from_referable(referable)
    if stored is not None:
        tn, fp, fn, tp = stored
        source = "referable_dr_metrics.confusion_matrix_binary"
    else:
        tn, fp, fn, tp = binary_counts_from_grades(payload.get("confusion_matrix"))
        source = "confusion_matrix with referable = grade >= 2"
    sensitivity = wilson_interval(tp, tp + fn)
    specificity = wilson_interval(tn, tn + fp)
    return {
        "method": "Wilson score interval",
        "confidence_level": 0.95,
        "z": Z_95,
        "formula": WILSON_FORMULA,
        "source": source,
        "note": INTERVALS_NOTE,
        "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "referable_sensitivity": sensitivity,
        "referable_specificity": specificity,
    }


def per_class_wilson_recall(confusion: list) -> list[dict]:
    if not _is_matrix(confusion, 5):
        raise ValueError("confusion_matrix must be 5x5 for per-class recall intervals.")
    rows = []
    for grade, row in enumerate(confusion):
        support = int(sum(int(v) for v in row))
        true_positives = int(row[grade])
        interval = wilson_interval(true_positives, support)
        rows.append(
            {
                "grade": grade,
                "true_positives": true_positives,
                "support": support,
                "recall": interval["point"],
                "lower": interval["lower"],
                "upper": interval["upper"],
                "confidence_level": 0.95,
                "method": "Wilson score interval",
            }
        )
    return rows


def _looks_like_probability_rows(value) -> bool:
    if not isinstance(value, list) or len(value) < 2:
        return False
    for row in value:
        if not isinstance(row, list) or len(row) < 2:
            return False
        try:
            nums = [float(x) for x in row]
        except (TypeError, ValueError):
            return False
        if any(n < -1e-6 or n > 1.0 + 1e-6 for n in nums):
            return False
        total = sum(nums)
        if abs(total - 1.0) > 0.05:
            return False
    return True


def _aligned_labels(container: dict, n_rows: int):
    for key in ("labels", "y_true", "diagnosis", "targets"):
        labels = container.get(key)
        if isinstance(labels, list) and len(labels) == n_rows:
            try:
                return [int(v) for v in labels]
            except (TypeError, ValueError):
                return None
    return None


def _ece(prob_rows: list, labels: list, n_bins: int = 15) -> float:
    """Multiclass ECE using confidence = max class probability. Not estimated."""
    n = len(labels)
    if n == 0 or len(prob_rows) != n:
        raise ValueError("Probability rows and labels are not aligned.")
    confidences = []
    correct = []
    for row, label in zip(prob_rows, labels):
        probs = [float(x) for x in row]
        pred = max(range(len(probs)), key=probs.__getitem__)
        confidences.append(probs[pred])
        correct.append(1.0 if pred == label else 0.0)
    ece = 0.0
    for bin_index in range(n_bins):
        lo = bin_index / n_bins
        hi = (bin_index + 1) / n_bins
        chosen = []
        for conf, hit in zip(confidences, correct):
            in_bin = (conf >= lo and conf <= hi) if bin_index == 0 else (conf > lo and conf <= hi)
            if in_bin:
                chosen.append((conf, hit))
        if not chosen:
            continue
        acc = sum(hit for _, hit in chosen) / len(chosen)
        mean_conf = sum(conf for conf, _ in chosen) / len(chosen)
        ece += (len(chosen) / n) * abs(acc - mean_conf)
    return float(ece)


def _probs_in_mapping(mapping: dict) -> tuple[list, list] | None:
    if not isinstance(mapping, dict):
        return None
    for key in ("probabilities", "y_proba", "per_image_probabilities"):
        rows = mapping.get(key)
        if _looks_like_probability_rows(rows):
            labels = _aligned_labels(mapping, len(rows))
            if labels is not None:
                return rows, labels
    return None


def find_per_image_probabilities(payload: dict, outputs_dir: Path) -> dict | None:
    """Return aligned probabilities only when an artifact stores them explicitly."""
    embedded = _probs_in_mapping(payload)
    if embedded is not None:
        rows, labels = embedded
        return {
            "source": str(DEFAULT_METRICS.name),
            "probabilities": rows,
            "labels": labels,
        }
    if not outputs_dir.is_dir():
        return None
    tokens = ("pred", "prob", "holdout", "calib")
    for path in sorted(outputs_dir.iterdir()):
        if not path.is_file() or path.name == "external_metrics.json":
            continue
        if path.suffix.lower() != ".json":
            continue
        if not any(token in path.name.lower() for token in tokens):
            continue
        if path.stat().st_size > 20_000_000:
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        found = _probs_in_mapping(document) if isinstance(document, dict) else None
        if found is None and isinstance(document, dict):
            for value in document.values():
                if isinstance(value, dict):
                    found = _probs_in_mapping(value)
                    if found is not None:
                        break
        if found is None:
            continue
        rows, labels = found
        return {"source": path.name, "probabilities": rows, "labels": labels}
    return None


def calibration_block(payload: dict, outputs_dir: Path) -> dict:
    found = find_per_image_probabilities(payload, outputs_dir)
    if found is None:
        return {
            "ece": None,
            "note": ECE_ABSENT_NOTE,
        }
    ece = _ece(found["probabilities"], found["labels"])
    return {
        "ece": ece,
        "n": len(found["labels"]),
        "n_bins": 15,
        "source": found["source"],
        "note": (
            "ECE computed from per-image probabilities stored alongside the "
            "locked metrics. Not a new experiment."
        ),
    }


def enrich_payload(payload: dict, outputs_dir: Path) -> dict:
    """Return a copy of payload plus interval fields. Protected metrics stay put."""
    before = {key: copy.deepcopy(payload[key]) for key in PROTECTED_KEYS if key in payload}
    enriched = copy.deepcopy(payload)
    enriched["wilson_intervals"] = referable_wilson(enriched)
    enriched["per_class_wilson_recall"] = per_class_wilson_recall(enriched.get("confusion_matrix"))
    enriched["calibration"] = calibration_block(payload, outputs_dir)
    metadata = enriched.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        enriched["metadata"] = metadata
    metadata["wilson_intervals_note"] = INTERVALS_NOTE
    for key, original in before.items():
        if enriched.get(key) != original:
            raise RuntimeError(f"Refusing to change protected metric '{key}'.")
    return enriched


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def enrich_file(metrics_path: Path, enriched_path: Path) -> dict:
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics artifact: {metrics_path}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Metrics artifact must be a JSON object.")
    enriched = enrich_payload(payload, metrics_path.parent)
    _write_json(enriched_path, enriched)
    if enriched_path.resolve() != metrics_path.resolve():
        _write_json(metrics_path, enriched)
    return enriched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--enriched", type=Path, default=DEFAULT_ENRICHED)
    args = parser.parse_args(argv)
    enriched = enrich_file(args.metrics, args.enriched)
    sensitivity = enriched["wilson_intervals"]["referable_sensitivity"]
    specificity = enriched["wilson_intervals"]["referable_specificity"]
    calibration = enriched["calibration"]
    print(f"Wrote {args.enriched}")
    print(f"Merged additive keys into {args.metrics}")
    print(
        "referable sensitivity "
        f"{sensitivity['point']:.6f} "
        f"[{sensitivity['lower']:.6f}, {sensitivity['upper']:.6f}] "
        f"(k={sensitivity['successes']}, n={sensitivity['n']})"
    )
    print(
        "referable specificity "
        f"{specificity['point']:.6f} "
        f"[{specificity['lower']:.6f}, {specificity['upper']:.6f}] "
        f"(k={specificity['successes']}, n={specificity['n']})"
    )
    print(f"calibration.ece={calibration['ece']!r}")
    print(f"accuracy unchanged: {enriched.get('accuracy')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
