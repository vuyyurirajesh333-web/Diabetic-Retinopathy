"""
External Messidor evaluation — only runs with verified official labels.

Refuses demo/random grades from scripts/data/create_messidor_grades.py.
Optional: --aptos-processed-test for internal APTOS processed split (real Kaggle labels).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root

PROJECT_ROOT = setup_project_root()

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)

from src.core.constants import MODEL_VERSION
from src.core.grading_ops import grade_image
from src.core.model_registry import get_registry
from src.quality.utils import load_image

MESSIDOR_DIR = PROJECT_ROOT / "data/raw/messidor"
MESSIDOR_GRADES = MESSIDOR_DIR / "grades.csv"
MESSIDOR_MARKER = MESSIDOR_DIR / "messidor_labels.verified"
MESSIDOR_METRICS = PROJECT_ROOT / "outputs/messidor_metrics.json"

APTOS_TEST_DIR = PROJECT_ROOT / "data/processed/aptos/test"
APTOS_TEST_LABELS = APTOS_TEST_DIR / "labels.csv"
APTOS_TEST_METRICS = PROJECT_ROOT / "outputs/aptos_processed_test_metrics.json"

DEMO_SCRIPT = "scripts/data/create_messidor_grades.py"


def verify_messidor_labels(grades_csv: Path, messidor_dir: Path) -> tuple[bool, str]:
    marker = messidor_dir / "messidor_labels.verified"
    if marker.exists():
        text = marker.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            return True, f"verified via sidecar marker ({marker.name})"
        return True, f"verified via empty marker file {marker.name}"

    if not grades_csv.exists():
        return (
            False,
            f"Missing {grades_csv.relative_to(PROJECT_ROOT)}. "
            f"See scripts/tools/prepare_messidor_labels.md",
        )

    df = pd.read_csv(grades_csv)
    if "image" not in df.columns or "grade" not in df.columns:
        return False, "grades.csv must contain columns: image, grade"

    if "label_source" not in df.columns:
        return (
            False,
            "grades.csv has no 'label_source' column — likely demo labels from "
            f"{DEMO_SCRIPT} (random.seed=42). "
            "Add label_source=official on every row or create messidor_labels.verified. "
            "See scripts/tools/prepare_messidor_labels.md",
        )

    if not (df["label_source"].astype(str).str.strip().str.lower() == "official").all():
        bad = df.loc[df["label_source"].astype(str).str.strip().str.lower() != "official"]
        return (
            False,
            f"{len(bad)} row(s) lack label_source=='official'. "
            "Refusing to compute metrics on unverified labels.",
        )

    return True, "label_source=official on all rows"


def _referable_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = (y_true >= 2).astype(int)
    yp = (y_pred >= 2).astype(int)
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    return {
        "referable_definition": "grade >= 2 (moderate NPDR or worse)",
        "confusion_matrix_binary": cm.tolist(),
        "sensitivity": sens,
        "specificity": spec,
    }


def _grade_folder(
    image_dir: Path,
    labels_df: pd.DataFrame,
    image_col: str,
    label_col: str,
) -> tuple[list[int], list[int], list[str]]:
    reg = get_registry()
    if reg.get("grading") is None:
        raise RuntimeError(
            f"Grading model not loaded (status: {reg.status.get('grading')})"
        )

    preds: list[int] = []
    targets: list[int] = []
    skipped: list[str] = []

    for _, row in labels_df.iterrows():
        fname = str(row[image_col])
        target = int(row[label_col])
        img_path = image_dir / fname
        if not img_path.exists():
            skipped.append(fname)
            continue
        img_bgr = load_image(str(img_path))
        if img_bgr is None or img_bgr.size == 0:
            skipped.append(fname)
            continue
        result = grade_image(img_bgr, use_temperature=True)
        grade = result.get("grade")
        if grade is None:
            skipped.append(fname)
            continue
        preds.append(int(grade))
        targets.append(target)

    return preds, targets, skipped


def evaluate_messidor() -> dict:
    ok, reason = verify_messidor_labels(MESSIDOR_GRADES, MESSIDOR_DIR)
    if not ok:
        print("MESSIDOR EVALUATION REFUSED")
        print(reason)
        print("\nNext steps: scripts/tools/prepare_messidor_labels.md")
        sys.exit(2)

    print(f"Messidor labels accepted: {reason}")
    df = pd.read_csv(MESSIDOR_GRADES)
    preds, targets, skipped = _grade_folder(MESSIDOR_DIR, df, "image", "grade")
    if not targets:
        raise RuntimeError("No Messidor images were successfully graded.")

    y_true = np.array(targets, dtype=int)
    y_pred = np.array(preds, dtype=int)
    labels = list(range(5))
    payload = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "referable_dr_metrics": _referable_binary_metrics(y_true, y_pred),
        "metadata": {
            "dataset": "Messidor (external)",
            "verification": reason,
            "n_samples": len(y_true),
            "n_skipped": len(skipped),
            "model_version": MODEL_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "grades_csv": str(MESSIDOR_GRADES.relative_to(PROJECT_ROOT)),
        },
    }
    return payload


def evaluate_aptos_processed_test() -> dict:
    if not APTOS_TEST_LABELS.exists():
        raise FileNotFoundError(f"Missing {APTOS_TEST_LABELS}")

    df = pd.read_csv(APTOS_TEST_LABELS)
    for col in ("filename", "diagnosis"):
        if col not in df.columns:
            raise ValueError(f"labels.csv must contain '{col}' (APTOS competition labels)")

    preds, targets, skipped = _grade_folder(APTOS_TEST_DIR, df, "filename", "diagnosis")
    if not targets:
        raise RuntimeError("No APTOS processed test images were successfully graded.")

    y_true = np.array(targets, dtype=int)
    y_pred = np.array(preds, dtype=int)
    labels = list(range(5))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "referable_dr_metrics": _referable_binary_metrics(y_true, y_pred),
        "metadata": {
            "dataset": "APTOS 2019 processed test split (internal check — not external validation)",
            "label_provenance": "Kaggle APTOS 2019 Blindness Detection competition labels",
            "n_samples": len(y_true),
            "n_labels_total": len(df),
            "n_skipped": len(skipped),
            "model_version": MODEL_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "labels_csv": str(APTOS_TEST_LABELS.relative_to(PROJECT_ROOT)),
            "image_dir": str(APTOS_TEST_DIR.relative_to(PROJECT_ROOT)),
        },
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Messidor / optional APTOS processed test evaluation")
    parser.add_argument(
        "--aptos-processed-test",
        action="store_true",
        help="Also evaluate data/processed/aptos/test (real APTOS labels)",
    )
    parser.add_argument(
        "--aptos-only",
        action="store_true",
        help="Skip Messidor; only run APTOS processed test evaluation",
    )
    args = parser.parse_args()

    if not args.aptos_only:
        try:
            metrics = evaluate_messidor()
            _write_json(MESSIDOR_METRICS, metrics)
        except SystemExit:
            raise
        except Exception as exc:
            ok, reason = verify_messidor_labels(MESSIDOR_GRADES, MESSIDOR_DIR)
            if not ok:
                print(f"Messidor skipped: {reason}")
            else:
                raise exc

    if args.aptos_processed_test or args.aptos_only:
        aptos_metrics = evaluate_aptos_processed_test()
        _write_json(APTOS_TEST_METRICS, aptos_metrics)


if __name__ == "__main__":
    main()