"""
Locked internal hold-out evaluation for the grading fusion model.

Produces real metrics only (no placeholders) into outputs/external_metrics.json.
This is an APTOS train-split hold-out, NOT external clinical validation.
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
from sklearn.model_selection import train_test_split

from src.core.constants import CLINICAL_COLS, MODEL_VERSION
from src.core.grading_ops import grade_image
from src.core.model_registry import get_registry
from src.quality.utils import load_image

TRAIN_CSV = PROJECT_ROOT / "data/raw/aptos/train.csv"
IMG_DIR = PROJECT_ROOT / "data/raw/aptos"
CLINICAL_CSV = PROJECT_ROOT / "data/processed/aptos/clinical_features.csv"
HOLDOUT_CSV = PROJECT_ROOT / "outputs/locked_holdout.csv"
METRICS_JSON = PROJECT_ROOT / "outputs/external_metrics.json"
NOTES_MD = PROJECT_ROOT / "outputs/EVALUATION_NOTES.md"

SPLIT_SEED = 42
TEST_SIZE = 0.15


def _metadata_checkpoint(reg) -> str:
    """Prefer the registry grading checkpoint over a hardcoded filename."""
    raw = getattr(reg, "grading_checkpoint", None)
    if raw is None or raw == "":
        return "models/grading_fusion.pth"
    path = Path(raw)
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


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
        "n_referable_positive": int(yt.sum()),
        "n_referable_negative": int(len(yt) - yt.sum()),
    }


def _build_holdout(labels_df: pd.DataFrame, regenerate: bool) -> pd.DataFrame:
    if HOLDOUT_CSV.exists() and not regenerate:
        holdout = pd.read_csv(HOLDOUT_CSV)
        if {"id_code", "diagnosis"}.issubset(holdout.columns):
            return holdout
    _, holdout = train_test_split(
        labels_df,
        test_size=TEST_SIZE,
        random_state=SPLIT_SEED,
        stratify=labels_df["diagnosis"],
    )
    holdout = holdout[["id_code", "diagnosis"]].sort_values("id_code").reset_index(drop=True)
    HOLDOUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(HOLDOUT_CSV, index=False)
    return holdout


def _clinical_vector(row: pd.Series) -> np.ndarray:
    return np.array([float(row[c]) for c in CLINICAL_COLS], dtype=np.float32)


def _subsample_stratified(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_samples:
        return df
    _, sample = train_test_split(
        df,
        test_size=max_samples,
        random_state=seed,
        stratify=df["diagnosis"],
    )
    return sample.sort_values("id_code").reset_index(drop=True)


def run_evaluation(
    max_samples: int | None = None,
    regenerate_holdout: bool = False,
    use_clinical_csv: bool = True,
) -> dict:
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"Missing labels: {TRAIN_CSV}")

    reg = get_registry()
    if reg.get("grading") is None:
        raise RuntimeError(
            "Grading model not loaded. Expected models/grading_fusion.pth — "
            f"status: {reg.status.get('grading')}"
        )

    labels_df = pd.read_csv(TRAIN_CSV)
    holdout = _build_holdout(labels_df, regenerate=regenerate_holdout)

    clinical_lookup: dict[str, pd.Series] = {}
    clinical_path_used = None
    if use_clinical_csv and CLINICAL_CSV.exists():
        clinical_df = pd.read_csv(CLINICAL_CSV)
        clinical_path_used = str(CLINICAL_CSV.relative_to(PROJECT_ROOT))
        for _, row in clinical_df.iterrows():
            clinical_lookup[str(row["id_code"])] = row

    eval_df = holdout
    subsampled = False
    if max_samples is not None and len(eval_df) > max_samples:
        eval_df = _subsample_stratified(eval_df, max_samples, SPLIT_SEED)
        subsampled = True

    preds: list[int] = []
    targets: list[int] = []
    skipped: list[str] = []

    for _, row in eval_df.iterrows():
        img_id = str(row["id_code"])
        target = int(row["diagnosis"])
        img_path = IMG_DIR / f"{img_id}.png"
        if not img_path.exists():
            skipped.append(img_id)
            continue

        img_bgr = load_image(str(img_path))
        if img_bgr is None or img_bgr.size == 0:
            skipped.append(img_id)
            continue

        clinical_feats = None
        if img_id in clinical_lookup:
            clinical_feats = _clinical_vector(clinical_lookup[img_id])

        result = grade_image(img_bgr, clinical_feats=clinical_feats, use_temperature=True)
        if not result.get("available", True) and result.get("grade") is None:
            skipped.append(img_id)
            continue
        grade = result.get("grade")
        if grade is None:
            skipped.append(img_id)
            continue

        preds.append(int(grade))
        targets.append(target)

    if not targets:
        raise RuntimeError("No images were successfully evaluated.")

    y_true = np.array(targets, dtype=int)
    y_pred = np.array(preds, dtype=int)
    labels = list(range(5))

    accuracy = float(accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    referable = _referable_binary_metrics(y_true, y_pred)

    device_name = str(reg.device)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    payload = {
        "accuracy": accuracy,
        "cohen_kappa": kappa,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "referable_dr_metrics": referable,
        "metadata": {
            "dataset": "APTOS 2019 (Kaggle train labels)",
            "n_samples": len(y_true),
            "n_holdout_total": len(holdout),
            "n_skipped": len(skipped),
            "split": {
                "method": "stratified_holdout",
                "test_size": TEST_SIZE,
                "random_state": SPLIT_SEED,
                "holdout_manifest": str(HOLDOUT_CSV.relative_to(PROJECT_ROOT)),
            },
            "subsampled": subsampled,
            "max_samples_cap": max_samples,
            "clinical_features_source": clinical_path_used or "runtime_extract_clinical_features",
            "seed": SPLIT_SEED,
            "model_version": MODEL_VERSION,
            "checkpoint": _metadata_checkpoint(reg),
            "temperature_scaling": True,
            "device": device_name,
            "timestamp_utc": timestamp,
            "validation_scope": "INTERNAL_HOLDOUT",
            "note": (
                "Metrics computed on a fixed stratified hold-out from APTOS train.csv. "
                "This is NOT external multi-site clinical validation and is NOT comparable "
                "to FDA-cleared device performance claims."
            ),
        },
    }

    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    _write_notes(payload, skipped)
    return payload


def _write_notes(payload: dict, skipped: list[str]) -> None:
    meta = payload["metadata"]
    ref = payload.get("referable_dr_metrics", {})
    lines = [
        "# Locked evaluation notes (RetinaScan AI)",
        "",
        "## Scope",
        "- **Internal APTOS hold-out only** — not independent external clinical validation.",
        "- **Not FDA-comparable** and not suitable for regulatory or marketing performance claims.",
        "",
        "## Methodology",
        f"- Labels: `data/raw/aptos/train.csv` ({meta['dataset']}).",
        f"- Hold-out: stratified split `test_size={meta['split']['test_size']}`, "
        f"`random_state={meta['split']['random_state']}`; manifest `{meta['split']['holdout_manifest']}`.",
        f"- Model: `{meta['checkpoint']}` ({meta['model_version']}), temperature scaling: "
        f"{meta['temperature_scaling']}.",
        f"- Inference path: `grade_image` via `ModelRegistry` on device `{meta['device']}`.",
        f"- Clinical features: `{meta['clinical_features_source']}`.",
        "- Metrics: accuracy, quadratic weighted Cohen's kappa, 5-class confusion matrix, "
        "sklearn classification report, referable DR (grade ≥ 2) sensitivity/specificity.",
        "",
        "## This run",
        f"- UTC timestamp: {meta['timestamp_utc']}",
        f"- Evaluated samples: {meta['n_samples']} (hold-out pool size {meta['n_holdout_total']}).",
    ]
    if meta.get("subsampled"):
        lines.append(
            f"- **Subsampled** to max {meta['max_samples_cap']} stratified images for runtime; "
            "see JSON metadata."
        )
    if skipped:
        lines.append(f"- Skipped IDs ({len(skipped)}): {', '.join(skipped[:20])}"
                       + (" …" if len(skipped) > 20 else ""))
    lines.extend(
        [
            "",
            "## Headline metrics (from this run)",
            f"- Accuracy: {payload['accuracy'] * 100:.2f}%",
            f"- Quadratic weighted κ: {payload['cohen_kappa']:.4f}",
        ]
    )
    if "sensitivity" in ref:
        lines.append(
            f"- Referable DR sensitivity: {ref['sensitivity']:.4f} "
            f"(specificity: {ref.get('specificity', float('nan')):.4f})"
        )
    lines.append("")
    lines.append("Regenerate: `.venv/Scripts/python.exe scripts/tools/run_locked_evaluation.py`")
    NOTES_MD.parent.mkdir(parents=True, exist_ok=True)
    NOTES_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run locked APTOS hold-out evaluation.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap (stratified) for runtime; full hold-out if omitted.",
    )
    parser.add_argument(
        "--regenerate-holdout",
        action="store_true",
        help="Recreate outputs/locked_holdout.csv from train.csv split.",
    )
    parser.add_argument(
        "--no-clinical-csv",
        action="store_true",
        help="Re-extract clinical features at inference instead of CSV.",
    )
    args = parser.parse_args()

    payload = run_evaluation(
        max_samples=args.max_samples,
        regenerate_holdout=args.regenerate_holdout,
        use_clinical_csv=not args.no_clinical_csv,
    )
    meta = payload["metadata"]
    print("Locked evaluation complete.")
    print(f"  Samples: {meta['n_samples']}")
    print(f"  Accuracy: {payload['accuracy'] * 100:.2f}%")
    print(f"  Quadratic κ: {payload['cohen_kappa']:.4f}")
    ref = payload.get("referable_dr_metrics", {})
    if ref:
        print(f"  Referable sensitivity: {ref['sensitivity']:.4f}")
        print(f"  Referable specificity: {ref['specificity']:.4f}")
    print(f"  Wrote: {METRICS_JSON}")
    print(f"  Wrote: {NOTES_MD}")


if __name__ == "__main__":
    main()