"""Compare grading checkpoints on the locked APTOS hold-out (real labels only)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.bootstrap import setup_project_root

setup_project_root()

from scripts.train.train_grading_fusion_weighted import (  # noqa: E402
    CLINICAL_CSV,
    EvidenceAwareFusion,
    FusionDataset,
    HOLDOUT_CSV,
    IMG_DIR,
    LABELS_CSV,
)
from src.core.constants import CLINICAL_COLS, MODEL_VERSION
from torchvision import transforms


def build_eval_transforms():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _load_model(ckpt: Path, device: torch.device) -> EvidenceAwareFusion:
    model = EvidenceAwareFusion(num_clinical_features=len(CLINICAL_COLS), num_classes=5).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def _predict(model, loader, device):
    ys, preds = [], []
    for images, clinical, labels in loader:
        images = images.to(device)
        clinical = clinical.to(device)
        logits = model(images, clinical)
        pred = logits.argmax(dim=1).cpu().numpy()
        preds.extend(pred.tolist())
        ys.extend(labels.numpy().tolist())
    return np.asarray(ys), np.asarray(preds)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    holdout = pd.read_csv(HOLDOUT_CSV)
    clinical = pd.read_csv(CLINICAL_CSV)
    # holdout may use id_code or image id
    if "id_code" not in holdout.columns and "image" in holdout.columns:
        holdout = holdout.rename(columns={"image": "id_code"})
    if "diagnosis" not in holdout.columns and "grade" in holdout.columns:
        holdout = holdout.rename(columns={"grade": "diagnosis"})
    if "diagnosis" in clinical.columns:
        clinical = clinical.drop(columns=["diagnosis"])
    df = holdout.merge(clinical, on="id_code", how="inner")
    transform = build_eval_transforms()
    ds = FusionDataset(df, IMG_DIR, transform=transform)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    checkpoints = {
        "grading_fusion": ROOT / "models/grading_fusion.pth",
        "grading_fusion_weighted": ROOT / "models/grading_fusion_weighted.pth",
    }
    results = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_samples": len(df),
        "holdout": str(HOLDOUT_CSV),
        "model_version_baseline": MODEL_VERSION,
        "checkpoints": {},
    }
    for name, path in checkpoints.items():
        if not path.exists():
            results["checkpoints"][name] = {"available": False, "path": str(path)}
            continue
        model = _load_model(path, device)
        y_true, y_pred = _predict(model, loader, device)
        results["checkpoints"][name] = {
            "available": True,
            "path": str(path),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "cohen_kappa_quadratic": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(5))).tolist(),
            "classification_report": classification_report(
                y_true, y_pred, labels=list(range(5)), output_dict=True, zero_division=0
            ),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out = ROOT / "outputs/checkpoint_comparison_holdout.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "classification_report" and kk != "confusion_matrix"} if isinstance(v, dict) else v for k, v in results["checkpoints"].items()}, indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()
