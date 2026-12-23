"""
Compare PyTorch vs ONNX grading fusion logits and argmax on sample fundus images.

Does not enable use_onnx in configs/config.yaml — loads ONNX only inside this script.
Writes outputs/onnx_parity.json.
"""
from __future__ import annotations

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

from src.core.grading_ops import extract_clinical_features, preprocess_fundus_tensor
from src.core.model_registry import ModelRegistry
from src.quality.utils import load_image

OUT_JSON = PROJECT_ROOT / "outputs/onnx_parity.json"
MAX_SAMPLES = 32
HOLDOUT_CSV = PROJECT_ROOT / "outputs/locked_holdout.csv"
APTOS_IMG_DIR = PROJECT_ROOT / "data/raw/aptos"
SAMPLE_GLOBS = [
    PROJECT_ROOT / "samples",
    PROJECT_ROOT / "samples/fundus",
]


def _collect_image_paths(limit: int) -> list[Path]:
    paths: list[Path] = []
    exts = {".png", ".jpg", ".jpeg"}

    if HOLDOUT_CSV.exists():
        df = pd.read_csv(HOLDOUT_CSV)
        if "id_code" in df.columns:
            for code in df["id_code"].astype(str).tolist():
                p = APTOS_IMG_DIR / f"{code}.png"
                if p.exists():
                    paths.append(p)
                if len(paths) >= limit:
                    return paths[:limit]

    for root in SAMPLE_GLOBS:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() in exts and p.is_file():
                if "invalid" in p.parts:
                    continue
                paths.append(p)
                if len(paths) >= limit:
                    return paths[:limit]

    return paths[:limit]


def _pytorch_logits(reg: ModelRegistry, img_bgr: np.ndarray, clinical: np.ndarray) -> np.ndarray:
    model = reg.get("grading")
    if model is None:
        raise RuntimeError("PyTorch grading_fusion.pth not loaded")
    import torch

    img_tensor = preprocess_fundus_tensor(img_bgr)
    clinical_tensor = torch.from_numpy(clinical.astype(np.float32)).unsqueeze(0).to(reg.device)
    with torch.no_grad():
        logits = model(img_tensor, clinical_tensor).squeeze(0).detach().cpu().numpy()
    return np.asarray(logits, dtype=np.float32).reshape(-1)


def _onnx_logits(reg_onnx: ModelRegistry, img_bgr: np.ndarray, clinical: np.ndarray) -> np.ndarray | None:
    img_tensor = preprocess_fundus_tensor(img_bgr)
    logits = reg_onnx.run_grading_onnx(
        img_tensor.cpu().numpy(),
        np.asarray(clinical, dtype=np.float32).reshape(1, -1),
    )
    if logits is None:
        return None
    return np.asarray(logits, dtype=np.float32).reshape(-1)


def run_parity(max_samples: int = MAX_SAMPLES) -> dict:
    reg_pt = ModelRegistry(runtime_config={"grading": {"use_onnx": False}})
    if reg_pt.get("grading") is None:
        raise RuntimeError(f"grading_fusion.pth unavailable: {reg_pt.status.get('grading')}")

    reg_onnx = ModelRegistry(
        runtime_config={"grading": {"use_onnx": True, "onnx_prefer_int8": False}}
    )
    onnx_loaded = reg_onnx._ensure_onnx_session(warn_only=True)
    if not onnx_loaded:
        raise RuntimeError(f"ONNX session unavailable: {reg_onnx.status.get('grading_onnx_runtime')}")

    paths = _collect_image_paths(max_samples)
    if not paths:
        raise FileNotFoundError("No sample images found under samples/ or APTOS holdout.")

    per_image: list[dict] = []
    argmax_matches = 0
    max_logit_delta = 0.0

    for img_path in paths:
        img_bgr = load_image(str(img_path))
        if img_bgr is None or img_bgr.size == 0:
            continue
        clinical, _ = extract_clinical_features(img_bgr)
        pt_logits = _pytorch_logits(reg_pt, img_bgr, clinical)
        ox_logits = _onnx_logits(reg_onnx, img_bgr, clinical)
        if ox_logits is None:
            continue
        pt_grade = int(np.argmax(pt_logits))
        ox_grade = int(np.argmax(ox_logits))
        agree = pt_grade == ox_grade
        if agree:
            argmax_matches += 1
        delta = float(np.max(np.abs(pt_logits - ox_logits)))
        max_logit_delta = max(max_logit_delta, delta)
        per_image.append(
            {
                "image": str(img_path.relative_to(PROJECT_ROOT)),
                "pytorch_argmax": pt_grade,
                "onnx_argmax": ox_grade,
                "argmax_match": agree,
                "max_logit_abs_diff": delta,
            }
        )

    n = len(per_image)
    if n == 0:
        raise RuntimeError("No images produced comparable PyTorch/ONNX logits.")

    return {
        "n_compared": n,
        "argmax_agreement_rate": float(argmax_matches / n),
        "argmax_agreements": argmax_matches,
        "max_logit_abs_diff_overall": max_logit_delta,
        "onnx_model": str(reg_onnx._onnx_path) if reg_onnx._onnx_path else None,
        "pytorch_checkpoint": "models/grading_fusion.pth",
        "config_note": "configs/config.yaml use_onnx left false; parity uses ephemeral ModelRegistry",
        "per_image": per_image,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="PyTorch vs ONNX grading parity check")
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    args = parser.parse_args()

    payload = run_parity(max_samples=args.max_samples)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Compared {payload['n_compared']} images")
    print(f"Argmax agreement: {payload['argmax_agreement_rate']:.4f}")
    print(f"Wrote {OUT_JSON.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()