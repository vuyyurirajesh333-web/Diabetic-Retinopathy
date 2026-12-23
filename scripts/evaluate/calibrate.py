"""After training: calibrate the grader and store its reference numbers.

Uses only training and validation photos. Writes into the grader's JSON:
calibration, referable threshold and version; and the reference file for the
"is this photo unusual?" check. Run it once for every new grader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from metrics import grading_report
from src.core.fundus_preprocess import to_model_input
from src.core.grading_ops import calibrate, pick_grade
from src.models.packages import load_package

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def run(model, ids, size):
    logits, feats = [], []
    for i in range(0, len(ids), 16):
        x = np.stack([to_model_input(cv2.resize(cv2.imread(str(ROOT / f"data/processed/aptos_640/{k}.jpg")),
                                                (size, size), interpolation=cv2.INTER_AREA)) for k in ids[i : i + 16]])
        x = torch.from_numpy(x).to(DEVICE)
        f = model.forward_head(model.forward_features(x), pre_logits=True)
        logits.append(((model.get_classifier()(f) + model(x.flip(-1))) / 2).float().cpu().numpy())
        feats.append(f.float().cpu().numpy())
    return np.concatenate(logits), np.concatenate(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dr_grader")
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    a = ap.parse_args()
    model, meta = load_package(a.name, DEVICE)
    df = pd.read_csv(ROOT / "data/processed/aptos_splits.csv")
    va = df[df.split == "val"]
    tr = df[df.split == "train"]
    tr = tr.sample(min(1200, len(tr)), random_state=0)
    zv, fv = run(model, va.id_code.tolist(), meta["input_size"])
    _, ft = run(model, tr.id_code.tolist(), meta["input_size"])
    y = va.diagnosis.to_numpy()

    slope, shift = [], []
    for k in range(4):
        lr = LogisticRegression(C=1.0).fit(zv[:, k : k + 1], y > k)
        slope.append(float(lr.coef_[0, 0]))
        shift.append(float(lr.intercept_[0]))
    meta["calibration"] = {"slope": slope, "shift": shift, "fitted_on": f"{len(va)} validation photos"}
    cum = np.stack([calibrate(z, meta) for z in zv])
    grade = np.array([pick_grade(c, meta) for c in cum])

    ref = np.sort(cum[y >= 2, 1])
    allowed = int(np.floor((1 - a.target_sensitivity) * len(ref)))
    meta["referable_threshold"] = round(min(0.5, float(ref[allowed]) * 0.98), 4)
    meta["referable_threshold_rule"] = f"highest cut-off that finds at least {a.target_sensitivity:.0%} of referable validation photos"
    meta["validation"] = grading_report(y, grade, cum[:, 1], meta["referable_threshold"], cum[:, 2], n_boot=300)

    mean = ft.mean(0)
    _, s, vt = np.linalg.svd(ft - mean, full_matrices=False)
    dim = 32
    var = (s[:dim] ** 2) / (len(ft) - 1)
    dist = np.sqrt((((fv - mean) @ vt[:dim].T) ** 2 / var).sum(1))
    np.savez(ROOT / f"models/{a.name}_reference.npz", mean=mean, components=vt[:dim], variance=var,
             reference_distances=np.sort(dist), medium=np.percentile(dist, 95), high=np.percentile(dist, 99))
    digest = hashlib.sha256((ROOT / f"models/{a.name}.pth").read_bytes()).hexdigest()[:6]
    meta["version"] = f"{a.name}-{meta['arch']}-{meta['input_size']}-{digest}"
    meta["calibrated_on"] = date.today().isoformat()
    (ROOT / f"models/{a.name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    v = meta["validation"]
    print(meta["version"], "| threshold", meta["referable_threshold"], "| val kappa %.3f sens %.3f spec %.3f ECE %.3f" % (
        v["quadratic_kappa"]["point"], v["sensitivity"]["point"], v["specificity"]["point"], v["calibration_referable"]["ece"]))


if __name__ == "__main__":
    main()
