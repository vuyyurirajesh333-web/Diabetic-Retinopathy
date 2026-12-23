"""Test the supporting models on labelled images they were not trained on.

lesions    IDRiD official test set (27 photos)
vessels    5 DRIVE photos kept out of training
landmarks  IDRiD official test set (103 photos)
quality    clean test photos, then the same photos damaged on purpose
heatmap    does Grad-CAM point at the lesions experts marked? (IDRiD test)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/train"), str(Path(__file__).parent)]

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.models.packages import load_package

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save(name, result):
    (ROOT / f"outputs/evaluation/{name}.json").write_text(json.dumps(result, indent=2))
    print(name, json.dumps(result)[:1500])


def lesions():
    from train_segmenter import curves, load_idrid, predict

    model, meta = load_package("lesion_segmenter", DEVICE)
    x, y, _ = load_idrid("b. Testing Set", meta["input_size"])
    pr = predict(model, x)
    out = {"photos": len(x), "classes": {}}
    for c, name in enumerate(meta["classes"]):
        truth = y[..., c] > 127
        ap, _, _, _, _ = curves(pr[:, c].ravel(), truth.ravel())
        hit = pr[:, c] > meta["thresholds"][name] * 255
        inter = (hit & truth).sum()
        found = []
        for h, t in zip(hit, truth):  # share of separate lesions touched by the prediction
            n, lab = cv2.connectedComponents(t.astype(np.uint8))
            found += [bool(h[lab == i].any()) for i in range(1, n)] if n < 400 else list(np.isin(np.arange(1, n), np.unique(lab[h])))
        out["classes"][name] = {"average_precision": ap, "dice": float(2 * inter / (hit.sum() + truth.sum())),
                                "lesions_found": float(np.mean(found)), "lesions": len(found)}
    save("lesions", out)


def vessels():
    from train_segmenter import curves, load_drive, predict

    model, meta = load_package("vessel_segmenter", DEVICE)
    x, y, names = load_drive(meta["input_size"])
    keep = [i for i, n in enumerate(names) if n in meta["training"]["split"]["test"]]
    pr, truth = predict(model, x[keep])[:, 0], y[keep][..., 0] > 127
    hit = pr > meta["thresholds"]["vessels"] * 255
    save("vessels", {"photos": len(keep), "average_precision": curves(pr.ravel(), truth.ravel())[0],
                     "auc": float(roc_auc_score(truth.ravel(), pr.ravel())),
                     "dice": float(2 * (hit & truth).sum() / (hit.sum() + truth.sum()))})


def landmarks():
    from train_landmarks import load, predict

    model, _ = load_package("landmarks", DEVICE)
    x, p, side = load("test")
    err = np.linalg.norm(predict(model, x) - p, axis=2)
    disc = 0.14  # typical disc width as a share of the retina width
    save("landmarks", {"photos": len(x), **{n: {
        "mean_error_disc_widths": float(err[:, i].mean() / disc), "median_error_disc_widths": float(np.median(err[:, i]) / disc),
        "within_half_disc_width": float((err[:, i] < disc / 2).mean()), "within_one_disc_width": float((err[:, i] < disc).mean()),
        "mean_error_pixels_full_size": float((err[:, i] * side).mean())} for i, n in enumerate(("optic_disc", "fovea"))}})


def quality():
    from degrade import KINDS, degrade

    from src.core.grading_ops import compute_quality

    df = pd.read_csv(ROOT / "data/processed/aptos_splits.csv")
    ids = df[df.split == "test"].id_code.sample(120, random_state=1).tolist()
    random.seed(5)
    np.random.seed(5)
    clean, bad = [], {k: [] for k in KINDS}
    for n, i in enumerate(ids):
        img = cv2.imread(str(ROOT / f"data/processed/aptos_640/{i}.jpg"))
        clean.append(compute_quality(img)["overall"])
        kind = KINDS[n % len(KINDS)]
        bad[kind].append(compute_quality(degrade(img, kind, 0.85)[0])["overall"])
    every = np.concatenate([bad[k] for k in KINDS])
    save("quality", {"note": "Damage is artificial. No human quality labels were available.", "photos": len(ids),
                     "auc": float(roc_auc_score([0] * len(clean) + [1] * len(every), -np.concatenate([clean, every]))),
                     "clean_accepted": float(np.mean(np.array(clean) >= 50)), "damaged_rejected_or_flagged": float(np.mean(every < 50)),
                     "rejected_or_flagged_by_damage": {k: float(np.mean(np.array(v) < 50)) for k, v in bad.items()}})


def heatmap():
    from train_segmenter import IDRID, load_idrid

    from src.core.grading_ops import compute_gradcam, grade_image

    x, y, names = load_idrid("b. Testing Set", 1280)
    hits, share, area, base = [], [], [], []
    for i, n in enumerate(names):
        img = cv2.imread(str(IDRID / f"1. Original Images/b. Testing Set/{n}.jpg"))
        cam = compute_gradcam(img, grade_image(img)["grade"])["heatmap"]
        lesion = cv2.resize(y[i][..., :4].max(-1), cam.shape[::-1]) > 60
        near = cv2.dilate(lesion.astype(np.uint8), np.ones((45, 45), np.uint8)) > 0
        r, c = np.unravel_index(cam.argmax(), cam.shape)
        retina = cv2.resize(x[i], cam.shape[::-1]).max(-1) > 20
        hits.append(bool(near[r, c]))
        base.append(float(near[retina].mean()))
        share.append(float(cam[lesion].sum() / cam.sum()))
        area.append(float(lesion[retina].mean()))
    save("heatmap", {"photos": len(names), "peak_on_or_next_to_lesion": float(np.mean(hits)), "same_by_chance": float(np.mean(base)),
                     "heat_inside_lesions": float(np.mean(share)), "lesion_share_of_retina": float(np.mean(area))})


if __name__ == "__main__":
    for part in sys.argv[1:] or ["lesions", "vessels", "landmarks", "quality", "heatmap"]:
        globals()[part]()
