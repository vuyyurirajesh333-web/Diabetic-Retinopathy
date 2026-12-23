"""Train the lesion model (IDRiD) or the vessel model (DRIVE).

python scripts/train/train_segmenter.py lesions
python scripts/train/train_segmenter.py vessels

Lesions use the official IDRiD split: 54 training images (9 kept for choosing the
best epoch) and 27 test images that training never sees. One crop in four comes from
healthy APTOS training photos (grade 0). They show the model what is not a lesion:
without them it put marks on most healthy photos from that camera set. DRIVE only ships vessel
labels for 20 images, so 5 of them are kept as the test set.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

from common import DEVICE, ROOT, Ema, color_jitter, cosine, normalise, random_affine, seed_all, seed_worker, to_tensor, wait_for_power

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from src.core.fundus_preprocess import apply_crop, find_retina_crop, to_model_input
from src.models.packages import build_network, load_local_imagenet, save_package

IDRID = ROOT / "data/raw/idrid/A. Segmentation/A. Segmentation"
LESIONS = [("microaneurysms", "1. Microaneurysms", "MA"), ("hemorrhages", "2. Haemorrhages", "HE"),
           ("hard_exudates", "3. Hard Exudates", "EX"), ("soft_exudates", "4. Soft Exudates", "SE"),
           ("optic_disc", "5. Optic Disc", "OD")]
SIZES = {"lesions": 1280, "vessels": 576}


def load_idrid(part: str, size: int):
    img_dir = IDRID / "1. Original Images" / part
    gt = IDRID / "2. All Segmentation Groundtruths" / part
    cache = ROOT / "data/processed" / f"idrid_seg_{size}_{part[0]}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"], z["n"].tolist()
    xs, ys, names = [], [], []
    for p in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(p))
        crop = find_retina_crop(img)
        chans = []
        for _, folder, code in LESIONS:
            f = gt / folder / f"{p.stem}_{code}.tif"
            # No file for a lesion type means the annotators found none in this eye.
            m = (cv2.imread(str(f), 0) > 0).astype(np.uint8) * 255 if f.exists() else np.zeros(img.shape[:2], np.uint8)
            chans.append(apply_crop(m, crop, size))
        xs.append(apply_crop(img, crop, size))
        ys.append(np.stack(chans, -1))
        names.append(p.stem)
    x, y = np.stack(xs), np.stack(ys)
    np.savez_compressed(cache, x=x, y=y, n=np.array(names))
    return x, y, names


def load_drive(size: int):
    d = ROOT / "data/raw/drive/DRIVE/training"
    xs, ys, names = [], [], []
    for p in sorted((d / "images").glob("*.tif")):
        n = p.name[:2]
        img = cv2.imread(str(p))
        # 1st_manual holds the vessel labels. The mask folder only holds the camera's round field of view.
        ves = np.array(Image.open(d / "1st_manual" / f"{n}_manual1.gif").convert("L"))
        crop = find_retina_crop(img)
        xs.append(apply_crop(img, crop, size))
        ys.append(apply_crop(ves, crop, size)[..., None])
        names.append(n)
    return np.stack(xs), np.stack(ys), names


def healthy_photos(size: int, count: int = 300):
    """Grade 0 photos from the APTOS training split, cropped and saved once."""
    import pandas as pd

    folder = ROOT / f"data/processed/aptos_healthy_{size}"
    folder.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data/processed/aptos_splits.csv")
    ids = df[(df.split == "train") & (df.diagnosis == 0)].id_code.sample(count, random_state=0)
    for i in ids:
        if not (folder / f"{i}.jpg").exists():
            img = cv2.imread(str(ROOT / f"data/raw/aptos/{i}.png"))
            cv2.imwrite(str(folder / f"{i}.jpg"), apply_crop(img, find_retina_crop(img), size), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return [str(folder / f"{i}.jpg") for i in ids]


class Crops(Dataset):
    """Returns picture, masks, and which masks count (healthy photos have no optic disc label)."""

    def __init__(self, x, y, crop, length, jitter, healthy=()):
        self.x, self.y, self.crop, self.n, self.jitter, self.healthy = x, y, crop, length, jitter, healthy
        self.points = []
        for m in y:
            per = []
            for c in range(min(4, m.shape[2])):
                pts = np.argwhere(m[..., c] > 127)
                if len(pts):
                    per.append(pts[np.random.default_rng(0).permutation(len(pts))[:4000]])
            self.points.append(per)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        size, classes = self.x.shape[1], self.y.shape[-1]
        if self.healthy and i % 4 == 3:
            img, _, _ = random_affine(cv2.imread(random.choice(self.healthy)), self.crop,
                                      center=(random.uniform(0, size), random.uniform(0, size)), shift=0, scale=(0.8, 1.25))
            return to_tensor(color_jitter(img, self.jitter)), torch.zeros(classes, self.crop, self.crop), torch.tensor([1.0] * 4 + [0.0])
        i = i % len(self.x)
        if self.points[i] and random.random() < 0.75:
            cy, cx = random.choice(random.choice(self.points[i]))
            cx, cy = cx + random.randint(-120, 120), cy + random.randint(-120, 120)
        else:
            cx, cy = random.randint(0, size), random.randint(0, size)
        chans = [self.y[i][..., c] for c in range(self.y.shape[-1])]
        img, masks, _ = random_affine(self.x[i], self.crop, chans, center=(float(cx), float(cy)), shift=0, scale=(0.8, 1.25))
        img = color_jitter(img, self.jitter)
        return to_tensor(img), torch.from_numpy(np.stack(masks).astype(np.float32) / 255), torch.ones(classes)


@torch.no_grad()
def predict(model, x):
    model.eval()
    out = []
    for img in x:
        t = torch.from_numpy(to_model_input(img))[None].to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            p = (torch.sigmoid(model(t)) + torch.sigmoid(model(t.flip(-1))).flip(-1)) / 2
        out.append((p[0].float().cpu().numpy() * 255).round().astype(np.uint8))
    return np.stack(out)  # N C H W


def curves(prob, truth):
    """Pixel-level precision and recall at every threshold, from histograms."""
    pos = np.bincount(prob[truth], minlength=256)[::-1].cumsum()
    neg = np.bincount(prob[~truth], minlength=256)[::-1].cumsum()
    prec = pos / np.maximum(pos + neg, 1)
    rec = pos / max(pos[-1], 1)
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))
    dice = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    b = int(np.argmax(dice))
    return ap, float(dice[b]), (255 - b) / 255, prec[::-1], rec[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["lesions", "vessels"])
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    seed_all(a.seed)
    size = SIZES[a.task]
    if a.task == "lesions":
        x, y, names = load_idrid("a. Training Set", size)
        classes, crop, batch, per_epoch, jitter = [n for n, _, _ in LESIONS], 512, 6, 480, 0.25
        healthy = healthy_photos(size)
        val = np.arange(len(x)) % 6 == 0
        train = ~val
        split = {"val": [n for n, v in zip(names, val) if v], "test": "IDRiD official testing set (27 images)"}
    else:
        x, y, names = load_drive(size)
        classes, crop, batch, per_epoch, jitter = ["vessels"], 384, 8, 320, 0.35
        healthy = []
        idx = np.arange(len(x))
        test, val = idx % 4 == 1, idx % 10 == 0
        train = ~(test | val)
        split = {"val": [n for n, v in zip(names, val) if v], "test": [n for n, v in zip(names, test) if v]}
    meta = {"kind": "segmenter", "arch": "resnet34", "classes": classes, "input_size": size}
    model = build_network(meta)
    print(a.task, "train", int(train.sum()), "val", int(val.sum()), "ImageNet start", load_local_imagenet(model.encoder, "resnet34"), flush=True)
    model = model.to(DEVICE)
    ema = Ema(model, 0.99)
    dl = DataLoader(Crops(x[train], y[train], crop, per_epoch, jitter, healthy), batch, shuffle=True, num_workers=3,
                    persistent_workers=True, worker_init_fn=seed_worker, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), 4e-4, weight_decay=1e-2)
    sched = cosine(opt, a.epochs * len(dl), 100)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    best = -1
    for ep in range(a.epochs):
        wait_for_power()
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb, wb in dl:
            xb, yb, wb = normalise(xb), yb.to(DEVICE), wb.to(DEVICE)[..., None, None]
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                z = model(xb)
            z = z.float()
            p = torch.sigmoid(z) * wb
            tp = (p * yb).sum((0, 2, 3))
            tversky = (tp + 20) / (tp + 0.4 * (p * (1 - yb)).sum((0, 2, 3)) + 0.6 * ((1 - p) * yb).sum((0, 2, 3)) + 20)
            loss = F.binary_cross_entropy_with_logits(z, yb, weight=wb.expand_as(z)) * 2 + (1 - tversky).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            total += loss.item()
        if ep % 3 == 2 or ep == a.epochs - 1:
            pr = predict(ema.model, x[val])
            res = [curves(pr[:, c].ravel(), (y[val][..., c] > 127).ravel()) for c in range(len(classes))]
            score = float(np.mean([r[0] for r in res]))
            print(f"{ep+1:02d} loss {total/len(dl):.3f} val AP " + " ".join(f"{c}={r[0]:.3f}" for c, r in zip(classes, res)) + f" {time.time()-t0:.0f}s", flush=True)
            if score > best:
                best = score
                meta["thresholds"] = {c: round(r[2], 3) for c, r in zip(classes, res)}
                meta["training"] = {"split": split, "healthy_photos_added": len(healthy), "best_epoch": ep + 1, "val_ap": {c: r[0] for c, r in zip(classes, res)}}
                save_package("lesion_segmenter" if a.task == "lesions" else "vessel_segmenter", ema.model, meta)


if __name__ == "__main__":
    main()
