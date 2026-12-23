"""Train the optic disc and fovea locator on IDRiD (413 train / 103 official test).

Fixes a mistake in the old fovea script: it mirrored pictures at random but did
not mirror the target point, so half of the mirrored examples taught a wrong answer.
"""
from __future__ import annotations

import time
from multiprocessing import Pool

from common import DEVICE, ROOT, Ema, color_jitter, cosine, normalise, random_affine, seed_all, seed_worker, to_tensor, wait_for_power

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.core.fundus_preprocess import square_retina
from src.models.packages import build_network, load_local_imagenet, save_package

BASE = ROOT / "data/raw/idrid/C. Localization/C. Localization"
SIZE = 384


def _one(args):
    path, od, fv = args
    cv2.setNumThreads(1)
    sq, c = square_retina(cv2.imread(path), SIZE)
    pts = [((p[0] - c.x0) / c.side, (p[1] - c.y0) / c.side) for p in (od, fv)]
    return sq, np.array(pts, np.float32), c.side


def load(part):
    train = part == "train"
    cache = ROOT / f"data/processed/idrid_loc_{SIZE}_{part}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["p"], z["side"]
    tag = "Training" if train else "Testing"
    pre = "a" if train else "b"
    od = pd.read_csv(BASE / f"2. Groundtruths/1. Optic Disc Center Location/{pre}. IDRiD_OD_Center_{tag} Set_Markups.csv")
    fv = pd.read_csv(BASE / f"2. Groundtruths/2. Fovea Center Location/IDRiD_Fovea_Center_{tag} Set_Markups.csv")
    cols = ["Image No", "X- Coordinate", "Y - Coordinate"]
    od, fv = (d[cols].dropna().set_index("Image No").astype(float) for d in (od, fv))
    img = BASE / "1. Original Images" / f"{pre}. {tag} Set"
    jobs = [(str(img / f"{i}.jpg"), tuple(od.loc[i]), tuple(fv.loc[i])) for i in od.index if (img / f"{i}.jpg").exists()]
    with Pool(5) as pool:
        res = pool.map(_one, jobs)
    x, p, s = (np.stack([r[k] for r in res]) for k in range(3))
    np.savez_compressed(cache, x=x, p=p, side=s)
    return x, p, s


class Points(Dataset):
    def __init__(self, x, p):
        self.x, self.p = x, p

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img, _, m = random_affine(self.x[i], SIZE, rotate=25, scale=(0.85, 1.15), shift=0.06)
        pts = np.hstack([self.p[i] * SIZE, np.ones((2, 1))]) @ m.T / SIZE
        return to_tensor(color_jitter(img, 0.25)), torch.tensor(pts.ravel(), dtype=torch.float32)


@torch.no_grad()
def predict(model, x):
    out = []
    for i in range(0, len(x), 32):
        t = normalise(torch.stack([to_tensor(v) for v in x[i : i + 32]]))
        a, b = model(t), model(t.flip(-1))
        b = b * torch.tensor([-1, 1, -1, 1], device=b.device) + torch.tensor([1, 0, 1, 0], device=b.device)
        out.append(((a + b) / 2).cpu())
    return torch.cat(out).numpy().reshape(-1, 2, 2)


def main(epochs=40):
    seed_all(1)
    x, p, _ = load("train")
    load("test")
    val = np.arange(len(x)) % 8 == 0
    meta = {"kind": "landmarks", "arch": "resnet18", "outputs": 4, "input_size": SIZE,
            "points": ["optic_disc", "fovea"]}
    model = build_network(meta)
    print("train", int((~val).sum()), "val", int(val.sum()), "ImageNet start", load_local_imagenet(model, "resnet18"), flush=True)
    model = model.to(DEVICE)
    torch.nn.init.constant_(model.get_classifier().bias, 0.5)
    ema = Ema(model, 0.99)
    dl = DataLoader(Points(x[~val], p[~val]), 24, shuffle=True, num_workers=3, persistent_workers=True,
                    worker_init_fn=seed_worker, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), 5e-4, weight_decay=0.01)
    sched = cosine(opt, epochs * len(dl), 50)
    best = 9
    for ep in range(epochs):
        wait_for_power()
        model.train()
        t0 = time.time()
        for xb, yb in dl:
            loss = F.smooth_l1_loss(model(normalise(xb)), yb.to(DEVICE), beta=0.02)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update(model)
        err = np.linalg.norm(predict(ema.model, x[val]) - p[val], axis=2).mean(0)
        if ep % 5 == 4:
            print(f"{ep+1:02d} val error (fraction of retina width) disc {err[0]:.4f} fovea {err[1]:.4f} {time.time()-t0:.0f}s", flush=True)
        if err.sum() < best:
            best = err.sum()
            meta["training"] = {"data": "IDRiD part C, official training set", "best_epoch": ep + 1,
                                "val_error": {"optic_disc": float(err[0]), "fovea": float(err[1])}}
            save_package("landmarks", ema.model, meta)


if __name__ == "__main__":
    main()
