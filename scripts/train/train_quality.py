"""Train the photo-quality check.

The old model learned from labels made by a simple formula, not by people. No
human quality labels ship with this project, so this version learns from
photographs that were damaged on purpose (blur, dark, glare, haze, shadow, cut
off) with a known severity. It answers: is this photo too poor to grade?
"""
from __future__ import annotations

import random
import time

from common import DEVICE, ROOT, Ema, color_jitter, cosine, normalise, random_affine, seed_all, seed_worker, to_tensor, wait_for_power

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from degrade import degrade
from src.models.packages import build_network, load_local_imagenet, save_package

SIZE = 320


class Photos(Dataset):
    def __init__(self, ids, train):
        self.ids, self.train = ids, train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        if not self.train:
            random.seed(i)
            np.random.seed(i)
        img = cv2.imread(str(ROOT / f"data/processed/aptos_640/{self.ids[i]}.jpg"))
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if self.train:
            img, _, _ = random_affine(img, SIZE, scale=(0.95, 1.05), shift=0.02)
            img = color_jitter(img, 0.15)
        y = 0.0
        if random.random() < 0.65:
            img, _, s = degrade(img)
            y = float(np.clip((s - 0.35) / 0.3, 0, 1))
        return to_tensor(img), y


def main(epochs=8):
    seed_all(1)
    df = pd.read_csv(ROOT / "data/processed/aptos_splits.csv")
    kw = dict(num_workers=4, persistent_workers=True, worker_init_fn=seed_worker)
    tl = DataLoader(Photos(df[df.split == "train"].id_code.tolist(), True), 48, shuffle=True, drop_last=True, **kw)
    vl = DataLoader(Photos(df[df.split == "val"].id_code.tolist(), False), 64, num_workers=2)
    meta = {"kind": "quality", "arch": "resnet18", "outputs": 1, "input_size": SIZE}
    model = build_network(meta)
    print("ImageNet start", load_local_imagenet(model, "resnet18"), flush=True)
    model = model.to(DEVICE)
    ema = Ema(model, 0.99)
    opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.01)
    sched = cosine(opt, epochs * len(tl), 50)
    best = 0
    for ep in range(epochs):
        wait_for_power()
        model.train()
        t0 = time.time()
        for x, y in tl:
            loss = F.binary_cross_entropy_with_logits(model(normalise(x))[:, 0], y.float().to(DEVICE))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update(model)
        with torch.no_grad():
            r = [(ema.model(normalise(x))[:, 0].cpu(), y) for x, y in vl]
        z, y = (torch.cat([a[k] for a in r]).numpy() for k in (0, 1))
        keep = (y <= 0) | (y >= 1)
        auc = roc_auc_score(y[keep] > 0.5, z[keep])
        print(f"{ep+1} val AUC (clearly bad vs fine) {auc:.4f} {time.time()-t0:.0f}s", flush=True)
        if auc > best:
            best = auc
            meta["training"] = {"data": "APTOS train split with artificial damage", "best_epoch": ep + 1, "val_auc": float(auc)}
            save_package("quality_check", ema.model, meta)


if __name__ == "__main__":
    main()
