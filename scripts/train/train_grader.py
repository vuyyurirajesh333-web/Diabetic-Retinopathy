"""Train the DR grader (ordinal, five ICDR grades) without test leakage.

The network answers four yes/no questions: is the grade above 0, 1, 2, 3? The
second answer is the probability of referable DR. Grades come from the same
four numbers, so the grade and the referral probability cannot disagree badly.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from common import DEVICE, ROOT, Ema, color_jitter, cosine, normalise, random_affine, seed_all, seed_worker, to_tensor, wait_for_power

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.models.packages import build_network, load_local_imagenet, save_package

CACHE = ROOT / "data/processed/aptos_640"


class Eyes(Dataset):
    def __init__(self, df, size, train):
        self.ids, self.y, self.size, self.train = df.id_code.tolist(), df.diagnosis.tolist(), size, train
        # An optional "path" column points at photos kept outside the APTOS cache.
        paths = df["path"].tolist() if "path" in df else [None] * len(df)
        self.files = [p if isinstance(p, str) else str(CACHE / f"{i}.jpg") for i, p in zip(self.ids, paths)]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = cv2.imread(self.files[i])
        if self.train:
            img, _, _ = random_affine(img, self.size)
            img = color_jitter(img)
        else:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return to_tensor(img), self.y[i]


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        x = normalise(x)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            z = (model(x) + model(x.flip(-1))) / 2
        out.append(z.float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def grade_of(logits):
    """Count of 'above' answers with probability over one half, kept in order."""
    return (np.minimum.accumulate(logits, 1) > 0).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet34")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="dr_grader")
    ap.add_argument("--extra", help="CSV with path and diagnosis columns: more training photos, already cropped to a square")
    ap.add_argument("--start-from", help="name of a model package to continue from, instead of ImageNet")
    ap.add_argument("--download-weights", action="store_true", help="fetch ImageNet weights from the internet if needed")
    a = ap.parse_args()
    seed_all(a.seed)
    df = pd.read_csv(ROOT / "data/processed/aptos_splits.csv")
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if a.extra:
        more = pd.read_csv(a.extra)
        tr = pd.concat([tr, more.assign(id_code=more.path)], ignore_index=True)
    kw = dict(num_workers=min(5, os.cpu_count() or 2), pin_memory=True, persistent_workers=True, worker_init_fn=seed_worker)
    # Rare grades are drawn more often, by the square root of their rarity.
    w = tr.diagnosis.map((1 / tr.diagnosis.value_counts()) ** 0.5).to_numpy()
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w), len(tr))
    tl = DataLoader(Eyes(tr, a.size, True), a.batch, sampler=sampler, drop_last=True, **kw)
    vl = DataLoader(Eyes(va, a.size, False), 32, **{**kw, "num_workers": 2})
    meta = {"kind": "ordinal_grader", "arch": a.arch, "outputs": 4, "input_size": a.size, "drop_rate": 0.3}
    model = build_network(meta)
    if a.start_from:
        model.load_state_dict(torch.load(ROOT / f"models/{a.start_from}.pth", map_location="cpu", weights_only=True))
        start = a.start_from
    else:
        start = "ImageNet" if load_local_imagenet(model, a.arch) else None
        if start is None and a.download_weights:
            model, start = build_network(meta, pretrained=True), "ImageNet"
    print("Start:", start or "random weights", "| train", len(tr), "val", len(va), DEVICE, flush=True)
    model = model.to(DEVICE)
    ema = Ema(model)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.02)
    sched = cosine(opt, a.epochs * len(tl), 300)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    levels = torch.arange(4, device=DEVICE)
    best, log = -1, []
    for ep in range(a.epochs):
        wait_for_power()
        model.train()
        t0, total = time.time(), 0.0
        for x, y in tl:
            x = normalise(x)
            target = (y.to(DEVICE)[:, None] > levels).float() * 0.96 + 0.02
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(x), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            total += loss.item()
        z, y = predict(ema.model, vl)
        k = cohen_kappa_score(y, grade_of(z), weights="quadratic")
        auc = roc_auc_score(y >= 2, z[:, 1])
        log.append({"epoch": ep + 1, "loss": total / len(tl), "val_qwk": float(k), "val_auc_referable": float(auc)})
        print(f"{ep+1:02d} loss {total/len(tl):.4f} val_qwk {k:.4f} val_auc_ref {auc:.4f} {time.time()-t0:.0f}s", flush=True)
        if k + auc > best:
            best = k + auc
            save_package(a.name, ema.model, {**meta, "training": {
                "data": "APTOS 2019 (train split of data/processed/aptos_splits.csv)" + (f" plus {len(more)} extra photos" if a.extra else ""),
                "start": start, "seed": a.seed,
                "epochs": a.epochs, "best_epoch": ep + 1, "val_qwk": float(k), "val_auc_referable": float(auc)}})
    (ROOT / f"outputs/training_{a.name}.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
