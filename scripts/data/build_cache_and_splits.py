"""Crop APTOS once, find duplicate photographs, and write leak-free splits.

Output:
  data/processed/aptos_640/<id>.jpg      retina crops used for training
  data/processed/aptos_splits.csv        id_code, diagnosis, group, split, label_conflict

The test set is the project's old 550-image hold-out with repeated photographs
removed. Any other image that is a copy of a test image is dropped from training.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.core.fundus_preprocess import square_retina

RAW = ROOT / "data/raw/aptos"
OUT = ROOT / "data/processed/aptos_640"
DUPLICATE_SIMILARITY = 0.80


def work(id_code: str):
    cv2.setNumThreads(1)
    dst = OUT / f"{id_code}.jpg"
    if dst.exists():
        square = cv2.imread(str(dst))
    else:
        square, _ = square_retina(cv2.imread(str(RAW / f"{id_code}.png")), 640)
        cv2.imwrite(str(dst), square, [cv2.IMWRITE_JPEG_QUALITY, 95])
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    # Keep fine vessel detail only: two different healthy eyes look alike when
    # blurred, but their vessels do not line up.
    tiny = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    tiny = cv2.GaussianBlur(tiny, (0, 0), 0.8) - cv2.GaussianBlur(tiny, (0, 0), 3)
    # The bright edge of the retina is shared by all photos; clip it out.
    limit = 3 * np.median(np.abs(tiny)) + 1e-6
    tiny = np.clip(tiny, -limit, limit)
    yy, xx = np.mgrid[:128, :128] - 63.5
    tiny[(xx**2 + yy**2) > 52**2] = 0
    vec = tiny.ravel() / (np.linalg.norm(tiny) + 1e-6)
    return id_code, vec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW / "train.csv")
    with Pool(8) as pool:
        vecs = dict(pool.imap_unordered(work, df.id_code, chunksize=16))
    mat = np.stack([vecs[i] for i in df.id_code])
    sim = mat @ mat.T
    np.fill_diagonal(sim, 0)
    print("nearest-neighbour similarity percentiles", np.percentile(sim.max(1), [50, 80, 90, 93, 95, 99]).round(3))
    print("pairs above threshold", {t: int((np.triu(sim) > t).sum()) for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.97)})

    parent = list(range(len(df)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(*np.where(np.triu(sim) > DUPLICATE_SIMILARITY)):
        parent[root(a)] = root(b)
    df["group"] = [root(i) for i in range(len(df))]
    df["label_conflict"] = df.groupby("group").diagnosis.transform("nunique") > 1
    size = df.groupby("group").id_code.transform("size")
    np.savez(ROOT / "data/processed/aptos_similar_pairs.npz", pairs=np.argwhere(np.triu(sim) > 0.45),
             score=np.triu(sim)[np.triu(sim) > 0.45])
    print("images in duplicate groups", int((size > 1).sum()), "groups", df[size > 1].group.nunique(),
          "groups with conflicting labels", df[df.label_conflict].group.nunique())

    holdout = set(pd.read_csv(ROOT / "outputs/locked_holdout.csv").id_code)
    in_test = df.id_code.isin(holdout)
    test_groups = set(df[in_test].group)
    df["split"] = "train"
    df.loc[df.group.isin(test_groups), "split"] = "dropped_copy_of_test"
    df.loc[in_test, "split"] = "test"
    df.loc[in_test & df[in_test].duplicated("group").reindex(df.index, fill_value=False), "split"] = "dropped_copy_of_test"
    # A test photo whose copies carry different grades has no trustworthy label.
    df.loc[(df.split == "test") & df.label_conflict, "split"] = "dropped_conflicting_label"
    df.loc[(df.split == "train") & df.label_conflict, "split"] = "dropped_conflicting_label"

    pool_idx = df.index[df.split == "train"]
    folds = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=7)
    _, val = next(folds.split(pool_idx, df.loc[pool_idx, "diagnosis"], df.loc[pool_idx, "group"]))
    df.loc[pool_idx[val], "split"] = "val"
    df.to_csv(ROOT / "data/processed/aptos_splits.csv", index=False)
    print(pd.crosstab(df.split, df.diagnosis))


if __name__ == "__main__":
    main()
