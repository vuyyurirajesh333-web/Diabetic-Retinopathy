"""Crop many photos to the square retina picture that training uses.

    python scripts/data/crop_photos.py --photos FOLDER --labels labels.csv --id-column image --grade-column level --out FOLDER --list extra.csv
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import pandas as pd

from src.core.fundus_preprocess import square_retina


def work(job):
    source, target = job
    if Path(target).exists():
        return True
    img = cv2.imread(source)
    if img is None:
        return False
    square, crop = square_retina(img, 640)
    if crop.side < 200:
        return False
    return cv2.imwrite(target, square, [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--id-column", default="id_code")
    ap.add_argument("--grade-column", default="diagnosis")
    ap.add_argument("--out", required=True)
    ap.add_argument("--list")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.labels)
    files = {p.stem: str(p) for p in Path(a.photos).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    df = df[df[a.id_column].astype(str).isin(files)]
    ids = df[a.id_column].astype(str).tolist()
    jobs = [(files[i], str(out / f"{i}.jpg")) for i in ids]
    with ProcessPoolExecutor(a.workers or None) as pool:
        good = list(pool.map(work, jobs, chunksize=16))
    print(f"{sum(good)} of {len(jobs)} photos ready in {out}")
    if a.list:
        pd.DataFrame({"path": [j[1] for j in jobs], "diagnosis": df[a.grade_column].astype(int).tolist()})[good].to_csv(a.list, index=False)


if __name__ == "__main__":
    main()
