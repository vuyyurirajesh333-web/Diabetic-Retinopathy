"""How often does the "unlike the training photos" check notice a strange picture?"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
import cv2
import pandas as pd

from src.core.grading_ops import compute_ood

df = pd.read_csv(ROOT / "data/processed/aptos_splits.csv")
ids = df[df.split == "test"].id_code.sample(80, random_state=2)
aptos = [cv2.imread(str(ROOT / f"data/processed/aptos_640/{i}.jpg")) for i in ids]
idrid = [cv2.imread(str(p)) for p in sorted((ROOT / "data/raw/idrid/A. Segmentation/A. Segmentation/1. Original Images").rglob("*.jpg"))[:80]]
false_colour = [cv2.applyColorMap(255 - a[..., 1], cv2.COLORMAP_JET) for a in aptos]
sets = {"normal test photos": aptos, "photos from another camera (IDRiD)": idrid,
        "colours swapped (red and blue)": [a[..., ::-1].copy() for a in aptos], "false-colour pictures": false_colour}
out = {}
for name, pictures in sets.items():
    levels = pd.Series([compute_ood(p)["level"] for p in pictures])
    out[name] = {"photos": len(pictures), "noticed": float((levels == "HIGH").mean()), "slightly_unusual": float((levels == "MEDIUM").mean())}
(ROOT / "outputs/evaluation/unusual.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
