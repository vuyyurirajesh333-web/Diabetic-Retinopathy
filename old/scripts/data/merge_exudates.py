
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import cv2
import numpy as np
import os

src_dir = Path("data/raw/idrid/lesion_masks/exudates")
dst_dir = Path("data/raw/idrid/lesion_masks/exudates_merged")
dst_dir.mkdir(parents=True, exist_ok=True)

# Expected image dimensions (height, width) of IDRiD
H, W = 2848, 4288

# Collect unique base names from files like IDRiD_01_EX.tif, IDRiD_01_SE.tif
base_names = set()
for f in src_dir.glob("*.tif"):
    name = f.stem  # e.g., IDRiD_01_EX or IDRiD_01_SE
    parts = name.split('_')
    # assume format: IDRiD_XX_TYPE
    if len(parts) >= 3:
        base_names.add(parts[1])  # e.g., '01'

for base in sorted(base_names):
    hard_path = src_dir / f"IDRiD_{base}_EX.tif"
    soft_path = src_dir / f"IDRiD_{base}_SE.tif"

    hard = cv2.imread(str(hard_path), cv2.IMREAD_GRAYSCALE) if hard_path.exists() else np.zeros((H, W), dtype=np.uint8)
    soft = cv2.imread(str(soft_path), cv2.IMREAD_GRAYSCALE) if soft_path.exists() else np.zeros((H, W), dtype=np.uint8)

    # Resize if not matching expected size
    if hard.shape != (H, W):
        hard = cv2.resize(hard, (W, H), interpolation=cv2.INTER_NEAREST)
    if soft.shape != (H, W):
        soft = cv2.resize(soft, (W, H), interpolation=cv2.INTER_NEAREST)

    merged = cv2.bitwise_or(hard, soft)
    out_path = dst_dir / f"IDRiD_{base}_EX.tif"
    cv2.imwrite(str(out_path), merged)

print(f"Merged exudate masks saved to {dst_dir}")