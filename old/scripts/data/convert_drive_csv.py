
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import os
import pandas as pd
import numpy as np
from PIL import Image

csv_train_dir = 'data/raw/drive/archive/DRIVE_Modified/Modified_dataset_train'
csv_test_dir  = 'data/raw/drive/archive/DRIVE_Modified/Modified_dataset_test'
out_train_img  = 'data/raw/drive/training/images'
out_train_mask = 'data/raw/drive/training/masks'
out_test_img   = 'data/raw/drive/test/images'
out_test_mask  = 'data/raw/drive/test/masks'

def infer_dimensions(n_pixels):
    best_h, best_w = 1, n_pixels
    best_diff = 1e9
    for h in range(1, int(np.sqrt(n_pixels)) + 1):
        if n_pixels % h == 0:
            w = n_pixels // h
            diff = abs(h/w - 1)
            if diff < best_diff:
                best_diff = diff
                best_h, best_w = h, w
    return best_h, best_w

def convert(csv_path, out_img, out_mask):
    df = pd.read_csv(csv_path, index_col=0)
    img_flat = df['G'].values.astype(np.uint8)
    mask_flat = df['truth labels'].values.astype(np.uint8)
    h, w = infer_dimensions(len(img_flat))
    img = img_flat.reshape(h, w)
    mask = (mask_flat.reshape(h, w) > 0).astype(np.uint8) * 255
    Image.fromarray(img).save(out_img)
    Image.fromarray(mask).save(out_mask)

for fname in os.listdir(csv_train_dir):
    if fname.endswith('.csv'):
        base = fname[:-4]
        convert(os.path.join(csv_train_dir, fname),
                os.path.join(out_train_img, base+'.png'),
                os.path.join(out_train_mask, base+'.png'))

for fname in os.listdir(csv_test_dir):
    if fname.endswith('.csv'):
        base = fname[:-4]
        convert(os.path.join(csv_test_dir, fname),
                os.path.join(out_test_img, base+'.png'),
                os.path.join(out_test_mask, base+'.png'))

print("Conversion complete.")