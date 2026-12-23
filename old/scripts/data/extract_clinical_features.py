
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
import cv2
import numpy as np
from tqdm import tqdm


from src.quality.utils import load_image, resize_image
from src.lesions.lesion_analysis import analyze_lesions
from src.segmentation.vessel_segmentation import segment_vessels
from src.segmentation.optic_disc import locate_optic_disc
from src.segmentation.fovea import locate_fovea

def extract_features_for_image(img_bgr):
    """Extract clinical features from an image."""
    # Resize for faster processing (optional)
    img_small = resize_image(img_bgr, max_width=512)

    # Lesion counts
    lesions = analyze_lesions(img_small)
    ma_total = lesions.microaneurysms.total
    he_total = lesions.hemorrhages.total
    ex_total = lesions.exudates.total
    nv_total = lesions.neovascularization.total
    total_lesions = lesions.total_lesions
    density = lesions.density_per_million

    # Vessel density
    vessel_mask = segment_vessels(img_small)
    vessel_density = np.sum(vessel_mask > 0) / vessel_mask.size

    # Optic disc size (diameter as fraction of image)
    disc = locate_optic_disc(img_small)
    if disc:
        disc_center, disc_radius = (disc[0], disc[1]), disc[2]
        disc_diameter = 2 * disc_radius / max(img_small.shape[:2])
    else:
        disc_diameter = 0.0

    # Fovea distance from disc (not used for grading, but can be included)
    fovea = locate_fovea(img_small, disc_center, disc_radius) if disc else None

    return {
        "ma_count": ma_total,
        "he_count": he_total,
        "ex_count": ex_total,
        "nv_count": nv_total,
        "total_lesions": total_lesions,
        "lesion_density": density,
        "vessel_density": vessel_density,
        "disc_diameter": disc_diameter
    }

def main():
    raw_dir = Path("data/raw/aptos")
    labels_df = pd.read_csv(raw_dir / "train.csv")
    output_csv = Path("data/processed/aptos/clinical_features.csv")
    os.makedirs(output_csv.parent, exist_ok=True)

    features_list = []
    for idx, row in tqdm(labels_df.iterrows(), total=len(labels_df)):
        img_path = raw_dir / f"{row['id_code']}.png"
        if not img_path.exists():
            continue
        img = load_image(str(img_path))
        feats = extract_features_for_image(img)
        feats["id_code"] = row["id_code"]
        feats["diagnosis"] = row["diagnosis"]
        features_list.append(feats)

    features_df = pd.DataFrame(features_list)
    features_df.to_csv(output_csv, index=False)
    print(f"Saved clinical features to {output_csv}, total rows: {len(features_df)}")

if __name__ == "__main__":
    main()