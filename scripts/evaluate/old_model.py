"""Score the ORIGINAL grading model on the same photos as the new one, for a fair before/after.

    python scripts/evaluate/old_model.py 0/2            APTOS test photos
    python scripts/evaluate/old_model.py 0/2 messidor   Messidor-2

Uses the original pipeline code from the backup folder, unchanged.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT.parent / "_backup_before_audit_20261223"
sys.path[:0] = [str(OLD), str(Path(__file__).resolve().parent)]
os.chdir(OLD)
import cv2
import pandas as pd

from src.core.model_registry import configure_registry
from src.core.runtime_config import load_config

cfg = load_config()
old_weights = ROOT / "models/old" if (ROOT / "models/old").exists() else ROOT / "models"
cfg["paths"]["models_dir"] = str(old_weights)
cfg["grading"]["checkpoint"] = str(old_weights / "grading_fusion.pth")
configure_registry(cfg)
from src.core.pipeline import run_screening

k, n = map(int, sys.argv[1].split("/"))
name = sys.argv[2] if len(sys.argv) > 2 else "test"
from run_pipeline import photo_list

rows = []
for r in photo_list(name).iloc[k::n].itertuples():
    res = run_screening(img_bgr=cv2.imread(r.path), include_gradcam=False)
    g = res["grading"]
    rows.append(dict(image_id=r.image_id, truth=r.truth, grade=g["grade"], p_referable=g["p_referable"], p_severe=g["p_vt"],
                     decision=res["decision"], quality=res["quality"]["overall"], lesions=res["lesions"]["total_lesions"]))
pd.DataFrame(rows).to_csv(ROOT / f"outputs/evaluation/{'old' if name == 'test' else 'old_' + name}_part{k}of{n}.csv", index=False)
print(len(rows))
