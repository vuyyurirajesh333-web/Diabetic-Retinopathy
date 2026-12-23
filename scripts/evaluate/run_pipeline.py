"""Run the full website pipeline on a set of photos and save one row per photo.

--set test       clean APTOS test photos (never used for training or tuning)
--set val        validation photos (used to set limits)
--set messidor   Messidor-2, once data/raw/messidor/messidor_data.csv is present
--shard 0/2      do half of the work, so two copies can run side by side
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

import cv2
import pandas as pd

LESIONS = ("microaneurysms", "hemorrhages", "hard_exudates", "soft_exudates")


def photo_list(name: str) -> pd.DataFrame:
    """Columns: image_id, path, truth."""
    if name in ("test", "val", "train"):
        df = pd.read_csv(ROOT / "data/processed/aptos_splits.csv")
        df = df[df.split == name]
        return pd.DataFrame({"image_id": df.id_code, "truth": df.diagnosis,
                             "path": [str(ROOT / f"data/raw/aptos/{i}.png") for i in df.id_code]})
    if name == "messidor":
        folder = ROOT / "data/raw/messidor"
        labels = folder / "messidor_data.csv"
        if not labels.exists():
            raise SystemExit("Missing data/raw/messidor/messidor_data.csv. See docs/RETRAINING_AND_DATA.md, part 1.")
        df = pd.read_csv(labels)
        df = df[(df.adjudicated_gradable == 1) & df.adjudicated_dr_grade.notna()]
        files = {p.stem.lower(): p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg")}
        df["path"] = [str(files.get(Path(str(i)).stem.lower(), "")) for i in df.image_id]
        print("graded rows", len(df), "| photos found", int((df.path != "").sum()))
        df = df[df.path != ""]
        return pd.DataFrame({"image_id": df.image_id, "truth": df.adjudicated_dr_grade.astype(int), "path": df.path,
                             "dme": df.adjudicated_dme})
    raise SystemExit(f"Unknown set {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    from src.core.pipeline import run_screening

    rows, t0 = [], time.time()
    for r in photo_list(a.set).iloc[k::n].to_dict("records"):
        res = run_screening(img_bgr=cv2.imread(r["path"]), include_gradcam=False)
        g, les = res["grading"], res["lesions"]
        row = {**{c: r[c] for c in r if c != "path"}, "grade": g["grade"], "p_any": g["p_any_dr"],
               "p_referable": g["p_referable"], "p_severe": g["p_vt"], "decision": res["decision"], "urgency": res["urgency"],
               "quality": res["quality"]["overall"], "quality_label": res["quality"]["label"], "ood": res["ood"]["level"],
               "uncertainty": res["uncertainty"]["uncertainty_level"], "near_fovea": res["macula"].get("exudates_near_fovea"),
               "area_near_fovea": res["macula"].get("area_near_fovea", 0.0),
               "lesion_conflict": res["lesion_conflict"], "vessel_density": res["anatomy"]["vessel_density"]}
        row.update({c: les.get(c) for c in LESIONS})
        rows.append(row)
    out = ROOT / f"outputs/evaluation/{a.set}_part{k}of{n}.csv"
    # Results of an earlier run that was split differently must not be mixed in.
    for stale in out.parent.glob(f"{a.set}_part*of*.csv"):
        if not stale.stem.endswith(f"of{n}"):
            stale.unlink(missing_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{out.name}: {len(rows)} photos, {(time.time()-t0)/max(len(rows),1):.2f}s each")


if __name__ == "__main__":
    main()
