"""How many marks does the lesion model put on healthy validation photos?

Stores the 98th percentile per lesion type in lesion_segmenter.json. A photo graded
"no retinopathy" with more marks than that is sent to a person. Run after
run_pipeline.py --set val, and before the test set.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LESIONS = ["microaneurysms", "hemorrhages", "hard_exudates", "soft_exudates"]

df = pd.concat([pd.read_csv(p) for p in (ROOT / "outputs/evaluation").glob("val_part*of*.csv")]).drop_duplicates("image_id")
healthy = df[(df.truth == 0) & df.grade.notna()]
path = ROOT / "models/lesion_segmenter.json"
meta = json.loads(path.read_text(encoding="utf-8"))
meta["healthy_limits"] = {k: int(healthy[k].quantile(0.98)) for k in LESIONS}
# The exudate rule may refer at most about 2 in 100 healthy eyes.
meta["macula_smallest_area"] = round(float(healthy.area_near_fovea.fillna(0).quantile(0.98)), 5)
meta["healthy_limits_from"] = f"{len(healthy)} healthy validation photos, 98th percentile"
path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(meta["healthy_limits"], "macula area", meta["macula_smallest_area"], "| median marks by grade", df.groupby("truth")[LESIONS].median().to_dict("index"))
