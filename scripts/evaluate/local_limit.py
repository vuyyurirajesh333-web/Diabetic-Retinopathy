"""What if a new clinic first set its own referral limit on its own graded photos?

Splits the Messidor-2 patients in two halves, sets the limit on one half (to find 90% of
referable eyes) and measures it on the other half. Repeated 200 times. The website does not
use this limit; it shows what local set-up could and could not repair.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "outputs/evaluation/messidor_predictions.csv")
pairs = pd.read_csv(ROOT / "data/raw/messidor/messidor-2.csv", sep=";")
pairs.columns = [c.strip() for c in pairs.columns]
stem = lambda v: str(v).strip().rsplit(".", 1)[0].lower()
patient = {stem(v): i for i, row in enumerate(pairs.itertuples(index=False)) for v in row}
group = np.array([patient.get(stem(i), -1 - n) for n, i in enumerate(df.image_id)])
print("photos matched to a patient", int((group >= 0).sum()), "of", len(df))
ref, p, ids = (df.truth >= 2).to_numpy(), df.p_referable.to_numpy(), np.unique(group)
rng, rows = np.random.default_rng(0), []
for _ in range(200):
    first = np.isin(group, rng.choice(ids, len(ids) // 2, replace=False))
    limit = np.quantile(p[first & ref], 0.10)
    called = p >= limit
    rows.append((limit, called[~first & ref].mean(), (~called)[~first & ~ref].mean()))
r = np.array(rows)
out = {"target_sensitivity": 0.9, "repeats": 200, **{k: {"mean": float(r[:, i].mean()), "range95": np.percentile(r[:, i], [2.5, 97.5]).tolist()}
                                                      for i, k in enumerate(("limit", "sensitivity", "specificity"))}}
(ROOT / "outputs/evaluation/messidor_local_limit.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
