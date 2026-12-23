"""Does each part earn its place? Fit on validation photos, score on test photos.

Compares: lesion counts alone, the photo grader alone, and both together. Also scores
the grader by photo size, the only subgroup information that exists in APTOS.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import wilson

OUT = ROOT / "outputs/evaluation"
LES = ["microaneurysms", "hemorrhages", "hard_exudates", "soft_exudates"]


def table(name):
    df = pd.concat([pd.read_csv(p) for p in OUT.glob(f"{name}_part*of*.csv")])
    df = df[df.grade.notna()].reset_index(drop=True)
    logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    photo = np.stack([logit(df[c]) for c in ("p_any", "p_referable", "p_severe")], 1)
    lesion = np.log1p(df[LES].fillna(0).to_numpy(float))
    return df, {"lesion counts only": lesion, "photo grader only": photo, "both together": np.hstack([photo, lesion])}


def main():
    val, xv = table("val")
    test, xt = table("test")
    rng = np.random.default_rng(0)
    out, scores = {"fitted_on": len(val), "tested_on": len(test), "variants": {}}, {}
    ref = (test.truth >= 2).to_numpy()
    for name in xv:
        cum = np.stack([make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(xv[name], val.truth > k)
                        .predict_proba(xt[name])[:, 1] for k in range(4)], 1)
        cum = np.minimum.accumulate(cum, 1)
        scores[name] = cum[:, 1]
        out["variants"][name] = {"kappa": float(cohen_kappa_score(test.truth, (cum > 0.5).sum(1), weights="quadratic")),
                                 "referable_auc": float(roc_auc_score(ref, cum[:, 1]))}
    diff = []
    for _ in range(1000):
        i = rng.integers(0, len(test), len(test))
        diff.append(roc_auc_score(ref[i], scores["both together"][i]) - roc_auc_score(ref[i], scores["photo grader only"][i]))
    out["auc_gain_from_lesion_counts"] = {"mean": float(np.mean(diff)), "ci95": np.percentile(diff, [2.5, 97.5]).tolist()}

    sizes = [max(Image.open(ROOT / f"data/raw/aptos/{i}.png").size) for i in test.image_id]
    group = pd.cut(sizes, [0, 1500, 2500, 10000], labels=["small photos (to 1500 px)", "medium photos (to 2500 px)", "large photos"])
    called = (test.decision != "ROUTINE FOLLOW-UP").to_numpy()
    grade_called = ((test.grade >= 2) | (test.p_referable >= json.loads((ROOT / "models/dr_grader.json").read_text())["referable_threshold"])).to_numpy()
    out["by_photo_size"] = {}
    for g in group.categories:
        m = np.asarray(group == g)
        if m.sum():
            out["by_photo_size"][g] = {"photos": int(m.sum()), "referable": int((ref & m).sum()),
                                       "referable_auc": float(roc_auc_score(ref[m], test.p_referable[m])), "sensitivity": wilson(int((grade_called & ref & m).sum()), int((ref & m).sum())),
                                       "specificity": wilson(int((~grade_called & ~ref & m).sum()), int((~ref & m).sum()))}
    # In APTOS small photos are nearly all healthy, so size alone already predicts disease a little.
    out["auc_from_photo_size_alone"] = float(roc_auc_score(ref, sizes))
    out["subgroup_note"] = "APTOS has no age, sex, ethnicity or camera information, so fairness between groups of people was not tested."
    (OUT / "ablation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
