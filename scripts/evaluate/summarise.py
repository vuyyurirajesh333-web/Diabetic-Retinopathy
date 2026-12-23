"""Join the per-photo rows and write the honest score sheet used by the website and the report."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

import numpy as np
import pandas as pd

from metrics import grading_report, wilson

OUT = ROOT / "outputs/evaluation"


def summarise(name: str) -> dict:
    parts = sorted(OUT.glob(f"{name}_part*of*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates("image_id").reset_index(drop=True)
    df.to_csv(OUT / f"{name}_predictions.csv", index=False)
    meta = json.loads((ROOT / "models/dr_grader.json").read_text())
    if name.startswith("old"):  # the first version used a limit of 0.5
        meta = {"referable_threshold": 0.5, "version": "original model (grading_fusion)"}
    graded = df[df.grade.notna()]
    ref = df.truth >= 2
    rep = grading_report(graded.truth, graded.grade, graded.p_referable, meta["referable_threshold"], graded.p_severe)
    # The decision is what a patient would experience, so count it separately, over all photos.
    safe = df.decision != "ROUTINE FOLLOW-UP"
    rep["workflow"] = {
        "decisions": df.decision.value_counts().to_dict(),
        "decision_by_true_grade": pd.crosstab(df.truth, df.decision).to_dict("index"),
        "referable_not_sent_home": wilson(int((ref & safe).sum()), int(ref.sum())),
        "severe_not_sent_home": wilson(int(((df.truth >= 3) & safe).sum()), int((df.truth >= 3).sum())),
        "severe_referred": wilson(int(((df.truth >= 3) & df.decision.str.startswith("REFER")).sum()), int((df.truth >= 3).sum())),
        "healthy_or_mild_routine": wilson(int((~ref & ~safe).sum()), int((~ref).sum())),
        "missed_referable_ids": df[ref & ~safe].image_id.astype(str).tolist(),
    }
    rep["not_graded"] = int(df.grade.isna().sum())
    rep.update(set=name, model_version=meta["version"], measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (OUT / f"{name}_metrics.json").write_text(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test")
    r = summarise(ap.parse_args().set)
    f = lambda w: "none" if w['point'] is None else f"{w['point']:.3f} [{w['lower']:.3f}-{w['upper']:.3f}] ({w['count']}/{w['of']})"
    print("n", r["n"], "not graded", r["not_graded"], "| kappa %.3f" % r["quadratic_kappa"]["point"], np.round(r["quadratic_kappa"]["ci95"], 3),
          "| AUC %.3f" % r["referable_auc"]["point"], np.round(r["referable_auc"]["ci95"], 3), "| ECE %.3f" % r["calibration_referable"]["ece"])
    for k in ("accuracy", "sensitivity", "specificity", "ppv", "npv"):
        print(f"{k:12s}", f(r[k]))
    print("recall by grade", {g: f(w) for g, w in r["recall_by_grade"].items()})
    print(np.array(r["confusion_matrix"]))
    for k in ("referable_not_sent_home", "severe_not_sent_home", "severe_referred", "healthy_or_mild_routine"):
        print(k, f(r["workflow"][k]))
    print(r["workflow"]["decisions"])
