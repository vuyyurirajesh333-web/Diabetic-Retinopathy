"""Metrics used everywhere in the project, with bootstrap 95% ranges."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score


def wilson(k: int, n: int) -> dict:
    if n == 0:
        return {"point": None, "lower": None, "upper": None, "count": 0, "of": 0}
    z, p = 1.959964, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"point": p, "lower": float(mid - half), "upper": float(mid + half), "count": int(k), "of": int(n)}


def calibration_error(prob, truth, bins=10) -> dict:
    prob, truth = np.asarray(prob, float), np.asarray(truth, float)
    which = np.minimum((prob * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            table.append({"predicted": float(prob[m].mean()), "observed": float(truth[m].mean()), "n": int(m.sum())})
            ece += m.mean() * abs(prob[m].mean() - truth[m].mean())
    return {"ece": float(ece), "brier": float(np.mean((prob - truth) ** 2)), "bins": table}


def grading_report(y, grade, p_ref, threshold, p_vt=None, n_boot=1000) -> dict:
    y, grade, p_ref = np.asarray(y, int), np.asarray(grade, int), np.asarray(p_ref, float)
    ref, called = y >= 2, (p_ref >= threshold) | (grade >= 2)
    rng = np.random.default_rng(0)
    kappas, aucs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        kappas.append(cohen_kappa_score(y[i], grade[i], weights="quadratic"))
        aucs.append(roc_auc_score(ref[i], p_ref[i]) if 0 < ref[i].sum() < len(i) else np.nan)
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    out = {
        "n": int(len(y)),
        "accuracy": wilson(int((y == grade).sum()), len(y)),
        "quadratic_kappa": {"point": float(cohen_kappa_score(y, grade, weights="quadratic")), "ci95": ci(kappas)},
        "referable_auc": {"point": float(roc_auc_score(ref, p_ref)), "ci95": ci(aucs)},
        "referable_threshold": float(threshold),
        "sensitivity": wilson(int((called & ref).sum()), int(ref.sum())),
        "specificity": wilson(int((~called & ~ref).sum()), int((~ref).sum())),
        "ppv": wilson(int((called & ref).sum()), int(called.sum())),
        "npv": wilson(int((~called & ~ref).sum()), int((~called).sum())),
        "recall_by_grade": {str(g): wilson(int(((y == g) & (grade == g)).sum()), int((y == g).sum())) for g in range(5)},
        "called_referable_by_true_grade": {str(g): wilson(int(((y == g) & called).sum()), int((y == g).sum())) for g in range(5)},
        "confusion_matrix": confusion_matrix(y, grade, labels=range(5)).tolist(),
        "calibration_referable": calibration_error(p_ref, ref),
    }
    if p_vt is not None and (y >= 3).any():
        out["severe_auc"] = float(roc_auc_score(y >= 3, p_vt))
    return out
