"""Honest fairness / subgroup reporting — no invented demographic metrics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS_PATH = PROJECT_ROOT / "outputs" / "external_metrics.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "fairness_report.json"

_GRADE_STRATUM_NOTE = (
    "Per-class recall from the locked hold-out classification report is shown as a "
    "grade-stratum proxy only. It is not race, sex, age, or site fairness analysis."
)


def _grade_stratum_recall(classification_report: Dict[str, Any]) -> Dict[str, Optional[float]]:
    strata: Dict[str, Optional[float]] = {}
    for key in ("0", "1", "2", "3", "4"):
        entry = classification_report.get(key)
        if isinstance(entry, dict) and "recall" in entry:
            strata[f"grade_{key}"] = float(entry["recall"])
        else:
            strata[f"grade_{key}"] = None
    return strata


def compute_disparity(
    metrics_path: Optional[Path] = None,
) -> Dict[str, Any]:
    path = Path(metrics_path or DEFAULT_METRICS_PATH)
    warnings: List[str] = [
        "Demographic subgroups (race, sex, age bands, camera site) are not available — "
        "this repository does not ship verified demographics metadata for fairness analysis.",
        "Do not interpret grade-stratum recall as equity across protected classes.",
    ]

    if not path.is_file():
        return {
            "available": False,
            "subgroup_analysis": "unavailable",
            "demographics_present": False,
            "grade_stratum_proxy": {},
            "source_metrics": str(path),
            "warnings": warnings
            + [f"Metrics file not found ({path.name}); grade-stratum proxy cannot be computed."],
        }

    try:
        with path.open(encoding="utf-8") as fh:
            metrics = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "available": False,
            "subgroup_analysis": "unavailable",
            "demographics_present": False,
            "grade_stratum_proxy": {},
            "source_metrics": str(path),
            "warnings": warnings + [f"Could not read metrics: {exc}"],
        }

    report = metrics.get("classification_report") or {}
    grade_proxy = _grade_stratum_recall(report) if isinstance(report, dict) else {}

    return {
        "available": bool(grade_proxy),
        "subgroup_analysis": "unavailable",
        "demographics_present": False,
        "grade_stratum_proxy": {
            "description": _GRADE_STRATUM_NOTE,
            "per_class_recall": grade_proxy,
            "metadata": metrics.get("metadata") or {},
        },
        "source_metrics": str(path),
        "warnings": warnings,
    }


def write_fairness_report(
    report_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
) -> Path:
    out = Path(report_path or DEFAULT_REPORT_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = compute_disparity(metrics_path=metrics_path)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return out


def print_fairness_report() -> None:
    result = compute_disparity()
    write_fairness_report()
    print("\n" + "=" * 60)
    print("FAIRNESS / SUBGROUP EVALUATION")
    print("=" * 60)
    for warning in result["warnings"]:
        print(f"  {warning}")
    proxy = result.get("grade_stratum_proxy") or {}
    recalls = proxy.get("per_class_recall") or {}
    if recalls:
        print("\n  Grade-stratum proxy (per-class recall):")
        for label, value in sorted(recalls.items()):
            if value is None:
                print(f"    {label}: n/a")
            else:
                print(f"    {label}: {value:.3f}")
    print(f"\n  Wrote {DEFAULT_REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print("=" * 60)