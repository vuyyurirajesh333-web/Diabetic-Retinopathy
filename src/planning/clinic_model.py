"""Simple planning numbers for a screening programme.

This is arithmetic on assumptions, not a measurement. Change the assumptions to match a real site.
Doctors only see photos that the tool refers, is unsure about, or cannot grade.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Assumptions:
    clinics: int = 10
    cameras_per_clinic: int = 1
    patients_per_camera_day: int = 30
    working_days: int = 280
    photos_reviewed_per_doctor_day: int = 100
    share_needing_a_person: float = 0.35
    camera_cost: float = 4000.0
    computer_cost: float = 800.0
    years_of_use: int = 5
    doctor_cost_per_year: float = 15000.0
    running_cost_per_clinic: float = 600.0


def plan(a: Assumptions, patients_per_year: int) -> Dict[str, float]:
    capacity = a.clinics * a.cameras_per_clinic * a.patients_per_camera_day * a.working_days
    seen = min(patients_per_year, capacity)
    reviews_per_day = seen * a.share_needing_a_person / a.working_days
    # Keep doctors at most 85% busy, so that queues stay short.
    doctors = max(1, int(-(-reviews_per_day // (a.photos_reviewed_per_doctor_day * 0.85))))
    all_doctors = max(1, int(-(-(seen / a.working_days) // (a.photos_reviewed_per_doctor_day * 0.85))))
    cost = (a.clinics * (a.cameras_per_clinic * a.camera_cost + a.computer_cost) / a.years_of_use
            + doctors * a.doctor_cost_per_year + a.clinics * a.running_cost_per_clinic)
    return {"capacity_per_year": capacity, "patients_seen": seen, "patients_not_reached": patients_per_year - seen,
            "reviews_per_day": round(reviews_per_day, 1), "doctors": doctors, "doctors_without_tool": all_doctors,
            "cost_per_year": round(cost), "cost_per_patient": round(cost / max(seen, 1), 2)}


def cheapest(patients_per_year: int, base: Assumptions = Assumptions()) -> Dict[str, object]:
    options: List[Dict[str, object]] = []
    for clinics in range(5, 31):
        for cameras in (1, 2, 3):
            a = replace(base, clinics=clinics, cameras_per_clinic=cameras)
            p = plan(a, patients_per_year)
            if p["patients_not_reached"] == 0:
                options.append({"clinics": clinics, "cameras_per_clinic": cameras, **p})
    return min(options, key=lambda o: o["cost_per_year"]) if options else {}


def measured_share_needing_a_person(prevalence: float = 0.12) -> float:
    """Share of patients sent to a person, from the test results, reweighted to a realistic
    share of referable disease (the APTOS test set has far more disease than a screening clinic)."""
    path = ROOT / "outputs/evaluation/test_metrics.json"
    if not path.exists():
        return Assumptions.share_needing_a_person
    flow = json.loads(path.read_text())["workflow"]
    healthy = 1 - flow["healthy_or_mild_routine"]["point"]
    referable = flow["referable_not_sent_home"]["point"]
    return round((1 - prevalence) * healthy + prevalence * referable, 3)
