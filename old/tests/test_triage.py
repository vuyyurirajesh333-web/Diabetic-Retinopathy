"""Unit tests for pipeline triage decision logic."""
from __future__ import annotations

from src.core.pipeline import _triage_decision


def _synthetic_result(**overrides):
    base = {
        "quality": {"label": "GOOD", "status": "ACCEPT"},
        "uncertainty": {"uncertainty_level": "LOW"},
        "ood": {"level": "LOW"},
        "domain_shift": {"level": "LOW"},
        "grading": {"grade": 0},
        "lesion_evidence": "WEAK",
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return base


def test_triage_bad_quality_recapture():
    triage = _triage_decision(_synthetic_result(quality={"label": "BAD", "status": "REJECT"}))
    assert triage["decision"] == "RECAPTURE"


def test_triage_borderline_quality_human_review_not_recapture():
    triage = _triage_decision(
        _synthetic_result(quality={"label": "BORDERLINE", "status": "REVIEW"}),
    )
    assert triage["decision"] == "HUMAN REVIEW"
    assert triage["decision"] != "RECAPTURE"


def test_triage_high_uncertainty_human_review():
    triage = _triage_decision(_synthetic_result(uncertainty={"uncertainty_level": "HIGH"}))
    assert triage["decision"] == "HUMAN REVIEW"


def test_triage_grade2_strong_lesions_refer():
    triage = _triage_decision(
        _synthetic_result(grading={"grade": 2}, lesion_evidence="STRONG"),
    )
    assert triage["decision"] == "REFER TO OPHTHALMOLOGIST"


def test_triage_clean_low_grade_routine_follow_up():
    triage = _triage_decision(_synthetic_result(grading={"grade": 0}, lesion_evidence="WEAK"))
    assert triage["decision"] == "ROUTINE FOLLOW-UP"


def test_triage_referable_grade_min_from_opts():
    triage = _triage_decision(
        _synthetic_result(grading={"grade": 2}, lesion_evidence="STRONG"),
        triage_opts={"referable_grade_min": 3},
    )
    assert triage["decision"] != "REFER TO OPHTHALMOLOGIST"