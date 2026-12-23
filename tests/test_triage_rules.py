"""The decision rules. The safety rules matter most: severe disease is never sent home."""
import itertools

import pytest

from src.triage.rules import RECAPTURE, REFER, REVIEW, ROUTINE, decide


def case(grade=0, p_ref=0.02, p_vt=0.01, quality="GOOD", near=False, ood="LOW", unsure="LOW", conflict=False, plausible=True):
    return {
        "quality": {"label": quality, "status": {"GOOD": "ACCEPT", "BORDERLINE": "REVIEW", "BAD": "REJECT"}[quality], "plausible_fundus": plausible},
        "grading": {"available": True, "grade": grade, "p_referable": p_ref, "p_vt": p_vt},
        "macula": {"exudates_near_fovea": near}, "ood": {"level": ood}, "uncertainty": {"uncertainty_level": unsure}, "lesion_conflict": conflict,
    }


OPT = {"referable_probability_threshold": 0.4}


def test_healthy_clear_photo_is_routine():
    assert decide(case(), OPT)["decision"] == ROUTINE
    assert "12 months" in decide(case(), OPT)["timing"]


@pytest.mark.parametrize("grade", [2, 3, 4])
def test_referable_grades_are_always_referred(grade):
    """The old rules sent some severe cases to 'human review' when the model was unsure."""
    for quality, near, ood, unsure, conflict in itertools.product(
        ["GOOD", "BORDERLINE"], [True, False, None], ["LOW", "HIGH"], ["LOW", "HIGH"], [True, False]
    ):
        r = decide(case(grade, 0.9, 0.9 if grade > 2 else 0.1, quality, near, ood, unsure, conflict), OPT)
        assert r["decision"] == REFER


def test_urgency_rises_with_grade():
    assert [decide(case(g, 0.9, p), OPT)["urgency"] for g, p in ((2, 0.1), (3, 0.9), (4, 0.95))] == ["Planned", "Soon", "Urgent"]


def test_probability_over_limit_refers_even_when_grade_is_mild():
    assert decide(case(1, 0.41), OPT)["decision"] == REFER


def test_exudates_near_fovea_refer_and_ask_for_oct():
    r = decide(case(1, 0.05, near=True), OPT)
    assert r["decision"] == REFER and "OCT" in r["timing"]


@pytest.mark.parametrize("change", [{"quality": "BORDERLINE"}, {"ood": "HIGH"}, {"unsure": "HIGH"}, {"conflict": True}, {"p_ref": 0.25}])
def test_any_doubt_goes_to_a_person(change):
    assert decide(case(**change), OPT)["decision"] == REVIEW


def test_bad_photo_is_retaken_and_repeat_failure_means_referral():
    r = decide(case(4, 0.99, 0.99, quality="BAD"), OPT)
    assert r["decision"] == RECAPTURE and "refer" in r["timing"].lower()


def test_missing_grade_goes_to_a_person():
    r = case()
    r["grading"] = {"available": False, "grade": None}
    assert decide(r, OPT)["decision"] == REVIEW


def test_possible_macular_disease_never_waits_longer_in_a_worse_eye():
    mild, moderate = decide(case(grade=1, near=True), OPT), decide(case(grade=2, p_ref=0.9, near=True), OPT)
    assert mild["timing"] == moderate["timing"] and "OCT" in moderate["timing"]
