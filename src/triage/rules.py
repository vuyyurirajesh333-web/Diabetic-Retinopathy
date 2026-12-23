"""Turns the model outputs into one screening decision.

Order matters. Safety comes first:
 1. an unusable photo is never graded; it is retaken, or the patient is referred,
 2. signs of severe disease always lead to a referral, even when the model is unsure,
 3. referable disease or exudates close to the fovea lead to a referral,
 4. anything doubtful goes to a person,
 5. only then is the result routine.

Timings follow the ICO Guidelines for Diabetic Eye Care (2017) for grades 0-3 and
the NHS England urgent pathway for proliferative disease. Local rules come first.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

REFER, REVIEW, ROUTINE, RECAPTURE = (
    "REFER TO OPHTHALMOLOGIST", "HUMAN REVIEW", "ROUTINE FOLLOW-UP", "RECAPTURE",
)

# Measured on Messidor-2 (outputs/evaluation/messidor_metrics.json): 160 of 457 referable eyes were called routine.
ROUTINE_WARNING = ("A trained person must still look at this photo. In a test on photos from other hospitals, "
                   "about 1 in 3 eyes that needed a specialist were wrongly called routine.")

TIMING = {
    4: ("Urgent", "Send the referral within 2 weeks or sooner. Proliferative disease can cause sudden sight loss."),
    3: ("Soon", "Eye specialist within 3 months, sooner if possible."),
    2: ("Planned", "Eye specialist within 3 to 6 months."),
    1: ("Routine", "Repeat screening in 6 to 12 months."),
    0: ("Routine", "Repeat screening in 12 months."),
}

MACULA = ("Soon", "Eye specialist with OCT within 1 to 3 months.")


def _out(decision: str, reason: str, urgency: str, timing: str, flags: List[str]) -> Dict[str, Any]:
    return {"decision": decision, "reason": reason, "urgency": urgency, "timing": timing, "flags": flags}


def decide(result: Dict[str, Any], options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    options = options or {}
    threshold = float(options.get("referable_probability_threshold") or 0.5)
    quality = result.get("quality") or {}
    grading = result.get("grading") or {}
    macula = result.get("macula") or {}
    grade = grading.get("grade")
    p_ref = grading.get("p_referable")
    p_vt = grading.get("p_vt")

    if quality.get("label") == "BAD" or quality.get("status") == "REJECT":
        if not quality.get("plausible_fundus", True):
            return _out(RECAPTURE, "This does not look like a usable retina photo, so it was not graded.", "Retake",
                        "Take a new photo and screen again.", [])
        return _out(RECAPTURE, "The photo is too poor to grade safely.", "Retake",
                    "Take the photo again. If a second photo is also poor, refer for a dilated eye examination.", [])
    if not grading.get("available", grade is not None) or grade is None:
        return _out(REVIEW, "The grading model gave no result. A trained person must grade this photo.", "Planned",
                    "Have the photo graded by a person.", [])

    flags: List[str] = []
    if macula.get("exudates_near_fovea"):
        flags.append("Hard exudates close to the centre of vision. This can mean macular oedema; an OCT scan is needed to check.")
    if result.get("lesion_conflict"):
        flags.append("The lesion model marked more spots than is usual for the grade given.")
    if quality.get("label") == "BORDERLINE":
        flags.append("Photo quality is borderline.")
    if (result.get("ood") or {}).get("level") == "HIGH":
        flags.append("This photo is unlike the photos the model learned from.")
    if (result.get("uncertainty") or {}).get("uncertainty_level") == "HIGH":
        flags.append("The model is unsure between several grades.")

    if grade >= 3 or (p_vt is not None and p_vt >= 0.5):
        level = max(int(grade), 3)
        urgency, timing = TIMING[level]
        name = "proliferative" if level == 4 else "severe"
        return _out(REFER, f"The model found signs of {name} diabetic retinopathy.", urgency, timing, flags)

    referable = grade >= 2 or (p_ref is not None and float(p_ref) >= threshold)
    if referable:
        # Possible macular oedema shortens the wait, whatever the grade.
        urgency, timing = MACULA if macula.get("exudates_near_fovea") else TIMING[2]
        reason = (
            "The model found signs of moderate diabetic retinopathy." if grade >= 2 else
            "The most likely grade is below moderate, but the chance of referable disease is over the safety limit."
        )
        return _out(REFER, reason, urgency, timing, flags)
    if macula.get("exudates_near_fovea"):
        return _out(REFER, "Possible macular involvement. The overall grade alone does not need a referral.",
                    *MACULA, flags)
    if p_ref is not None and float(p_ref) >= threshold / 2:
        flags.append("The chance of referable disease is just under the safety limit.")
    if flags:
        return _out(REVIEW, "No clear sign of referable disease, but something needs a second look.", "Planned",
                    "Have a trained person grade this photo before telling the patient the result.", flags)
    urgency, timing = TIMING[min(int(grade), 1)]
    reason = "Signs of mild diabetic retinopathy only." if grade == 1 else "No signs of diabetic retinopathy were found in this photo."
    return _out(ROUTINE, reason, urgency, timing, [ROUTINE_WARNING])
