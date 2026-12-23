"""Plain advice for taking a better photo, based on what was measured."""
from __future__ import annotations

from typing import Any, Dict, List


def recapture_advice(quality: Dict[str, Any]) -> List[str]:
    if not quality.get("plausible_fundus", True):
        return ["Check that the file is a colour photo of the back of the eye."]
    tips: List[str] = []
    if quality.get("focus", 100) < 40:
        tips.append("The photo is blurred. Refocus, ask the patient to keep still, and clean the lens.")
    if quality.get("illumination", 100) < 40:
        tips.append("The light is uneven or too weak. Re-centre the camera on the pupil and adjust the flash.")
    if quality.get("fov", 100) < 50:
        tips.append("Part of the retina is missing. Include both the optic disc and the centre of vision.")
    if quality.get("contrast", 100) < 40:
        tips.append("Contrast is low. A small pupil or cataract can cause this. Dim the room or use drops if allowed.")
    if not tips:
        tips.append("Dim the room, wait for the pupil to widen, then refocus and take the photo again.")
    return tips
