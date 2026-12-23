"""Two-page A4 screening report: the answer first, the evidence second."""
from __future__ import annotations

import io
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
from xml.sax.saxutils import escape

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.core.constants import DISCLAIMER, GRADE_NAMES, LESION_COLOURS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

INK, GREY, LINE = colors.HexColor("#1A1A1A"), colors.HexColor("#5F6368"), colors.HexColor("#D9DCDF")
ACCENT = {"Urgent": "#B3261E", "Soon": "#B3261E", "Planned": "#8A5300", "Retake": "#8A5300", "Routine": "#1E6B3A"}
WIDTH = A4[0] - 36 * mm - 12  # the page frame has 6 points of space on each side


def _style(name: str, size: float, **kw: Any) -> ParagraphStyle:
    kw.setdefault("textColor", INK)
    kw.setdefault("leading", size * 1.4)
    return ParagraphStyle(name, fontName=kw.pop("font", "Helvetica"), fontSize=size, **kw)


TITLE = _style("title", 16, font="Helvetica-Bold")
HEAD = _style("head", 11, font="Helvetica-Bold", spaceBefore=10, spaceAfter=4)
BODY = _style("body", 9.5)
FLAG = _style("flag", 9.5, leftIndent=10, bulletIndent=0, spaceAfter=3)
SMALL = _style("small", 8, textColor=GREY)
BIG = _style("big", 15, font="Helvetica-Bold", leading=19)


def _p(text: Any, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _percent(value: Any) -> str:
    if value is None:
        return "Not available"
    value = float(value)
    return "under 1%" if value < 0.01 else "over 99%" if value > 0.99 else f"{value:.0%}"


def _picture(img_bgr: Optional[np.ndarray], width: float):
    if not isinstance(img_bgr, np.ndarray):
        return _p("Not available", SMALL)
    h, w = img_bgr.shape[:2]
    if w > 900:
        img_bgr = cv2.resize(img_bgr, (900, int(h * 900 / w)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return _p("Not available", SMALL)
    return RLImage(io.BytesIO(data.tobytes()), width=width, height=width * img_bgr.shape[0] / img_bgr.shape[1])


def _rows(rows) -> Table:
    table = Table([[_p(a, SMALL), _p(b)] for a, b in rows], colWidths=[48 * mm, WIDTH - 48 * mm])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def _default_report_path(screening_id: str) -> str:
    try:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        return str((REPORT_DIR / f"{screening_id}.pdf").resolve())
    except OSError:
        return str(Path(tempfile.gettempdir()) / f"{screening_id}.pdf")


def generate_pdf_report(result: Dict[str, Any], output_path: Optional[str] = None) -> str:
    sid = str(result.get("screening_id") or "unknown")
    path = Path(output_path) if output_path else Path(_default_report_path(sid))
    path.parent.mkdir(parents=True, exist_ok=True)

    patient, grading = result.get("patient") or {}, result.get("grading") or {}
    quality, lesions = result.get("quality") or {}, result.get("lesions") or {}
    macula, visuals = result.get("macula") or {}, result.get("visuals") or {}
    heatmap, ood = result.get("explainability") or {}, result.get("ood") or {}
    urgency = result.get("urgency") or ""
    eye = {"OD": "Right eye (OD)", "OS": "Left eye (OS)"}.get(patient.get("laterality"), "Eye not stated")
    grade = grading.get("grade")

    try:
        when = datetime.fromisoformat(str(result.get("timestamp_utc"))).strftime("%d %B %Y, %H:%M UTC")
    except ValueError:
        when = str(result.get("timestamp_utc") or "")

    story = [_p("Diabetic retinopathy screening report", TITLE),
             _p("Research prototype. Not a diagnosis and not a medical device.", SMALL), Spacer(1, 6)]
    who = [("Patient ID", patient.get("patient_id") or "Not given"), ("Eye", eye), ("Screened", when), ("Report number", sid)]
    if patient.get("patient_name"):
        who.insert(1, ("Name", patient["patient_name"]))
    if patient.get("age") not in (None, "") or patient.get("gender"):
        who.insert(2, ("Age and sex", ", ".join(str(v) for v in (patient.get("age"), patient.get("gender")) if v not in (None, ""))))
    if patient.get("clinical_notes"):
        who.append(("Notes", patient["clinical_notes"]))
    story += [_rows(who), Spacer(1, 10)]

    accent = colors.HexColor(ACCENT.get(urgency, "#1A1A1A"))
    answer = [[_p(str(result.get("decision") or "").capitalize(), ParagraphStyle("d", parent=BIG, textColor=accent))],
              [_p(result.get("decision_reason") or "")], [_p(f"{urgency}: {result.get('timing')}" if result.get("timing") else "")]]
    box = Table(answer, colWidths=[WIDTH])
    box.setStyle(TableStyle([("LINEBEFORE", (0, 0), (0, -1), 3, accent), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    story += [box, Spacer(1, 6)]
    for flag in result.get("flags") or []:
        story.append(Paragraph(escape(str(flag)), FLAG, bulletText="\u2022"))

    story.append(_p("Result", HEAD))
    story.append(_rows([
        ("Grade (ICDR scale)", "Not graded" if grade is None else f"{grade} of 4: {GRADE_NAMES.get(grade, grading.get('grade_name'))}"),
        ("Chance of referable disease", _percent(grading.get("p_referable")) + (
            f" (referral limit {float(result['referable_threshold']):.0%})" if result.get("referable_threshold") and grade is not None else "")),
        ("Chance of severe disease", _percent(grading.get("p_vt"))),
        ("Photo quality", "Not available" if quality.get("overall") is None else
         f"{ {'GOOD': 'Good', 'BORDERLINE': 'Borderline', 'BAD': 'Not usable'}.get(quality.get('label'), quality.get('label'))} ({float(quality['overall']):.0f} of 100)"),
        ("Similar to training photos", {"LOW": "Yes", "MEDIUM": "Partly", "HIGH": "No"}.get(ood.get("level"), "Not available")),
    ]))

    half = (WIDTH - 6 * mm) / 2
    pictures = Table([[_picture((result.get("image") or {}).get("display_bgr"), half), _picture(visuals.get("lesion_overlay"), half)],
                      [_p("Photo, cropped to the retina", SMALL), _p("Marks made by the lesion model. Blue: microaneurysms. White: haemorrhages. Green: hard exudates. Pink: cotton wool spots.", SMALL)]], colWidths=[half + 6 * mm, half])
    pictures.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [Spacer(1, 8), pictures, PageBreak(), _p("Marks on the photo", HEAD)]

    if lesions.get("available"):
        area = lesions.get("area_percent") or {}
        rows = [(f"{v['label']}", f"{lesions.get(k, 0)} marked, {float(area.get(k, 0)):.2f}% of the retina") for k, v in LESION_COLOURS.items()]
        near = macula.get("exudates_near_fovea")
        rows.append(("Exudates near the fovea", "Not available" if near is None else
                     "Yes, within one disc width. Possible macular involvement; OCT needed." if near else "None marked within one disc width"))
        rows.append(("New vessels", "Not assessed. The lesion model was never taught to find them."))
        story.append(_rows(rows))
        story.append(_p("The marks come from a model and can be wrong or missing. Small spots are often missed. They do not decide the grade.", SMALL))
    else:
        story.append(_p("Lesions were not marked for this photo."))

    if isinstance(heatmap.get("overlay"), np.ndarray) or isinstance(visuals.get("anatomy_overlay"), np.ndarray):
        pair = Table([[_picture(heatmap.get("overlay"), half), _picture(visuals.get("anatomy_overlay"), half)],
                      [_p("Where the grading model looked (rough guide only)", SMALL), _p("Vessels, optic disc and centre of vision", SMALL)]],
                     colWidths=[half + 6 * mm, half])
        pair.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story += [Spacer(1, 10), KeepTogether([pair])]

    probs = grading.get("probabilities")
    if probs is not None:
        story.append(KeepTogether([_p("Chance of each grade", HEAD), _rows([(f"{i}: {GRADE_NAMES[i]}", _percent(p)) for i, p in enumerate(probs)])]))
    story.append(KeepTogether([
        _p("Check by a clinician", HEAD), _rows([("Agreed grade", " "), ("Name and signature", " "), ("Date", " ")]), Spacer(1, 8),
        _p(DISCLAIMER, SMALL), _p(f"Model: {result.get('model_version') or 'not stated'}", SMALL)]))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(GREY)
        canvas.drawString(18 * mm, 10 * mm, f"{sid}   Research prototype. Not for diagnosis.")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=17 * mm,
                      title="Diabetic retinopathy screening report", author="RetinaScan").build(story, onFirstPage=footer, onLaterPages=footer)
    return str(path.resolve())
