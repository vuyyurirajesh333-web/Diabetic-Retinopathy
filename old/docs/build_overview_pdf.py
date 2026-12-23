"""Build PROJECT_OVERVIEW_2PAGE.pdf from the overview content + screenshots."""
from __future__ import annotations

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    Flowable,
)

DOCS = Path(__file__).resolve().parent
SHOTS = DOCS / "screenshots"
OUT = DOCS / "PROJECT_OVERVIEW_2PAGE.pdf"

NAVY = colors.HexColor("#0A2540")
TEAL = colors.HexColor("#0D9488")
MUTED = colors.HexColor("#5B6B7C")
SOFT = colors.HexColor("#F4F7FA")
CARD = colors.HexColor("#EEF6F5")
BORDER = colors.HexColor("#D0D7E2")


class RoundedBox(Flowable):
    def __init__(self, text: str, width: float, height: float = 28 * mm):
        super().__init__()
        self.text = text
        self.width = width
        self.height = height

    def draw(self):
        self.canv.setStrokeColor(TEAL)
        self.canv.setFillColor(CARD)
        self.canv.setLineWidth(1)
        self.canv.roundRect(0, 0, self.width, self.height, 4, fill=1, stroke=1)
        styles = getSampleStyleSheet()
        style = ParagraphStyle(
            "box",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=NAVY,
        )
        p = Paragraph(self.text, style)
        w, h = p.wrap(self.width - 8, self.height - 8)
        p.drawOn(self.canv, 4, self.height - h - 5)


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "t", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=18, textColor=NAVY, alignment=TA_CENTER, spaceAfter=2,
        ),
        "sub": ParagraphStyle(
            "s", parent=base["Normal"], fontName="Helvetica",
            fontSize=11, textColor=TEAL, alignment=TA_CENTER, spaceAfter=3,
        ),
        "disclaimer": ParagraphStyle(
            "d", parent=base["Normal"], fontName="Helvetica",
            fontSize=8, textColor=MUTED, alignment=TA_CENTER, spaceAfter=4,
        ),
        "h": ParagraphStyle(
            "h", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=12, textColor=NAVY, spaceBefore=6, spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "b", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=12.5, textColor=NAVY, alignment=TA_JUSTIFY,
            spaceAfter=3,
        ),
        "bullet": ParagraphStyle(
            "bu", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, leading=11.5, textColor=NAVY, leftIndent=8, spaceAfter=1,
        ),
        "small": ParagraphStyle(
            "sm", parent=base["Normal"], fontName="Helvetica",
            fontSize=8, textColor=MUTED, alignment=TA_CENTER, spaceAfter=2,
        ),
        "label": ParagraphStyle(
            "lb", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9, textColor=NAVY, alignment=TA_CENTER, spaceAfter=0,
        ),
        "cap": ParagraphStyle(
            "cp", parent=base["Normal"], fontName="Helvetica",
            fontSize=7.5, textColor=MUTED, alignment=TA_CENTER, spaceAfter=0,
        ),
        "th": ParagraphStyle(
            "th", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9, textColor=NAVY,
        ),
        "td": ParagraphStyle(
            "td", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, textColor=NAVY, leading=11,
        ),
        "tdbold": ParagraphStyle(
            "tdb", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9, textColor=NAVY,
        ),
        "remember": ParagraphStyle(
            "rm", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, leading=12, textColor=NAVY,
        ),
    }


def img(path: Path, width: float, max_height: float | None = None) -> Image:
    with PILImage.open(path) as pil:
        iw, ih = pil.size
    draw_w = width
    draw_h = width * (ih / float(iw))
    if max_height and draw_h > max_height:
        scale = max_height / draw_h
        draw_w *= scale
        draw_h *= scale
    return Image(str(path), width=draw_w, height=draw_h)


def captioned_cell(path: Path, title: str, subtitle: str, width: float, s: dict, max_h=None):
    """Nested table: image + captions (avoids KeepTogether-in-Table wrap bugs)."""
    cell = Table(
        [
            [img(path, width, max_h)],
            [Paragraph(title, s["label"])],
            [Paragraph(subtitle, s["cap"])],
        ],
        colWidths=[width + 4 * mm],
    )
    cell.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    return cell


def build():
    s = styles()
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="RetinaScan AI — Project Overview",
        author="RetinaScan AI",
    )
    story = []

    # Header
    story.append(Paragraph("RetinaScan AI", s["title"]))
    story.append(Paragraph("Eye screening helper for diabetic retinopathy", s["sub"]))
    story.append(Paragraph(
        "Research tool only · Not a medical device · A clinician must confirm every result",
        s["disclaimer"],
    ))
    story.append(HRFlowable(width="100%", thickness=0.8, color=NAVY, spaceAfter=4 * mm))

    # What is this
    story.append(Paragraph("What is this?", s["h"]))
    story.append(Paragraph(
        "People with diabetes can develop <b>diabetic retinopathy (DR)</b> — damage at the "
        "back of the eye that can steal vision if it is missed.",
        s["body"],
    ))
    story.append(Paragraph(
        "<b>RetinaScan AI</b> is a simple website. You upload <b>one photo of the retina</b>. "
        "The AI checks the photo, estimates how serious DR looks (grades <b>0 to 4</b>), and "
        "suggests a clear next step. It also draws pictures that show <i>what it noticed</i>.",
        s["body"],
    ))
    story.append(Paragraph(
        "It supports screening. It does <b>not</b> replace an eye exam.",
        s["body"],
    ))

    # What you give
    story.append(Paragraph("What you give", s["h"]))
    left = [
        Paragraph("<b>1. A little patient info</b>", s["body"]),
        Paragraph("• Patient ID (required)", s["bullet"]),
        Paragraph("• Optional: name, age, which eye, notes", s["bullet"]),
        Spacer(1, 2 * mm),
        Paragraph("<b>2. One retina photo</b>", s["body"]),
        Paragraph("• JPG or PNG", s["bullet"]),
        Paragraph("• One eye per file", s["bullet"]),
        Paragraph("• Clear, well-lit fundus photo (not a phone snap of a printout)", s["bullet"]),
        Spacer(1, 2 * mm),
        Paragraph("<b>3. Use the website</b>", s["body"]),
        Paragraph(
            "Open <b>New Screening</b> → fill details → upload image → run analysis.",
            s["bullet"],
        ),
    ]
    right = [
        img(SHOTS / "08_example_fundus.jpg", 75 * mm, max_height=55 * mm),
        Spacer(1, 1.5 * mm),
        Paragraph("<b>Example input:</b> a real fundus photograph of one eye.", s["small"]),
    ]
    story.append(Table(
        [[left, right]],
        colWidths=[95 * mm, 80 * mm],
        style=TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ]),
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(img(SHOTS / "03_screening_upload.png", 160 * mm, max_height=38 * mm))
    story.append(Paragraph(
        "<b>Website:</b> upload a photo or pick a bundled test sample.", s["small"],
    ))

    # What you get
    story.append(Paragraph("What you get", s["h"]))
    story.append(Paragraph(
        "After analysis, you see a short answer plus pictures:", s["body"],
    ))

    rows = [
        [Paragraph("You see", s["th"]), Paragraph("What it means in plain words", s["th"])],
        [Paragraph("Triage label", s["tdbold"]),
         Paragraph("What to do next (see boxes below).", s["td"])],
        [Paragraph("DR grade 0–4", s["tdbold"]),
         Paragraph("How serious the eye looks to the model.", s["td"])],
        [Paragraph("P(referable)", s["tdbold"]),
         Paragraph("Chance of moderate DR or worse.", s["td"])],
        [Paragraph("Quality score", s["tdbold"]),
         Paragraph("Was the photo good enough?", s["td"])],
        [Paragraph("PDF report", s["tdbold"]),
         Paragraph("A printable summary you can keep.", s["td"])],
    ]
    t = Table(rows, colWidths=[38 * mm, 140 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("<b>The four next-step labels</b>", s["body"]))

    box_w = 42 * mm
    boxes = Table([[
        RoundedBox("<b>RECAPTURE</b><br/>Photo is poor.<br/>Take a better one.", box_w),
        RoundedBox("<b>HUMAN REVIEW</b><br/>Unclear or mixed.<br/>Clinician should look.", box_w),
        RoundedBox("<b>REFER</b><br/>Looks referable.<br/>Send to eye specialist.", box_w),
        RoundedBox("<b>ROUTINE FOLLOW-UP</b><br/>No referral flag.<br/>Not a medical clearance.", box_w),
    ]], colWidths=[box_w + 2 * mm] * 4)
    boxes.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 1),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1),
    ]))
    story.append(boxes)
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("<b>Pictures the system also gives you</b>", s["body"]))
    trio_w = 55 * mm
    trio = Table([[
        captioned_cell(SHOTS / "08_example_fundus.jpg", "Your photo", "What you upload", trio_w, s, 58 * mm),
        captioned_cell(SHOTS / "10_example_lesions.jpg", "Lesion view", "Spots the tool marks", trio_w, s, 58 * mm),
        captioned_cell(SHOTS / "09_example_gradcam.jpg", "Where AI looked", "Warmer = more attention", trio_w, s, 58 * mm),
    ]], colWidths=[60 * mm] * 3)
    trio.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 1),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1),
    ]))
    story.append(trio)
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "Left: the photo you upload. Middle: lesion / anatomy highlights. "
        "Right: heat map — warmer colors show where the AI paid attention.",
        s["small"],
    ))
    story.append(Spacer(1, 2 * mm))

    # Simple path
    story.append(Paragraph("Simple path: from photo to answer", s["h"]))
    for i, step in enumerate([
        "Open the website dashboard and start a screening.",
        "Enter Patient ID and upload one fundus photo.",
        "Wait while the AI checks quality, grades DR, and builds overlays.",
        "Read the triage label + grade; download the PDF if needed.",
        "Find old cases later in <b>History</b>. Practice with <b>Test Samples</b>.",
    ], 1):
        story.append(Paragraph(f"{i}. {step}", s["bullet"]))

    story.append(Spacer(1, 3 * mm))
    story.append(img(SHOTS / "01_dashboard.png", 165 * mm, max_height=55 * mm))
    story.append(Paragraph(
        "<b>Dashboard:</b> how many screenings you have run, and a button to start a new one.",
        s["small"],
    ))
    story.append(Spacer(1, 4 * mm))

    remember = Paragraph(
        "<b>Remember.</b> You give patient details + one good eye photo. "
        "You get a grade, a clear next-step label, quality checks, visual overlays, and a PDF "
        "— to <i>help</i> screening, never to replace a clinician.",
        s["remember"],
    )
    box = Table([[remember]], colWidths=[178 * mm])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT),
        ("BOX", (0, 0), (-1, -1), 1.2, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(box)

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(14 * mm, 8 * mm, "RetinaScan AI — Project overview")
        canvas.drawRightString(A4[0] - 14 * mm, 8 * mm, f"{doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
