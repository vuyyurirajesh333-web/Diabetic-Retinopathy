"""Build NEW_USER_OVERVIEW.pdf in the same handover-brief style as PVRagBrief."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "NEW_USER_OVERVIEW.pdf"

BLACK = colors.black
MUTED = colors.HexColor("#444444")
SOFT = colors.HexColor("#F3F3F3")
BORDER = colors.HexColor("#CCCCCC")


def S():
    b = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "t", parent=b["Title"], fontName="Times-Bold", fontSize=18,
            alignment=TA_CENTER, spaceAfter=4, textColor=BLACK,
        ),
        "sub": ParagraphStyle(
            "s", parent=b["Normal"], fontName="Times-Roman", fontSize=12,
            alignment=TA_CENTER, spaceAfter=3, textColor=BLACK, leading=15,
        ),
        "meta": ParagraphStyle(
            "m", parent=b["Normal"], fontName="Times-Roman", fontSize=11,
            alignment=TA_CENTER, spaceAfter=2, textColor=BLACK,
        ),
        "h1": ParagraphStyle(
            "h1", parent=b["Heading1"], fontName="Times-Bold", fontSize=13,
            spaceBefore=10, spaceAfter=5, textColor=BLACK, leading=16,
        ),
        "h2": ParagraphStyle(
            "h2", parent=b["Heading2"], fontName="Times-Bold", fontSize=11.5,
            spaceBefore=7, spaceAfter=3, textColor=BLACK, leading=14,
        ),
        "body": ParagraphStyle(
            "bd", parent=b["Normal"], fontName="Times-Roman", fontSize=10.5,
            leading=14, alignment=TA_JUSTIFY, spaceAfter=4, textColor=BLACK,
        ),
        "parahead": ParagraphStyle(
            "ph", parent=b["Normal"], fontName="Times-Bold", fontSize=10.5,
            leading=14, spaceBefore=3, spaceAfter=1, textColor=BLACK,
        ),
        "bullet": ParagraphStyle(
            "bu", parent=b["Normal"], fontName="Times-Roman", fontSize=10.5,
            leading=13.5, textColor=BLACK,
        ),
        "toc": ParagraphStyle(
            "toc", parent=b["Normal"], fontName="Times-Roman", fontSize=11,
            leading=16, textColor=BLACK, leftIndent=4,
        ),
        "th": ParagraphStyle(
            "th", parent=b["Normal"], fontName="Times-Bold", fontSize=9.5,
            leading=12, textColor=BLACK,
        ),
        "td": ParagraphStyle(
            "td", parent=b["Normal"], fontName="Times-Roman", fontSize=9.5,
            leading=12, textColor=BLACK,
        ),
        "disc": ParagraphStyle(
            "d", parent=b["Normal"], fontName="Times-Italic", fontSize=9,
            leading=12, textColor=MUTED, alignment=TA_JUSTIFY, spaceBefore=8,
        ),
        "footer": ParagraphStyle(
            "f", parent=b["Normal"], fontName="Times-Roman", fontSize=8,
            textColor=MUTED,
        ),
    }


def bullets(items, s):
    return ListFlowable(
        [ListItem(Paragraph(x, s["bullet"]), leftIndent=10, value="•") for x in items],
        bulletType="bullet", start="•", leftIndent=8, bulletFontName="Times-Roman",
        bulletFontSize=10,
    )


def numbered(items, s):
    return ListFlowable(
        [ListItem(Paragraph(x, s["bullet"]), leftIndent=12) for x in items],
        bulletType="1", leftIndent=10, bulletFontName="Times-Roman", bulletFontSize=10,
    )


def feature(title, blocks, s):
    """blocks: list of (heading, body_or_list). body can be str or list for bullets/numbers."""
    out = [Paragraph(title, s["h2"])]
    for head, body in blocks:
        out.append(Paragraph(head, s["parahead"]))
        if isinstance(body, list):
            # detect numbered by first item starting with digit pattern? Use bullets unless marked
            kind = body[0] if body and body[0] in ("ol", "ul") else "ul"
            items = body[1:] if kind in ("ol", "ul") and body and body[0] in ("ol", "ul") else body
            out.append(numbered(items, s) if kind == "ol" else bullets(items, s))
        else:
            out.append(Paragraph(body, s["body"]))
    return out


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 10 * mm, "New User Overview")
    canvas.drawCentredString(A4[0] / 2, 10 * mm, str(doc.page))
    canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, "RetinaScan AI")
    canvas.restoreState()


def build():
    s = S()
    story = []

    # Cover
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("RetinaScan AI", s["title"]))
    story.append(Paragraph(
        "New User Overview — What This Project Is and How to Use It", s["sub"],
    ))
    story.append(Paragraph("Project Handover Guide", s["meta"]))
    story.append(Paragraph("December 8, 2026", s["meta"]))
    story.append(Spacer(1, 6 * mm))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BLACK, spaceAfter=6))

    story.append(Paragraph("<b>Contents</b>", s["h1"]))
    for line in [
        "1  What is this project?",
        "2  What problem does it solve?",
        "3  Tour of every feature (simple)",
        "    3.1  Dashboard",
        "    3.2  New Screening",
        "    3.3  History",
        "    3.4  Audit",
        "    3.5  Monitoring",
        "    3.6  Test Samples",
        "    3.7  About",
        "4  How to read the main result",
        "5  Suggested first session (15 minutes)",
        "6  Technologies we used (main stack)",
        "7  Where to read more",
    ]:
        story.append(Paragraph(line, s["toc"]))
    story.append(PageBreak())

    # 1
    story.append(Paragraph("1  What is this project?", s["h1"]))
    story.append(Paragraph(
        "<b>RetinaScan AI</b> is a local research website that helps people try an AI-assisted "
        "<b>diabetic retinopathy (DR)</b> screening workflow on still color fundus photographs "
        "(photos of the back of the eye).",
        s["body"],
    ))
    story.append(Paragraph("It can:", s["body"]))
    story.append(bullets([
        "Check whether an uploaded fundus photo looks usable for screening.",
        "Estimate a DR severity grade from <b>0 (No DR)</b> to <b>4 (Proliferative DR)</b>.",
        "Show lesion / vessel / optic-disc overlays and a Grad-CAM heat map of where the model looked.",
        "Suggest a clear next-step triage label (recapture, human review, refer, or routine follow-up).",
        "Save the case, write a printable <b>PDF report</b>, and keep a simple history / audit trail.",
    ], s))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "<b>Important.</b> This is a research screening-support tool. "
        "It is <b>not</b> a medical device, <b>not</b> a diagnosis, and <b>not</b> a substitute "
        "for examination by a qualified clinician. AI outputs still need professional clinical "
        "interpretation before any care decision.",
        s["body"],
    ))
    story.append(Paragraph("<b>How you open it.</b>", s["body"]))
    story.append(bullets([
        "User interface: <font face='Courier'>http://127.0.0.1:8000</font>",
        "Start command (from project root <font face='Courier'>dr-screening</font>): "
        "<font face='Courier'>python run_website.py</font>",
    ], s))
    story.append(Paragraph(
        "Everything runs on your machine (or local Docker). Screenings stay on the server you "
        "connected to. Do not type real patient information into a demo that has no access control.",
        s["body"],
    ))

    # 2
    story.append(Paragraph("2  What problem does it solve?", s["h1"]))
    story.append(Paragraph(
        "Diabetic retinopathy can damage vision if it is missed. Screening workflows need a fast "
        "first look at fundus photos: is the image good enough, how severe does DR look, and "
        "should this person be referred?",
        s["body"],
    ))
    story.append(Paragraph(
        "This project keeps that first-pass workflow in one local website: upload one photo, get a "
        "grade, quality checks, visual overlays, a triage suggestion, and a PDF — all with an "
        "explicit research disclaimer.",
        s["body"],
    ))

    # 3
    story.append(Paragraph("3  Tour of every feature (simple)", s["h1"]))
    story.append(Paragraph(
        "Use the left sidebar (or the menu button on a narrow window) to open each page. "
        "The sidebar foot reminds you: <i>Not a medical device. Screening support only — "
        "confirm all findings clinically.</i>",
        s["body"],
    ))

    story.extend(feature("3.1  Dashboard", [
        ("What it is", "The home clinical dashboard."),
        ("What it does",
         "Shows total screenings stored on this server, last screening time (UTC), how many cases "
         "were marked refer / review, and the model version / device (CPU or GPU). If locked "
         "evaluation metrics are present, a banner shows internal hold-out accuracy / kappa labeled "
         "<b>not clinical validation</b>. A short list of recent screenings appears underneath."),
        ("When to use it",
         "First screen when you open the app — to confirm the backend is online and to jump into "
         "a new screening."),
    ], s))

    story.extend(feature("3.2  New Screening", [
        ("What it is",
         "A four-step wizard: Patient → Fundus image → AI analysis → Results."),
        ("What it does", ["ol",
         "Collects Patient ID (required) and optional name, age, gender, date, laterality "
         "(OD/OS/Unknown), encounter ID, and notes.",
         "Accepts one JPG/PNG fundus photo (or a bundled test sample).",
         "Runs the screening pipeline: quality, lesions/anatomy, grading, uncertainty / OOD "
         "checks, Grad-CAM, triage, PDF.",
         "Shows triage decision, grade, P(referable), confidence, quality, overlays, probability "
         "bars, and a PDF download."]),
        ("Useful controls", [
         "Laterality — right eye (OD), left eye (OS), or Unknown.",
         "Encounter ID — optional visit grouping for bilateral cases.",
         "Bundled samples — practice images by grade; invalid samples are on Test Samples."]),
        ("What you should see",
         "A screening ID like <font face='Courier'>RS-YYYYMMDD-…</font>, a triage label with a "
         "short reason, five summary cards, and tabs for Overview / Lesions &amp; anatomy / "
         "Explainability / Probabilities."),
    ], s))

    story.extend(feature("3.3  History", [
        ("What it is", "Searchable record of past screenings on this server."),
        ("What it does",
         "Lets you find a case, reopen results, download the PDF, export a non-PHI CSV, or delete "
         "a record plus its artifact files."),
        ("When to use it",
         "After demos, when preparing a handoff, or when cleaning old practice runs."),
    ], s))

    story.extend(feature("3.4  Audit", [
        ("What it is", "An append-only activity log."),
        ("What it does",
         "Shows screen and delete events (screening id, patient id, time, grade, decision, "
         "client IP). It does <b>not</b> store patient names or clinical notes."),
        ("When to use it",
         "To prove what happened during a demo or to debug a failed / deleted run."),
    ], s))

    story.extend(feature("3.5  Monitoring", [
        ("What it is", "A local research drift view."),
        ("What it does",
         "Compares grade / decision distributions on the last 50 screenings versus the previous 50 "
         "(PSI-style research metric). It is <b>not</b> clinical surveillance."),
        ("When to use it",
         "Only when discussing research monitoring ideas — not for patient care decisions."),
    ], s))

    story.extend(feature("3.6  Test Samples", [
        ("What it is", "A library of bundled fundus images for practice."),
        ("What it does",
         "Offers examples labeled <font face='Courier'>grade_0</font> … "
         "<font face='Courier'>grade_4</font>, plus invalid files (blank, noise, tiny) that should "
         "fail or trigger <b>RECAPTURE</b>."),
        ("When to use it",
         "Your first hands-on session, before using any real clinic photos."),
    ], s))

    story.extend(feature("3.7  About", [
        ("What it is", "Project status and honesty page."),
        ("What it does",
         "Repeats the research disclaimer, shows whether grading / quality / segmentation models "
         "loaded, lets you paste an optional API key for protected routes, and displays locked "
         "hold-out numbers when <font face='Courier'>outputs/external_metrics.json</font> is present."),
        ("When to use it",
         "When handing the project to someone new, or when the sidebar says the backend is degraded."),
    ], s))

    # 4
    story.append(Paragraph("4  How to read the main result", s["h1"]))
    story.append(Paragraph("After analysis, the important labels are:", s["body"]))
    story.append(bullets([
        "<b>RECAPTURE</b> — photo quality is too poor; take a better fundus image.",
        "<b>HUMAN REVIEW</b> — borderline quality, uncertainty, or mixed signals; a clinician should look.",
        "<b>REFER TO OPHTHALMOLOGIST</b> — referable-DR probability is high enough with supporting lesion evidence.",
        "<b>ROUTINE FOLLOW-UP</b> — referral rules did not fire for this image; this is <i>not</i> a medical clearance.",
    ], s))
    story.append(Paragraph(
        "<b>DR grades (0–4).</b> 0 No DR; 1 Mild NPDR; 2 Moderate NPDR; 3 Severe NPDR; "
        "4 Proliferative DR. Grade 2 or higher is treated as referable for screening flags. "
        "Live triage (by default) uses <b>P(referable)</b> = probability of grades 2–4, not the "
        "argmax grade alone.",
        s["body"],
    ))
    story.append(Paragraph(
        "<b>Best input.</b> One clear color JPG/PNG of <b>one eye</b>, posterior-pole fundus view "
        "with the usual dark surround — not a phone photo of a printout, not a collage, not blank/noise.",
        s["body"],
    ))

    # 5
    story.append(Paragraph("5  Suggested first session (15 minutes)", s["h1"]))
    story.append(numbered([
        "Open Dashboard — confirm sidebar health says Online and a model version is shown.",
        "Test Samples — open a <font face='Courier'>grade_0</font> or <font face='Courier'>grade_2</font> "
        "image and run New Screening with Patient ID <font face='Courier'>DEMO-001</font>.",
        "Results — read triage label, grade, P(referable), and open Lesions / Explainability tabs.",
        "Download PDF — confirm the report opens and includes the disclaimer.",
        "Test Samples — try an invalid image; expect rejection or <b>RECAPTURE</b>.",
        "History / Audit — find the DEMO case and show the audit event.",
        "About — show model status and (if present) hold-out metrics banner.",
    ], s))

    # 6
    story.append(Paragraph("6  Technologies we used (main stack)", s["h1"]))
    rows = [
        [Paragraph("<b>Layer</b>", s["th"]), Paragraph("<b>Technology</b>", s["th"])],
        [Paragraph("Frontend UI", s["td"]),
         Paragraph("HTML / CSS / JavaScript single-page clinical website", s["td"])],
        [Paragraph("Backend API", s["td"]),
         Paragraph("FastAPI (Python), Uvicorn", s["td"])],
        [Paragraph("Screening pipeline", s["td"]),
         Paragraph("<font face='Courier'>src/core/pipeline.py</font> (<font face='Courier'>run_screening</font>)", s["td"])],
        [Paragraph("Grading model", s["td"]),
         Paragraph("EvidenceAwareFusion — ResNet18 + clinical MLP, 5 classes", s["td"])],
        [Paragraph("Default checkpoint", s["td"]),
         Paragraph("<font face='Courier'>models/grading_fusion.pth</font> (version <font face='Courier'>grading_fusion_v1</font>)", s["td"])],
        [Paragraph("Segmentation", s["td"]),
         Paragraph("U-Nets (ResNet34 encoder) for lesions / vessels / optic disc", s["td"])],
        [Paragraph("Quality model", s["td"]),
         Paragraph("ResNet18 quality scorer (when checkpoint present)", s["td"])],
        [Paragraph("Explainability", s["td"]),
         Paragraph("Grad-CAM on ResNet18 layer 4", s["td"])],
        [Paragraph("Safety checks", s["td"]),
         Paragraph("Predictive entropy; Mahalanobis OOD; domain-shift percentile", s["td"])],
        [Paragraph("Reports", s["td"]), Paragraph("ReportLab PDF", s["td"])],
        [Paragraph("Database", s["td"]),
         Paragraph("SQLite (<font face='Courier'>data/db/screenings.db</font>)", s["td"])],
        [Paragraph("Audit", s["td"]), Paragraph("Append-only JSONL", s["td"])],
        [Paragraph("Config", s["td"]),
         Paragraph("<font face='Courier'>configs/config.yaml</font>, <font face='Courier'>configs/splits.yaml</font>", s["td"])],
        [Paragraph("ML runtime", s["td"]),
         Paragraph("PyTorch (CPU or CUDA); optional ONNX (off by default)", s["td"])],
        [Paragraph("Container option", s["td"]), Paragraph("Docker Compose (CPU demo)", s["td"])],
        [Paragraph("Tests", s["td"]),
         Paragraph("pytest (engineering tests; not clinical validation)", s["td"])],
        [Paragraph("Default port", s["td"]),
         Paragraph("UI + API on <font face='Courier'>127.0.0.1:8000</font>", s["td"])],
    ]
    t = Table(rows, colWidths=[42 * mm, 128 * mm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("BACKGROUND", (0, 0), (-1, 0), SOFT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        "<b>In one sentence.</b> A browser website talks to a FastAPI backend; the backend runs a "
        "fundus screening pipeline (quality, clinical features, EvidenceAwareFusion grading, "
        "uncertainty/OOD, Grad-CAM, triage) and stores PDF / overlays / SQLite history — all "
        "intended for local research demos.",
        s["body"],
    ))
    story.append(Paragraph(
        "<b>Internal hold-out snapshot (not clinical validation).</b> On a locked APTOS stratified "
        "hold-out (n=550), the default grader reached about 79% accuracy, quadratic κ ≈ 0.85, "
        "referable sensitivity ≈ 0.88, specificity ≈ 0.94.",
        s["body"],
    ))

    # 7
    story.append(Paragraph("7  Where to read more", s["h1"]))
    story.append(bullets([
        "Quick start: <font face='Courier'>QUICK_START.md</font>",
        "End-user steps: <font face='Courier'>END_USER_GUIDE.md</font>",
        "Installation: <font face='Courier'>INSTALLATION_AND_SETUP_GUIDE.md</font>",
        "Developers: <font face='Courier'>DEVELOPER_GUIDE.md</font>",
        "Full manual: <font face='Courier'>PROJECT_DOCUMENTATION_AND_USER_MANUAL.md</font>",
        "Evaluation numbers: <font face='Courier'>docs/EVALUATION_SNAPSHOT.md</font>",
        "Short audience brief: <font face='Courier'>docs/PROJECT_OVERVIEW_2PAGE.tex</font>",
        "Builder/reviser handbook: <font face='Courier'>docs/PROJECT_TECHNICAL_REVIEW.tex</font>",
    ], s))

    story.append(Paragraph(
        "Disclaimer: This application is an AI-assisted diabetic retinopathy screening tool intended "
        "to support screening workflows only. It is NOT a medical diagnosis, NOT a substitute for "
        "examination by a qualified clinician, and has NOT been clinically validated or "
        "regulatory-approved for autonomous diagnosis. All findings require professional clinical "
        "interpretation.",
        s["disc"],
    ))

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="RetinaScan AI — New User Overview",
        author="RetinaScan AI",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
