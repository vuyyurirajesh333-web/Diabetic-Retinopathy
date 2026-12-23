"""Build PROJECT_TECHNICAL_REVIEW.pdf — builder/reviser handbook (~12–15 pages)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Flowable,
    HRFlowable,
    Image,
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
SHOTS = DOCS / "screenshots"
FIGS = DOCS / "tech_figures"
OUT = DOCS / "PROJECT_TECHNICAL_REVIEW.pdf"

NAVY = colors.HexColor("#0A2540")
TEAL = colors.HexColor("#0D9488")
MUTED = colors.HexColor("#5B6B7C")
SOFT = colors.HexColor("#F4F7FA")
CARD = colors.HexColor("#EEF6F5")
BORDER = colors.HexColor("#D0D7E2")
WARN = colors.HexColor("#7A3E00")


def S():
    b = getSampleStyleSheet()
    return {
        "cover": ParagraphStyle("c", parent=b["Title"], fontName="Helvetica-Bold",
                                fontSize=22, textColor=NAVY, alignment=TA_CENTER, spaceAfter=6),
        "coversub": ParagraphStyle("cs", parent=b["Normal"], fontName="Helvetica",
                                   fontSize=12, textColor=TEAL, alignment=TA_CENTER, spaceAfter=4),
        "meta": ParagraphStyle("m", parent=b["Normal"], fontName="Helvetica",
                               fontSize=9, textColor=MUTED, alignment=TA_CENTER, leading=12),
        "h1": ParagraphStyle("h1", parent=b["Heading1"], fontName="Helvetica-Bold",
                             fontSize=14, textColor=NAVY, spaceBefore=8, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=b["Heading2"], fontName="Helvetica-Bold",
                             fontSize=11.5, textColor=TEAL, spaceBefore=6, spaceAfter=3),
        "body": ParagraphStyle("bd", parent=b["Normal"], fontName="Helvetica",
                               fontSize=9.5, leading=12.5, textColor=NAVY, alignment=TA_JUSTIFY,
                               spaceAfter=3),
        "bullet": ParagraphStyle("bu", parent=b["Normal"], fontName="Helvetica",
                                 fontSize=9, leading=11.5, textColor=NAVY, leftIndent=4),
        "small": ParagraphStyle("sm", parent=b["Normal"], fontName="Helvetica",
                                fontSize=8, textColor=MUTED, alignment=TA_CENTER, spaceAfter=2),
        "cap": ParagraphStyle("cp", parent=b["Normal"], fontName="Helvetica-Oblique",
                              fontSize=8, textColor=MUTED, alignment=TA_CENTER, spaceAfter=4),
        "th": ParagraphStyle("th", parent=b["Normal"], fontName="Helvetica-Bold",
                             fontSize=8.5, textColor=NAVY, leading=11),
        "td": ParagraphStyle("td", parent=b["Normal"], fontName="Helvetica",
                             fontSize=8.5, textColor=NAVY, leading=11),
        "code": ParagraphStyle("cd", parent=b["Code"], fontName="Courier",
                               fontSize=8, textColor=NAVY, leading=10.5, backColor=SOFT,
                               leftIndent=4, rightIndent=4, spaceBefore=2, spaceAfter=3),
        "callout": ParagraphStyle("co", parent=b["Normal"], fontName="Helvetica",
                                  fontSize=9, leading=12, textColor=NAVY),
        "toc": ParagraphStyle("toc", parent=b["Normal"], fontName="Helvetica",
                              fontSize=10, leading=14, textColor=NAVY, leftIndent=6),
    }


def img(path: Path, width: float, max_height: float | None = None) -> Image:
    with PILImage.open(path) as pil:
        iw, ih = pil.size
    dw, dh = width, width * (ih / float(iw))
    if max_height and dh > max_height:
        sc = max_height / dh
        dw, dh = dw * sc, dh * sc
    return Image(str(path), width=dw, height=dh)


def table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), SOFT))
    t.setStyle(TableStyle(style))
    return t


def callout(text: str, s, width=178 * mm):
    box = Table([[Paragraph(text, s["callout"])]], colWidths=[width])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CARD),
        ("BOX", (0, 0), (-1, -1), 1, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return box


def warnbox(text: str, s, width=178 * mm):
    box = Table([[Paragraph(text, s["callout"])]], colWidths=[width])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF8F0")),
        ("BOX", (0, 0), (-1, -1), 1, WARN),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return box


def bullets(items, s):
    return ListFlowable(
        [ListItem(Paragraph(x, s["bullet"]), leftIndent=12, value="•") for x in items],
        bulletType="bullet", start="•", leftIndent=10, bulletFontSize=9,
    )


def numbered(items, s):
    return ListFlowable(
        [ListItem(Paragraph(x, s["bullet"]), leftIndent=14) for x in items],
        bulletType="1", leftIndent=12, bulletFontSize=9,
    )


def fig_row(paths_titles, s, cell_w=55 * mm, max_h=48 * mm):
    cells = []
    for path, title in paths_titles:
        cell = Table(
            [[img(path, cell_w - 4 * mm, max_h)], [Paragraph(title, s["small"])]],
            colWidths=[cell_w],
        )
        cell.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 1),
            ("RIGHTPADDING", (0, 0), (-1, -1), 1),
        ]))
        cells.append(cell)
    n = len(cells)
    t = Table([cells], colWidths=[cell_w] * n)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(14 * mm, 8 * mm, "RetinaScan AI — Technical Review (builder handbook)")
    canvas.drawRightString(A4[0] - 14 * mm, 8 * mm, str(doc.page))
    canvas.restoreState()


def build():
    s = S()
    story = []

    # ========== COVER ==========
    story.append(Spacer(1, 28 * mm))
    story.append(Paragraph("RetinaScan AI", s["cover"]))
    story.append(Paragraph("Technical Project Review &amp; Revision Handbook", s["coversub"]))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        "For the builder who needs to re-read the whole system:<br/>"
        "architecture, models, performance, inputs/outputs, triage, UI, storage, and gaps.",
        s["meta"],
    ))
    story.append(Spacer(1, 6 * mm))
    story.append(HRFlowable(width="70%", thickness=1, color=TEAL, spaceBefore=2, spaceAfter=6))
    story.append(Paragraph(
        "Product: research diabetic retinopathy screening website<br/>"
        "Entry: <font face='Courier'>python run_website.py</font> → http://127.0.0.1:8000<br/>"
        "Model version string: <b>grading_fusion_v1</b><br/>"
        "Default grader: <font face='Courier'>models/grading_fusion.pth</font><br/>"
        "Evaluation snapshot: 2026-11-16 (locked APTOS hold-out)<br/>"
        "Status: <b>Not a medical device</b> — screening support only",
        s["meta"],
    ))
    story.append(Spacer(1, 10 * mm))
    story.append(img(FIGS / "fundus.jpg", 78 * mm, 58 * mm))
    story.append(Paragraph("Example fundus photograph processed by the live pipeline.", s["cap"]))
    story.append(Spacer(1, 5 * mm))
    story.append(warnbox(
        "<b>Revision posture.</b> Treat every number below as an internal research result. "
        "Do not claim FDA/CE equivalence. Re-run locked evaluation after any grading checkpoint change.",
        s,
    ))
    story.append(PageBreak())

    # ========== TOC ==========
    story.append(Paragraph("1. Contents", s["h1"]))
    toc_items = [
        "2. What this project is (and is not)",
        "3. System architecture",
        "4. What you give → what you get",
        "5. End-to-end screening pipeline",
        "6. Model inventory &amp; EvidenceAwareFusion",
        "7. Clinical features, lesions &amp; anatomy",
        "8. Quality gate &amp; plausibility",
        "9. Grading, probabilities &amp; referable signal",
        "10. Uncertainty, OOD, domain shift, Grad-CAM",
        "11. Triage decision rules",
        "12. Locked evaluation &amp; performance",
        "13. Website surfaces &amp; operator flow",
        "14. Storage, APIs, security &amp; config",
        "15. Training, options &amp; revision checklist",
    ]
    for t in toc_items:
        story.append(Paragraph(t, s["toc"]))
    story.append(Spacer(1, 6 * mm))
    story.append(callout(
        "<b>How to use this handbook.</b> Read sections 2–5 for the big picture, "
        "6–12 when revising models or triage, 13–14 for product/ops, and 15 before changing checkpoints.",
        s,
    ))
    story.append(PageBreak())

    # ========== 2 ==========
    story.append(Paragraph("2. What this project is (and is not)", s["h1"]))
    story.append(Paragraph(
        "<b>RetinaScan AI</b> is a FastAPI + single-page clinical website that runs an AI-assisted "
        "diabetic retinopathy (DR) screening workflow on <b>one still color fundus photograph</b> "
        "at a time. It estimates a five-class DR grade (0–4), checks image usability, extracts "
        "lesion/anatomy cues, estimates uncertainty and distribution shift, optionally draws Grad-CAM, "
        "applies fixed triage rules, stores the record, and can write a PDF report.",
        s["body"],
    ))
    story.append(Paragraph("2.1 In scope", s["h2"]))
    story.append(bullets([
        "Browser website for New Screening, History, Audit, Monitoring, Test Samples, About.",
        "REST API under <font face='Courier'>/api/*</font> with optional API key and rate limits.",
        "Still fundus JPG/PNG only (not video).",
        "Research screening support with explicit clinical disclaimer on UI and PDF.",
        "Locked APTOS stratified hold-out metrics for internal tracking.",
    ], s))
    story.append(Paragraph("2.2 Out of scope / not claimed", s["h2"]))
    story.append(bullets([
        "Not a medical device; not autonomous diagnosis; not regulatory-approved.",
        "Not FDA-comparable or multi-site clinical validation.",
        "Messidor evaluation blocked until verified official labels.",
        "Legacy Streamlit UI and legacy <font face='Courier'>backend/app.py</font> are not the supported path.",
        "NV U-Net training blocked (no masks); live NV uses heuristic fallback.",
    ], s))
    story.append(Spacer(1, 3 * mm))
    story.append(fig_row([
        (SHOTS / "01_dashboard.png", "Dashboard"),
        (SHOTS / "03_screening_upload.png", "New Screening — upload"),
        (SHOTS / "06_about.png", "About / model status"),
    ], s, cell_w=58 * mm, max_h=36 * mm))
    story.append(Paragraph("Figure: live website surfaces used by operators.", s["cap"]))
    story.append(PageBreak())

    # ========== 3 ==========
    story.append(Paragraph("3. System architecture", s["h1"]))
    story.append(Paragraph(
        "Canonical runtime: <font face='Courier'>run_website.py</font> starts uvicorn on "
        "<font face='Courier'>backend.main:app</font>. The SPA lives in "
        "<font face='Courier'>frontend/</font>. Screening calls "
        "<font face='Courier'>src.core.pipeline.run_screening()</font>, which uses the singleton "
        "<font face='Courier'>ModelRegistry</font> under an inference lock.",
        s["body"],
    ))
    story.append(Paragraph("3.1 Directory map (what to open when revising)", s["h2"]))
    rows = [
        [Paragraph("Path", s["th"]), Paragraph("Role when revising", s["th"])],
    ] + [
        [Paragraph(f"<font face='Courier'>{a}</font>", s["td"]), Paragraph(b, s["td"])]
        for a, b in [
            ("backend/main.py", "Supported FastAPI app + static hosting + security middleware"),
            ("frontend/index.html + js/app.js", "Single-page clinical UI (seven views)"),
            ("src/core/pipeline.py", "End-to-end screening orchestration + triage"),
            ("src/core/grading_ops.py", "Grade, quality, OOD, Grad-CAM, clinical features"),
            ("src/core/model_registry.py", "EvidenceAwareFusion + U-Nets + temperature + OOD stats"),
            ("src/report/pdf_report.py", "PDF report builder"),
            ("src/db/screening_db.py", "SQLite history"),
            ("configs/config.yaml", "Runtime flags the live path actually reads"),
            ("configs/splits.yaml", "Locked APTOS hold-out split (15%, seed 42)"),
            ("models/", "Checkpoints, temperature.txt, ood_stats.npz"),
            ("scripts/train/", "Training + calibration entry points"),
            ("scripts/tools/run_locked_evaluation.py", "Refresh external_metrics.json"),
            ("tests/", "Engineering tests (mock weights in API tests)"),
        ]
    ]
    story.append(table(rows, [55 * mm, 123 * mm]))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("3.2 Request path (one screening)", s["h2"]))
    story.append(numbered([
        "Browser POST <font face='Courier'>/api/screen</font> (multipart image + patient fields).",
        "API key check (if required) + per-IP rate limit (default 30 / 5 min).",
        "Upload validation: extension, size ≤20 MB, decode, min 64×64.",
        "<font face='Courier'>run_screening()</font> → artifacts JPEGs + PDF + SQLite row + audit JSONL.",
        "UI shows triage, cards, overlays; PDF via <font face='Courier'>/api/screenings/{id}/report</font>.",
    ], s))
    story.append(PageBreak())

    # ========== 4 ==========
    story.append(Paragraph("4. What you give → what you get", s["h1"]))
    story.append(Paragraph("4.1 Inputs (operator / API)", s["h2"]))
    rows = [[Paragraph("Input", s["th"]), Paragraph("Required?", s["th"]), Paragraph("Notes for revisers", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"]), Paragraph(c, s["td"])]
        for a, b, c in [
            ("Patient ID", "Yes", "Indexed plaintext for search; example PT-10021"),
            ("Patient name / notes", "No", "Optional Fernet encryption via RETINASCAN_PHI_KEY"),
            ("Age, gender, date", "No", "Age 0–120; date defaults to today"),
            ("Laterality", "No", "OD / OS / Unknown (default)"),
            ("Encounter ID", "No", "Optional visit grouping"),
            ("Fundus image", "Yes", "JPG/JPEG/PNG, ≤20 MB, ≥64×64, one eye"),
        ]
    ]
    story.append(table(rows, [40 * mm, 28 * mm, 110 * mm]))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        "Best capture: real fundus camera posterior-pole view, dark surround, sharp, even illumination, "
        "retinal field dominating the frame. Rejects blank/noise/tiny/non-fundus via plausibility gate.",
        s["body"],
    ))
    story.append(Paragraph("4.2 Outputs (result payload + files)", s["h2"]))
    rows = [[Paragraph("Output", s["th"]), Paragraph("Where it lives", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"])]
        for a, b in [
            ("Screening ID RS-YYYYMMDD-XXXXXXXX", "SQLite + folder name under outputs/screenings/"),
            ("Triage decision + reason", "UI cards, PDF, DB, audit JSONL"),
            ("Grade 0–4, five, p_referable, 5 probs", "grading block in result JSON"),
            ("Quality scores + plausibility sentence", "Overview tab + PDF"),
            ("Lesion counts + evidence WEAK/MODERATE/STRONG", "Lesions tab + triage input"),
            ("Uncertainty / OOD / domain levels", "Summary cards; may force HUMAN REVIEW"),
            ("Overlays: fundus, lesions, vessels, disc, Grad-CAM", "outputs/screenings/&lt;id&gt;/*.jpg"),
            ("PDF report", "outputs/reports/&lt;id&gt;.pdf"),
            ("Audit line (no PHI names/notes)", "outputs/audit/screenings.jsonl"),
        ]
    ]
    story.append(table(rows, [78 * mm, 100 * mm]))
    story.append(Spacer(1, 4 * mm))
    story.append(fig_row([
        (FIGS / "fundus.jpg", "fundus.jpg"),
        (FIGS / "lesion_overlay.jpg", "lesion_overlay.jpg"),
        (FIGS / "gradcam_overlay.jpg", "gradcam_overlay.jpg"),
    ], s, cell_w=55 * mm, max_h=42 * mm))
    story.append(Paragraph("Figure: artifacts from a real screening folder (RS-20261116-A4D39AF9).", s["cap"]))
    story.append(fig_row([
        (FIGS / "vessel_overlay.jpg", "vessel_overlay.jpg"),
        (FIGS / "disc_overlay.jpg", "disc_overlay.jpg"),
    ], s, cell_w=55 * mm, max_h=42 * mm))
    story.append(Paragraph("Figure: vessel and optic-disc overlays from the same run.", s["cap"]))
    story.append(PageBreak())

    # ========== 5 ==========
    story.append(Paragraph("5. End-to-end screening pipeline", s["h1"]))
    story.append(Paragraph(
        "Order inside <font face='Courier'>run_screening()</font> "
        "(<font face='Courier'>src/core/pipeline.py</font>):",
        s["body"],
    ))
    story.append(numbered([
        "<b>Display resize</b> — if width &gt; display_max_width (1000), scale preserving aspect.",
        "<b>Quality + plausibility</b> — ResNet18 quality model (if loaded) mixed with focus/illumination/FOV/contrast; fundus plausibility veto can force BAD/REJECT.",
        "<b>Clinical features</b> — eight values at clinical_resize_max_width ≤512: MA/HE/EX/NV counts, totals, densities, disc diameter. U-Nets when present; else heuristics.",
        "<b>Grade</b> — EvidenceAwareFusion: ResNet18 image tower @ 224×224 (ImageNet norm) + MLP on 8 clinical features → 5 logits → temperature-scaled softmax.",
        "<b>Uncertainty</b> — predictive entropy of the five probabilities (MC-dropout exists in library but website sets include_mc_dropout=False).",
        "<b>OOD + domain shift</b> — need ood_stats.npz + loaded grader; else Not available (neutral for triage).",
        "<b>Grad-CAM</b> — ResNet18 layer4 of image branch; failure does not abort screening.",
        "<b>Lesion evidence</b> — WEAK / MODERATE / STRONG from total lesions + density.",
        "<b>Triage</b> — first matching rule wins (see §11).",
        "<b>Persist</b> — strip image arrays, save JPEGs/PDF/SQLite/audit.",
    ], s))
    story.append(Spacer(1, 3 * mm))
    story.append(callout(
        "<b>Reviser note.</b> <font face='Courier'>grading.input_size</font> in YAML does not change "
        "preprocess — code always uses 224. <font face='Courier'>app.model_version</font> in YAML is "
        "not what results return; constant <font face='Courier'>MODEL_VERSION = grading_fusion_v1</font> does.",
        s,
    ))
    story.append(PageBreak())

    # ========== 6 ==========
    story.append(Paragraph("6. Model inventory &amp; EvidenceAwareFusion", s["h1"]))
    story.append(Paragraph("6.1 Registry keys (live path)", s["h2"]))
    rows = [[Paragraph("Key", s["th"]), Paragraph("Checkpoint", s["th"]), Paragraph("Architecture", s["th"]), Paragraph("Live?", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"]), Paragraph(c, s["td"]), Paragraph(d, s["td"])]
        for a, b, c, d in [
            ("grading", "grading_fusion.pth (configurable)", "EvidenceAwareFusion: ResNet18 + clinical MLP, 5 classes", "Yes"),
            ("quality", "quality_model.pth", "ResNet18 → 1 logit (0–100 scale)", "Yes if present"),
            ("vessel", "vessel_unet.pth", "smp.Unet resnet34, 1 class", "Yes"),
            ("optic_disc", "optic_disc_unet.pth", "Same U-Net", "Yes"),
            ("ma / he / ex", "ma|he|ex_unet.pth", "Same U-Net", "Yes"),
            ("nv", "nv_unet.pth", "Same U-Net", "Usually missing → heuristic"),
            ("fovea", "fovea_regression.pth", "ResNet18 → 2 outputs", "Loaded only if load_fovea; not used in run_screening"),
            ("temperature", "temperature.txt", "Scalar logit temperature", "Yes"),
            ("ood_stats", "ood_stats.npz", "Train feature mean/cov + distances", "Yes for OOD"),
        ]
    ]
    story.append(table(rows, [28 * mm, 42 * mm, 78 * mm, 30 * mm]))
    story.append(Paragraph("6.2 EvidenceAwareFusion (default grader)", s["h2"]))
    story.append(Paragraph(
        "Defined in <font face='Courier'>model_registry.py</font>. Image branch: ResNet18 with "
        "<font face='Courier'>fc = Identity</font> (512-D). Clinical MLP: 8→64→32 with Dropout 0.3. "
        "Fusion head: concat(512+32)→128→5 logits. Softmax uses temperature from "
        "<font face='Courier'>models/temperature.txt</font>.",
        s["body"],
    ))
    story.append(Paragraph(
        "Optional runtime flags (default off; no new hold-out claim until you re-evaluate): "
        "<font face='Courier'>grading.tta: none|hflip</font>; "
        "<font face='Courier'>grading.ensemble</font> averages softmax with "
        "<font face='Courier'>ensemble_checkpoint</font> (weighted model).",
        s["body"],
    ))
    story.append(Paragraph("6.3 Checkpoint choice", s["h2"]))
    rows = [[Paragraph("Checkpoint", s["th"]), Paragraph("Role", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"])]
        for a, b in [
            ("models/grading_fusion.pth", "Default — higher referable sensitivity on locked hold-out"),
            ("models/grading_fusion_weighted.pth", "Opt-in — higher accuracy/κ, lower referable sens"),
            ("models/backups/…baseline…", "Pre-weighted backup"),
        ]
    ]
    story.append(table(rows, [70 * mm, 108 * mm]))
    story.append(PageBreak())

    # ========== 7 ==========
    story.append(Paragraph("7. Clinical features, lesions &amp; anatomy", s["h1"]))
    story.append(Paragraph(
        "Eight clinical features (same order as training, <font face='Courier'>CLINICAL_COLS</font>): "
        "ma_count, he_count, ex_count, nv_count, total_lesions, lesion_density, vessel_density, disc_diameter.",
        s["body"],
    ))
    story.append(bullets([
        "Lesion U-Nets (MA/HE/EX) produce counts when checkpoints load; else heuristic_v1.",
        "NV often unavailable → Not available / heuristic; evidence rules still use totals.",
        "Vessel + optic-disc U-Nets feed vessel_density and disc_diameter + overlay JPEGs.",
        "Lesion evidence: STRONG if total&gt;50 or density&gt;300/Mpix; MODERATE if total&gt;10 or density&gt;100; else WEAK.",
        "REFER TO OPHTHALMOLOGIST (probability triage) needs P(referable)≥0.5 <b>and</b> evidence ≠ WEAK.",
    ], s))
    story.append(Spacer(1, 3 * mm))
    story.append(fig_row([
        (FIGS / "lesion_overlay.jpg", "Lesions"),
        (FIGS / "vessel_overlay.jpg", "Vessels"),
        (FIGS / "disc_overlay.jpg", "Optic disc"),
    ], s, cell_w=55 * mm, max_h=44 * mm))
    story.append(Paragraph("Figure: anatomy/lesion overlays used on the Lesions &amp; anatomy tab and PDF.", s["cap"]))
    story.append(PageBreak())

    # ========== 8 ==========
    story.append(Paragraph("8. Quality gate &amp; plausibility", s["h1"]))
    story.append(Paragraph(
        "Before trusting a grade, the pipeline asks: is this a usable fundus photo?",
        s["body"],
    ))
    story.append(Paragraph("8.1 Hard file rejects", s["h2"]))
    story.append(bullets([
        "Only .jpg / .jpeg / .png; empty or &gt;20 MB refused; corrupt decode refused; &lt;64×64 refused.",
    ], s))
    story.append(Paragraph("8.2 Plausibility veto → BAD / REJECT → RECAPTURE", s["h2"]))
    story.append(bullets([
        "Nearly black / nearly white / almost no contrast / noise-like / missing dark FOV rim / aspect &gt;4:1.",
        "Overall quality then capped at 25 when plausibility fails.",
    ], s))
    story.append(Paragraph("8.3 Score bands (configs/config.yaml)", s["h2"]))
    rows = [[Paragraph("Overall", s["th"]), Paragraph("Status", s["th"]), Paragraph("Label", s["th"]), Paragraph("Triage effect", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"]), Paragraph(c, s["td"]), Paragraph(d, s["td"])]
        for a, b, c, d in [
            ("&lt; 40", "REJECT", "BAD", "RECAPTURE"),
            ("40–50", "REVIEW", "BORDERLINE", "HUMAN REVIEW"),
            ("50–60", "ACCEPT", "BORDERLINE", "HUMAN REVIEW (label still borderline)"),
            ("≥ 60", "ACCEPT", "GOOD", "Quality does not force review"),
        ]
    ]
    story.append(table(rows, [30 * mm, 30 * mm, 35 * mm, 83 * mm]))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        "Component metrics reported: focus, illumination, FOV, contrast, artifact level (PDF). "
        "Bundled negative tests live in <font face='Courier'>samples/invalid/</font>.",
        s["body"],
    ))
    story.append(fig_row([
        (SHOTS / "04_samples.png", "Test Samples library"),
        (SHOTS / "02_screening_patient.png", "Patient step"),
    ], s, cell_w=80 * mm, max_h=40 * mm))
    story.append(Paragraph("Figure: practice images and patient-info step of the wizard.", s["cap"]))
    story.append(PageBreak())

    # ========== 9 ==========
    story.append(Paragraph("9. Grading, probabilities &amp; referable signal", s["h1"]))
    rows = [[Paragraph("Grade", s["th"]), Paragraph("Name", s["th"]), Paragraph("UI wording", s["th"])]] + [
        [Paragraph(str(a), s["td"]), Paragraph(b, s["td"]), Paragraph(c, s["td"])]
        for a, b, c in [
            (0, "No DR", "No signs of diabetic retinopathy detected by the screening model."),
            (1, "Mild NPDR", "Mild non-proliferative diabetic retinopathy may be present."),
            (2, "Moderate NPDR", "Moderate non-proliferative diabetic retinopathy may be present."),
            (3, "Severe NPDR", "Severe non-proliferative diabetic retinopathy may be present."),
            (4, "Proliferative DR", "Proliferative diabetic retinopathy may be present."),
        ]
    ]
    story.append(table(rows, [18 * mm, 38 * mm, 122 * mm]))
    story.append(Spacer(1, 3 * mm))
    story.append(bullets([
        "Predicted grade = argmax of temperature-scaled softmax.",
        "Confidence card = that max probability as a percent.",
        "<b>P(referable)</b> = sum of probs for grades 2–4 (default triage driver).",
        "PDF also shows Referable DR (grade ≥ 2): Yes/No from argmax grade.",
        "Energy score is computed on logits and returned; it is <b>not</b> a triage gate.",
    ], s))
    story.append(callout(
        "<b>Screening design choice.</b> Default checkpoint prioritizes referable sensitivity over "
        "raw accuracy. Switching to the weighted checkpoint improves κ/accuracy but reduces "
        "referable sensitivity on the locked hold-out — update config only if that trade-off is intended.",
        s,
    ))
    story.append(PageBreak())

    # ========== 10 ==========
    story.append(Paragraph("10. Uncertainty, OOD, domain shift, Grad-CAM", s["h1"]))
    story.append(Paragraph("10.1 Uncertainty (predictive entropy)", s["h2"]))
    rows = [[Paragraph("Normalized entropy", s["th"]), Paragraph("Level", s["th"]), Paragraph("Triage", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"]), Paragraph(c, s["td"])]
        for a, b, c in [
            ("&lt; 0.5", "LOW", "Does not force review by itself"),
            ("0.5 – 0.8", "MEDIUM", "HUMAN REVIEW (if earlier rules did not fire)"),
            ("≥ 0.8", "HIGH", "HUMAN REVIEW"),
        ]
    ]
    story.append(table(rows, [50 * mm, 35 * mm, 93 * mm]))
    story.append(Paragraph("10.2 OOD (Mahalanobis percentile) &amp; domain shift (Euclidean percentile)", s["h2"]))
    story.append(Paragraph(
        "Both use feature distance vs training reference in <font face='Courier'>ood_stats.npz</font>. "
        "Bands: &lt;0.90 LOW, 0.90–0.99 MEDIUM, ≥0.99 HIGH. Missing stats → Not available (neutral).",
        s["body"],
    ))
    story.append(Paragraph("10.3 Grad-CAM", s["h2"]))
    story.append(Paragraph(
        "Heatmap on ResNet18 layer4 of the image branch only — not the clinical MLP, not the lesion map. "
        "Shown on Explainability tab and PDF when available.",
        s["body"],
    ))
    story.append(Spacer(1, 2 * mm))
    story.append(fig_row([
        (FIGS / "fundus.jpg", "Input fundus"),
        (FIGS / "gradcam_overlay.jpg", "Grad-CAM (where AI looked)"),
        (FIGS / "lesion_overlay.jpg", "Lesion overlay (separate)"),
    ], s, cell_w=55 * mm, max_h=44 * mm))
    story.append(Paragraph("Figure: Grad-CAM vs lesion overlay — different signals; do not conflate them when revising UI copy.", s["cap"]))
    story.append(PageBreak())

    # ========== 11 ==========
    story.append(Paragraph("11. Triage decision rules", s["h1"]))
    story.append(Paragraph(
        "First matching rule wins. Default: <font face='Courier'>triage.use_referable_probability: true</font>, "
        "threshold 0.5, referable_grade_min 2.",
        s["body"],
    ))
    rows = [[Paragraph("Order", s["th"]), Paragraph("Decision", s["th"]), Paragraph("When", s["th"])]] + [
        [Paragraph(str(i), s["td"]), Paragraph(d, s["td"]), Paragraph(w, s["td"])]
        for i, d, w in [
            (1, "RECAPTURE", "Quality BAD or status REJECT"),
            (2, "HUMAN REVIEW", "Uncertainty / OOD / domain HIGH"),
            (3, "HUMAN REVIEW", "Quality BORDERLINE or uncertainty/OOD/domain MEDIUM"),
            (4, "REFER TO OPHTHALMOLOGIST", "P(referable) ≥ 0.5 and lesion evidence ≠ WEAK"),
            (5, "HUMAN REVIEW", "P(referable) ≥ 0.5 but evidence WEAK"),
            (6, "HUMAN REVIEW", "Argmax grade ≥ 2 but P(referable) &lt; 0.5"),
            (7, "ROUTINE FOLLOW-UP", "P(referable) &lt; 0.5 (and nothing above fired)"),
        ]
    ]
    story.append(table(rows, [16 * mm, 52 * mm, 110 * mm]))
    story.append(Spacer(1, 3 * mm))
    story.append(warnbox(
        "<b>ROUTINE FOLLOW-UP is not clearance.</b> It only means referral rules did not fire for this image. "
        "Care still requires clinical oversight. If you change thresholds, re-smoke triage tests "
        "(<font face='Courier'>tests/test_referable_and_tta.py</font>).",
        s,
    ))
    story.append(PageBreak())

    # ========== 12 ==========
    story.append(Paragraph("12. Locked evaluation &amp; performance", s["h1"]))
    story.append(Paragraph(
        "Source of truth: locked APTOS stratified hold-out (15%, seed 42, n=550) via "
        "<font face='Courier'>scripts/tools/run_locked_evaluation.py</font> → "
        "<font face='Courier'>outputs/external_metrics.json</font>. About page / "
        "<font face='Courier'>GET /api/evaluation</font> expose point estimates (Wilson CIs when enriched).",
        s["body"],
    ))
    story.append(Paragraph("12.1 Default model — grading_fusion.pth", s["h2"]))
    rows = [[Paragraph("Metric", s["th"]), Paragraph("Value", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"])]
        for a, b in [
            ("Accuracy", "79.27%"),
            ("Cohen’s κ (quadratic)", "0.8503"),
            ("Referable DR sensitivity (grade ≥ 2)", "0.8789"),
            ("Referable DR specificity", "0.9419"),
        ]
    ]
    story.append(table(rows, [100 * mm, 78 * mm]))
    story.append(Paragraph("12.2 Opt-in weighted model — grading_fusion_weighted.pth", s["h2"]))
    rows = [[Paragraph("Metric", s["th"]), Paragraph("Value", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"])]
        for a, b in [
            ("Accuracy", "80.36%"),
            ("Cohen’s κ (quadratic)", "0.8659"),
            ("Referable sensitivity", "0.8475"),
            ("Referable specificity", "0.9602"),
        ]
    ]
    story.append(table(rows, [100 * mm, 78 * mm]))
    story.append(Paragraph("12.3 Per-class recall (default model, locked hold-out)", s["h2"]))
    rows = [[Paragraph("Class", s["th"]), Paragraph("Support", s["th"]), Paragraph("Precision", s["th"]),
            Paragraph("Recall", s["th"]), Paragraph("F1", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"]), Paragraph(c, s["td"]), Paragraph(d, s["td"]), Paragraph(e, s["td"])]
        for a, b, c, d, e in [
            ("0 No DR", "271", "0.970", "0.967", "0.969"),
            ("1 Mild", "56", "0.523", "0.607", "0.562"),
            ("2 Moderate", "150", "0.774", "0.687", "0.728"),
            ("3 Severe", "29", "0.325", "0.448", "0.377"),
            ("4 PDR", "44", "0.571", "0.545", "0.558"),
        ]
    ]
    story.append(table(rows, [32 * mm, 28 * mm, 35 * mm, 35 * mm, 35 * mm]))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("12.4 Other checks", s["h2"]))
    story.append(bullets([
        "APTOS processed test: Acc 77.8%, κ 0.850",
        "ONNX vs PyTorch argmax parity: 96.9% on 32 images (ONNX off by default)",
        "Messidor: blocked — no verified official labels",
        "Engineering tests: 79 passed as of 2026-11-16 cycle (not clinical validation)",
    ], s))
    story.append(callout(
        "<b>Weakest classes.</b> Mild (1) and Severe (3) are hardest on this hold-out. "
        "When revising loss/weights/ordinal penalty, watch referable sens/spec — screening priority.",
        s,
    ))
    story.append(PageBreak())

    # ========== 13 ==========
    story.append(Paragraph("13. Website surfaces &amp; operator flow", s["h1"]))
    story.append(Paragraph("13.1 Sidebar pages", s["h2"]))
    rows = [[Paragraph("Page", s["th"]), Paragraph("Purpose", s["th"])]] + [
        [Paragraph(a, s["td"]), Paragraph(b, s["td"])]
        for a, b in [
            ("Dashboard", "Counts, recent screenings, hold-out banner if metrics file present"),
            ("New Screening", "4-step wizard: Patient → Image → Analysis → Results"),
            ("History", "Search, open, PDF, CSV export, delete record+artifacts"),
            ("Audit", "Append-only screen/delete events (no names/notes)"),
            ("Monitoring", "Local PSI drift on last 50 vs previous 50 (research only)"),
            ("Test Samples", "Bundled grade_0…4 + invalid negatives"),
            ("About", "Disclaimer, model status, optional API key paste, evaluation numbers"),
        ]
    ]
    story.append(table(rows, [38 * mm, 140 * mm]))
    story.append(Spacer(1, 3 * mm))
    story.append(fig_row([
        (SHOTS / "01_dashboard.png", "Dashboard"),
        (SHOTS / "05_history.png", "History"),
        (SHOTS / "04_samples.png", "Test Samples"),
    ], s, cell_w=55 * mm, max_h=36 * mm))
    story.append(Paragraph("Figure: operator-facing pages for day-to-day revision smoke tests.", s["cap"]))
    story.append(Paragraph("13.2 Results UI cards &amp; tabs", s["h2"]))
    story.append(bullets([
        "Cards: DR grade, P(referable), Confidence/uncertainty, Image quality, OOD/Domain.",
        "Tabs: Overview | Lesions &amp; anatomy | Explainability | Probabilities.",
        "Batch API exists (≤32 images) — SPA UI for batches is only partially complete.",
    ], s))
    story.append(PageBreak())

    # ========== 14 ==========
    story.append(Paragraph("14. Storage, APIs, security &amp; config", s["h1"]))
    story.append(Paragraph("14.1 Persistence", s["h2"]))
    story.append(bullets([
        "SQLite: <font face='Courier'>data/db/screenings.db</font> (WAL); batch jobs in batches.db",
        "Artifacts: <font face='Courier'>outputs/screenings/&lt;id&gt;/</font>",
        "PDFs: <font face='Courier'>outputs/reports/</font>",
        "Audit: <font face='Courier'>outputs/audit/screenings.jsonl</font>",
        "Cleanup helper: <font face='Courier'>scripts/tools/cleanup_outputs.py</font>",
    ], s))
    story.append(Paragraph("14.2 Security (research demo defaults)", s["h2"]))
    story.append(bullets([
        "Loopback demo: API key optional unless RETINASCAN_API_KEY / require_api_key / non-loopback bind.",
        "Non-loopback bind without key → protected APIs 401.",
        "hmac.compare_digest for key compare; CSP + X-Frame-Options DENY + nosniff headers.",
        "PDF/artifact path confinement; inference lock on singleton models.",
        "Optional PHI encryption for name/notes; patient_id stays plaintext for search.",
        "Do not store real PHI without access control and encryption.",
    ], s))
    story.append(Paragraph("14.3 Config keys that matter when revising", s["h2"]))
    story.append(Paragraph(
        "<font face='Courier'>triage.*</font>, <font face='Courier'>grading.checkpoint</font>, "
        "<font face='Courier'>grading.tta</font>, <font face='Courier'>grading.ensemble</font>, "
        "<font face='Courier'>grading.use_onnx</font>, <font face='Courier'>quality.*</font> thresholds, "
        "<font face='Courier'>security.*</font>, upload limits. YAML <font face='Courier'>disclaimer:</font> "
        "block is <b>not</b> what API/PDF print — live text is <font face='Courier'>DISCLAIMER</font> in constants.py.",
        s["body"],
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(fig_row([
        (SHOTS / "06_about.png", "About — status &amp; metrics"),
        (SHOTS / "05_history.png", "History — CSV / PDF / delete"),
    ], s, cell_w=80 * mm, max_h=40 * mm))
    story.append(PageBreak())

    # ========== 15 ==========
    story.append(Paragraph("15. Training, options &amp; revision checklist", s["h1"]))
    story.append(Paragraph("15.1 Training sketch", s["h2"]))
    story.append(bullets([
        "Locked split: <font face='Courier'>configs/splits.yaml</font> → outputs/locked_holdout.csv",
        "Weighted trainer: <font face='Courier'>scripts/train/train_grading_fusion_weighted.py --class-weights auto</font>",
        "Optional ordinal penalty; smoke: --max-epochs 1 --max-samples 64",
        "After model change: recompute OOD stats; run locked evaluation; refresh About metrics",
        "Use --overwrite-main only intentionally (replaces grading_fusion.pth)",
    ], s))
    story.append(Paragraph("15.2 Completion snapshot (engineering cycle)", s["h2"]))
    story.append(bullets([
        "Tier 1 security/hardening items: complete and verified",
        "Referable probability triage, CSV, audit, delete, Wilson CI: complete",
        "TTA/ensemble: implemented, default off, no hold-out delta claimed until re-eval",
        "Batch screening: API partial; no full SPA UI",
        "Blocked/rejected: Messidor labels, NV masks, RETFound backbone (would invalidate locked metrics), default INT8 ONNX, FDA claims",
    ], s))
    story.append(Paragraph("15.3 Revision checklist (print this)", s["h2"]))
    story.append(numbered([
        "Decide goal: referable sensitivity vs accuracy/κ vs latency.",
        "Change only one major knob at a time (checkpoint, triage threshold, TTA, ensemble).",
        "Recompute <font face='Courier'>ood_stats.npz</font> if grading features change.",
        "Run <font face='Courier'>python scripts/tools/run_locked_evaluation.py</font>.",
        "Run <font face='Courier'>pytest tests/ -q</font> and <font face='Courier'>smoke_screen.py</font>.",
        "Smoke the website: good fundus, invalid sample (expect RECAPTURE), borderline case.",
        "Confirm PDF + overlays still generate; check About metrics banner.",
        "Update EVALUATION_SNAPSHOT.md / this handbook numbers if hold-out changed.",
        "Never silently claim clinical/regulatory readiness.",
    ], s))
    story.append(Spacer(1, 4 * mm))
    story.append(callout(
        "<b>One-line builder summary.</b> RetinaScan AI takes patient fields + one fundus photo, "
        "runs quality → clinical features → EvidenceAwareFusion grading → uncertainty/OOD → Grad-CAM → "
        "rule-based triage, then stores overlays, PDF, SQLite, and audit. Default model ~79% accuracy / "
        "κ 0.85 / referable sens 0.88 on the locked APTOS hold-out — research metrics only.",
        s,
    ))
    story.append(Spacer(1, 5 * mm))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceBefore=2, spaceAfter=4))
    story.append(Paragraph(
        "End of Technical Review Handbook · RetinaScan AI · Research screening tool · Not a medical device",
        s["small"],
    ))

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="RetinaScan AI — Technical Project Review",
        author="RetinaScan AI",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
