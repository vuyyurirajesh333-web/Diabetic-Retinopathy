"""Convert a project Markdown document to a simple PDF.

Usage:
  python scripts/tools/md_report_to_pdf.py [INPUT.md] [OUTPUT.pdf]
Defaults to the competitive analysis report when no args are given.
"""
from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    md_path = root / (
        sys.argv[1] if len(sys.argv) > 1 else "PROJECT_COMPETITIVE_ANALYSIS_AND_INNOVATION_REPORT.md"
    )
    if not md_path.is_absolute():
        md_path = root / md_path
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else md_path.with_suffix(".pdf")
    if not out.is_absolute():
        out = root / out
    md = md_path.read_text(encoding="utf-8")

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], fontSize=16, spaceAfter=12, alignment=TA_CENTER)
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=12, spaceBefore=12, spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=10, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("B", parent=styles["Normal"], fontSize=8.5, leading=11)
    mono = ParagraphStyle("M", parent=styles["Code"], fontSize=6.5, leading=8)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    story = []
    in_code = False
    code_buf: list[str] = []

    def esc(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    for line in md.splitlines():
        if line.startswith("```"):
            if in_code:
                story.append(Preformatted("\n".join(code_buf)[:4000], mono))
                code_buf = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(line[:220])
            continue
        if line.startswith("# "):
            story.append(Paragraph(esc(line[2:]), title_style))
        elif line.startswith("## "):
            story.append(Paragraph(esc(line[3:]), h1))
        elif line.startswith("### "):
            story.append(Paragraph(esc(line[4:]), h2))
        elif line.strip() == "---":
            story.append(Spacer(1, 6))
        elif line.strip():
            story.append(Paragraph(esc(line.replace("**", ""))[:2500], body))
            story.append(Spacer(1, 1))

    doc.build(story)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
