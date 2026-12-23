"""PDF report must survive clinical text that looks like XML."""
from __future__ import annotations

from pathlib import Path

from src.report.pdf_report import generate_pdf_report


def test_generate_pdf_report_survives_lt_in_clinical_notes(tmp_path: Path):
    out = tmp_path / "report.pdf"
    result = {
        "screening_id": "RS-PDF-LT",
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "patient": {
            "patient_id": "P-1",
            "clinical_notes": "HbA1c < 7",
        },
        "grading": {"available": False},
        "quality": {},
        "lesions": {},
        "decision": "ROUTINE SCREENING",
        "decision_reason": "No referable signs",
    }
    path = generate_pdf_report(result, output_path=str(out))
    written = Path(path)
    assert written.is_file()
    assert written.stat().st_size > 0
    assert written.is_absolute()


def test_default_pdf_path_is_under_project_root(tmp_path: Path, monkeypatch):
    import src.report.pdf_report as pdf_mod

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(pdf_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pdf_mod, "REPORT_DIR", tmp_path / "outputs" / "reports")
    result = {
        "screening_id": "RS-PDF-ROOT",
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "patient": {"patient_id": "P-1"},
        "grading": {"available": False},
        "quality": {},
        "lesions": {},
        "decision": "ROUTINE SCREENING",
        "decision_reason": "No referable signs",
    }
    written = Path(generate_pdf_report(result))
    expected_dir = (tmp_path / "outputs" / "reports").resolve()
    assert written.is_file()
    assert written.is_absolute()
    assert written.parent == expected_dir
    assert written.name == "RS-PDF-ROOT.pdf"
    assert not (elsewhere / "outputs").exists()
