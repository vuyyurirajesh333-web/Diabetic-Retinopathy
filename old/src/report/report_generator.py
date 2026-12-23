"""Text + PDF clinical report generation."""
from src.core.pipeline import run_screening
from src.report.pdf_report import generate_pdf_report


def generate_clinical_report(image_path: str) -> str:
    """Generate a plain-text summary (PDF is preferred for clinical use)."""
    result = run_screening(image_path=image_path, include_gradcam=True)
    grading = result["grading"]
    quality = result["quality"]
    lesions = result["lesions"]
    lines = [
        "RetinaScan AI — Diabetic Retinopathy Screening Summary",
        "=" * 56,
        f"Screening ID: {result['screening_id']}",
        f"Timestamp:    {result['timestamp_utc']}",
        "",
        "IMAGE QUALITY",
        f"  Overall: {quality['overall']}% ({quality['label']})  Status: {quality['status']}",
        "",
        "DR ASSESSMENT",
    ]
    if grading.get("available"):
        lines += [
            f"  Grade: {grading['grade']} ({grading['grade_name']})",
            f"  Confidence: {result['uncertainty']['confidence']*100:.1f}%",
            f"  Uncertainty: {result['uncertainty']['uncertainty_level']}",
        ]
    else:
        lines.append(f"  Unavailable: {grading.get('error')}")
    lines += [
        f"  OOD: {result['ood']['level']}",
        f"  Domain shift: {result['domain_shift']['level']}",
        "",
        "LESIONS",
        f"  MA: {lesions['microaneurysms']}  HE: {lesions['hemorrhages']}  EX: {lesions['exudates']}",
        f"  Neovascularization: {lesions['neovascularization']}",
        f"  Evidence: {lesions['evidence']}",
        "",
        f"TRIAGE: {result['decision']}",
        f"  {result['decision_reason']}",
        "",
        result["disclaimer"],
    ]
    return "\n".join(lines)


def generate_pdf_clinical_report(image_path: str, output_path: str | None = None) -> str:
    result = run_screening(image_path=image_path, include_gradcam=True)
    return generate_pdf_report(result, output_path=output_path)
