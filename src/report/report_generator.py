import cv2
import numpy as np
from src.quality.quality_assessment import assess_image
from src.grading.ordinal import grade_with_ordinal
from src.lesions.lesion_analysis import analyze_lesions
from src.segmentation.retinal_structure import analyze_retinal_structure
from src.explainability.explainability import run_explainability_analysis
from src.triage.triage import run_triage
from src.quality.utils import load_image, resize_image


def generate_clinical_report(image_path: str) -> str:
    """
    Run the full pipeline and generate a formatted clinical report.
    Returns the report as a string.
    """
    # Load image
    img = resize_image(load_image(image_path))

    # 1. Image Quality
    quality = assess_image(image_path)
    quality_focus = quality.focus
    quality_illum = quality.illumination
    quality_fov = quality.fov
    quality_status = "✓ GRADEABLE" if quality.status == "ACCEPT" else "✗ UNGRADEABLE"

    # 2. DR Assessment
    grading = grade_with_ordinal(img)
    dr_grade = grading["grade"]
    dr_grade_name = grading["grade_name"]
    probs = grading["probabilities"]
    confidence = probs[dr_grade]
    # Uncertainty (from probs)
    from src.uncertainty.uncertainty import uncertainty_from_probabilities
    unc = uncertainty_from_probabilities(probs)
    uncertainty_level = unc["uncertainty_level"]
    # OOD score (use the image, not the grading dictionary)
    from src.ood_detection.ood import compute_ood_score, ood_level
    ood_score = compute_ood_score(img)   # <-- FIX: use img, not grading["img"]
    ood_level_str = ood_level(ood_score)

    referable = "YES" if dr_grade >= 2 else "NO"

    # 3. Clinical Evidence (lesions)
    lesions = analyze_lesions(img)
    ma_total = lesions.microaneurysms.total
    he_total = lesions.hemorrhages.total
    ex_total = lesions.exudates.total
    nv_total = lesions.neovascularization.total

    # 4. Anatomical Distribution
    # Get region mapper from retinal structure
    structure = analyze_retinal_structure(img)
    region_mapper = structure["region_mapper"]
    # Get lesion mask
    from src.explainability.explainability import get_combined_lesion_mask
    lesion_mask = get_combined_lesion_mask(img)

    region_counts = {"superior-temporal": 0, "inferior-temporal": 0,
                     "superior-nasal": 0, "inferior-nasal": 0, "unknown": 0}
    if region_mapper is not None:
        # Iterate over pixels where lesion mask is true
        ys, xs = np.where(lesion_mask > 0)
        for x, y in zip(xs, ys):
            region = region_mapper(x, y)
            region_counts[region] += 1
    # Simplify: count distinct lesions? For simplicity, we count pixels; acceptable for demo.
    # Alternatively, we could count connected components per region, but this is fine.

    # 5. Explanation Overlap
    explain = run_explainability_analysis(img)
    overlap = explain["consistency"]["iou"]  # IoU between gradcam and lesions

    # 6. Triage
    triage_result = run_triage(image_path)  # calls full pipeline again; inefficient but okay for demo
    triage_decision = triage_result["decision"]

    # Format report
    report = []
    report.append("=" * 40)
    report.append("      DIABETIC RETINOPATHY")
    report.append("         AI SCREENING")
    report.append("=" * 40)
    report.append("")
    report.append("IMAGE QUALITY")
    report.append("-" * 40)
    report.append(f"Focus             {quality_focus:.0f}%")
    report.append(f"Illumination      {quality_illum:.0f}%")
    report.append(f"FOV               {quality_fov:.0f}%")
    report.append("")
    report.append(f"Status: {quality_status}")
    report.append("")
    report.append("DR ASSESSMENT")
    report.append("-" * 40)
    report.append(f"Predicted Grade: LEVEL {dr_grade} ({dr_grade_name})")
    report.append(f"Referable DR:    {referable}")
    report.append("")
    report.append(f"Confidence:      {confidence*100:.0f}%")
    report.append(f"Uncertainty:     {uncertainty_level}")
    report.append(f"OOD Score:       {ood_level_str}")
    report.append("")
    report.append("CLINICAL EVIDENCE")
    report.append("-" * 40)
    report.append(f"Microaneurysms:    {ma_total}")
    report.append(f"Hemorrhages:        {he_total}")
    report.append(f"Exudates:           {ex_total}")
    report.append(f"Neovascularization: {'Yes' if nv_total > 0 else 'No'}")
    report.append("")
    report.append("ANATOMICAL DISTRIBUTION")
    report.append("-" * 40)
    report.append(f"Superior-temporal:  {region_counts['superior-temporal']} lesions (pixels)")
    report.append(f"Inferior-temporal:  {region_counts['inferior-temporal']} lesions (pixels)")
    report.append(f"Superior-nasal:     {region_counts['superior-nasal']} lesions (pixels)")
    report.append(f"Inferior-nasal:     {region_counts['inferior-nasal']} lesions (pixels)")
    report.append("")
    report.append("EXPLANATION")
    report.append("-" * 40)
    report.append("Original | Grad-CAM | Lesion Map")  # visual not included in text
    report.append(f"Evidence overlap: {overlap*100:.0f}%")
    report.append("")
    report.append("TRIAGE")
    report.append("-" * 40)
    report.append(f"        {triage_decision.upper()}")
    report.append("")
    report.append("AI ASSISTED — NOT A FINAL DIAGNOSIS")
    report.append("=" * 40)

    return "\n".join(report)