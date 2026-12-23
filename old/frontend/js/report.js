function kv(rows) {
  return `<div class="kv">${rows
    .map(([k, v]) => `<div>${k}</div><div>${v ?? "Not available"}</div>`)
    .join("")}</div>`;
}

async function initReport() {
  document.getElementById("chrome").innerHTML = RetinaScan.renderHeader("history");
  const id = new URLSearchParams(location.search).get("id");
  if (!id) {
    document.getElementById("report-root").innerHTML = "<p>Missing screening ID.</p>";
    return;
  }
  const data = await RetinaScan.apiGet(`/api/screenings/${id}`);
  const r = data.result || {};
  const patient = r.patient || {};
  const grading = r.grading || {};
  const quality = r.quality || {};
  const lesions = r.lesions || {};
  const unc = r.uncertainty || {};
  const ood = r.ood || {};
  const domain = r.domain_shift || {};
  const xai = r.explainability || {};

  // Live images only exist on fresh screen responses; for history we show structured text + PDF
  document.getElementById("report-root").innerHTML = `
  <div class="report-sheet">
    <div class="report-hero">
      <h1>Diabetic Retinopathy Screening Report</h1>
      <div class="report-meta">
        <span>Screening ID: <strong>${data.screening_id}</strong></span>
        <span>Generated: ${data.created_at || r.timestamp_utc || "Not available"}</span>
        <span>Model: ${r.model_version || "Not available"}</span>
      </div>
    </div>
    <div class="report-body">
      <div class="decision ${RetinaScan.decisionClass(data.decision || r.decision)}">
        <strong>${data.decision || r.decision || "Not available"}</strong>
        <div>${r.decision_reason || ""}</div>
      </div>

      <section class="report-section">
        <h2>1. Patient Information</h2>
        ${kv([
          ["Patient ID", data.patient_id || patient.patient_id],
          ["Name", data.patient_name || patient.patient_name || "Not provided"],
          ["Age", data.age ?? patient.age ?? "Not provided"],
          ["Gender", data.gender || patient.gender || "Not provided"],
          ["Clinical notes", patient.clinical_notes || "None"],
        ])}
      </section>

      <section class="report-section">
        <h2>2. AI DR Severity Classification</h2>
        ${kv([
          ["Predicted grade", grading.grade != null ? `Level ${grading.grade} — ${grading.grade_name}` : data.grade_name],
          ["Referable DR (grade ≥ 2)", r.referable_dr ? "Yes" : "No"],
          ["Confidence", unc.confidence != null ? `${(unc.confidence * 100).toFixed(1)}%` : data.confidence != null ? `${(data.confidence * 100).toFixed(1)}%` : "Not available"],
          ["Uncertainty", unc.uncertainty_level || "Not available"],
          ["Interpretation", r.grade_description || "Not available"],
        ])}
        <div style="margin-top:1rem">${RetinaScan.probBars(grading.probabilities, grading.grade ?? data.grade)}</div>
      </section>

      <section class="report-section">
        <h2>3. Image Quality</h2>
        ${kv([
          ["Overall", quality.overall != null ? `${quality.overall}% (${quality.label || ""})` : data.quality],
          ["Status", quality.status || "Not available"],
          ["Focus", quality.focus],
          ["Illumination", quality.illumination],
          ["FOV", quality.fov],
          ["Contrast", quality.contrast],
          ["Plausibility", quality.plausibility_reason || "Not available"],
        ])}
      </section>

      <section class="report-section">
        <h2>4. Lesion Findings</h2>
        ${kv([
          ["Microaneurysms", lesions.microaneurysms],
          ["Hemorrhages", lesions.hemorrhages],
          ["Exudates", lesions.exudates],
          ["Neovascularization", lesions.neovascularization || "Not available"],
          ["Total lesions", lesions.total_lesions],
          ["Evidence strength", lesions.evidence],
          ["NV note", lesions.neovascularization_note || "Not available"],
        ])}
      </section>

      <section class="report-section">
        <h2>5. Distribution Checks & Explainability</h2>
        ${kv([
          ["OOD level", ood.level],
          ["OOD score", ood.score != null ? Number(ood.score).toFixed(3) : "Not available"],
          ["Domain shift", domain.level],
          ["Grad-CAM", xai.available ? xai.method : "Not available in stored history snapshot"],
          ["XAI note", xai.note || "Open a fresh screening to view Grad-CAM overlays in the UI. PDF retains embedded visuals."],
        ])}
      </section>

      <section class="report-section">
        <h2>6. Recommended Next Steps</h2>
        <p>${r.decision_reason || "Not available"}</p>
        <p style="color:var(--muted);font-size:0.9rem">Final clinical decisions must be made by a qualified clinician.</p>
      </section>

      <section class="report-section">
        <h2>7. Documents</h2>
        <a class="btn teal" href="/api/screenings/${data.screening_id}/pdf">Download PDF Report</a>
        <a class="btn secondary" href="/screening.html" style="margin-left:0.5rem">New Screening</a>
      </section>

      <div class="disclaimer">${r.disclaimer || ""}</div>
    </div>
  </div>`;
}

initReport().catch((e) => {
  document.getElementById("report-root").innerHTML = `<p>${e.message}</p>`;
});
