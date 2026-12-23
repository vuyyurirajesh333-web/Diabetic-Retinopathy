let step = 1;
let selectedFile = null;
let selectedSample = null;
let previewUrl = null;
let lastResult = null;

function setStep(n) {
  step = n;
  document.querySelectorAll("[data-step-panel]").forEach((el) => {
    el.style.display = Number(el.dataset.stepPanel) === n ? "block" : "none";
  });
  document.querySelectorAll(".step").forEach((el) => {
    const s = Number(el.dataset.step);
    el.classList.toggle("active", s === n);
    el.classList.toggle("done", s < n);
  });
}

function showPreview(fileOrUrl, isUrl = false) {
  const img = document.getElementById("preview");
  const zone = document.getElementById("upload-zone");
  if (previewUrl && !isUrl) URL.revokeObjectURL(previewUrl);
  if (isUrl) {
    img.src = fileOrUrl;
    previewUrl = null;
  } else {
    previewUrl = URL.createObjectURL(fileOrUrl);
    img.src = previewUrl;
  }
  img.style.display = "block";
  zone.querySelector(".hint").textContent = "Image ready for analysis";
}

function renderResult(data) {
  lastResult = data;
  const box = document.getElementById("decision-box");
  box.className = `decision ${RetinaScan.decisionClass(data.decision)}`;
  box.innerHTML = `<strong>${data.decision || "Not available"}</strong>
    <div>${data.decision_reason || ""}</div>
    <div style="margin-top:0.45rem;color:#5d6b7c;font-size:0.85rem">Screening ID: ${data.screening_id}</div>`;

  document.getElementById("m-grade").textContent =
    data.grading?.grade != null ? `${data.grading.grade} · ${data.grading.grade_name}` : "Unavailable";
  document.getElementById("m-conf").textContent =
    data.uncertainty?.confidence != null ? `${(data.uncertainty.confidence * 100).toFixed(1)}%` : "N/A";
  document.getElementById("m-quality").textContent =
    data.quality?.overall != null ? `${data.quality.overall}%` : "N/A";
  document.getElementById("m-ood").textContent = `${data.ood?.level || "N/A"} / ${data.domain_shift?.level || "N/A"}`;

  document.getElementById("prob-panel").innerHTML = RetinaScan.probBars(
    data.grading?.probabilities,
    data.grading?.grade
  );

  const imgs = data.images || {};
  const grid = document.getElementById("visual-grid");
  const entries = [
    ["Fundus", imgs.fundus],
    ["Lesion overlay", imgs.lesion_overlay],
    ["Vessel overlay", imgs.vessel_overlay],
    ["Grad-CAM attribution", imgs.gradcam_overlay],
  ];
  grid.innerHTML = entries
    .map(
      ([title, src]) => `<figure class="img-card">
      ${src ? `<img src="${src}" alt="${title}">` : `<div style="padding:2rem;color:#fff">Not available</div>`}
      <figcaption>${title}</figcaption>
    </figure>`
    )
    .join("");

  const lesions = data.lesions || {};
  document.getElementById("lesion-table").innerHTML = `
    <tr><td>Microaneurysms</td><td>${lesions.microaneurysms ?? "Not available"}</td></tr>
    <tr><td>Hemorrhages</td><td>${lesions.hemorrhages ?? "Not available"}</td></tr>
    <tr><td>Exudates</td><td>${lesions.exudates ?? "Not available"}</td></tr>
    <tr><td>Neovascularization</td><td>${lesions.neovascularization ?? "Not available"}</td></tr>
    <tr><td>Total lesions</td><td>${lesions.total_lesions ?? "Not available"}</td></tr>
    <tr><td>Evidence</td><td>${lesions.evidence ?? "Not available"}</td></tr>`;

  document.getElementById("disclaimer-result").textContent = data.disclaimer || "";
  document.getElementById("open-report").href = `/report.html?id=${data.screening_id}`;
  document.getElementById("pdf-link").href = data.report_url || `#`;
}

async function runAnalysis() {
  const loader = document.getElementById("loader");
  loader.classList.add("show");
  try {
    const fd = new FormData();
    fd.append("patient_id", document.getElementById("patient_id").value.trim());
    fd.append("patient_name", document.getElementById("patient_name").value.trim());
    fd.append("age", document.getElementById("age").value || "");
    fd.append("gender", document.getElementById("gender").value || "");
    fd.append("screening_date", document.getElementById("screening_date").value || "");
    fd.append("clinical_notes", document.getElementById("clinical_notes").value || "");

    let data;
    if (selectedSample) {
      fd.append("sample_id", selectedSample);
      data = await RetinaScan.apiForm("/api/screen/sample", fd);
    } else if (selectedFile) {
      fd.append("file", selectedFile);
      data = await RetinaScan.apiForm("/api/screen", fd);
    } else {
      throw new Error("Please upload an image or choose a sample.");
    }
    renderResult(data);
    setStep(4);
    RetinaScan.toast("Screening complete");
  } catch (e) {
    RetinaScan.toast(e.message || "Analysis failed");
  } finally {
    loader.classList.remove("show");
  }
}

async function loadSamples() {
  const data = await RetinaScan.apiGet("/api/samples");
  const box = document.getElementById("sample-grid");
  box.innerHTML = "";
  (data.items || [])
    .filter((x) => !x.category.includes("invalid"))
    .slice(0, 12)
    .forEach((item) => {
      const el = document.createElement("div");
      el.className = "sample-item";
      el.innerHTML = `<img src="${item.url}" alt="${item.name}"><span>${item.category}<br>${item.name}</span>`;
      el.onclick = () => {
        document.querySelectorAll(".sample-item").forEach((n) => n.classList.remove("selected"));
        el.classList.add("selected");
        selectedSample = item.id;
        selectedFile = null;
        showPreview(item.url, true);
      };
      box.appendChild(el);
    });
}

function init() {
  document.getElementById("chrome").innerHTML = RetinaScan.renderHeader("screening");
  document.getElementById("screening_date").value = new Date().toISOString().slice(0, 10);
  setStep(1);
  loadSamples().catch(console.error);

  document.getElementById("to-step-2").onclick = () => {
    if (!document.getElementById("patient_id").value.trim()) {
      RetinaScan.toast("Patient ID is required");
      return;
    }
    setStep(2);
  };
  document.getElementById("back-1").onclick = () => setStep(1);
  document.getElementById("to-step-3").onclick = () => {
    if (!selectedFile && !selectedSample) {
      RetinaScan.toast("Upload a fundus image or select a sample");
      return;
    }
    setStep(3);
    runAnalysis();
  };
  document.getElementById("new-screening").onclick = () => location.reload();

  const input = document.getElementById("file-input");
  const zone = document.getElementById("upload-zone");
  input.onchange = () => {
    const f = input.files?.[0];
    if (!f) return;
    selectedFile = f;
    selectedSample = null;
    document.querySelectorAll(".sample-item").forEach((n) => n.classList.remove("selected"));
    showPreview(f);
  };
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag");
    const f = e.dataTransfer.files?.[0];
    if (!f) return;
    selectedFile = f;
    selectedSample = null;
    showPreview(f);
  });
}

init();
