(() => {
  const state = {
    view: "dashboard",
    step: 1,
    file: null,
    fileName: null,
    result: null,
    disclaimer: "",
    historyOpenId: null,
  };

  let viewToken = 0;

  const $ = (sel, el = document) => el.querySelector(sel);
  const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showLoader(text = "Working…") {
    const loader = $("#loader");
    $("#loader-text").textContent = text;
    loader.classList.add("show");
    loader.setAttribute("aria-busy", "true");
  }
  function hideLoader() {
    const loader = $("#loader");
    loader.classList.remove("show");
    loader.setAttribute("aria-busy", "false");
  }

  function showError(msg) {
    const banner = $("#app-banner");
    const text = $("#app-banner-text");
    if (!banner || !text) return;
    text.textContent = msg || "Something went wrong.";
    banner.classList.remove("hidden");
  }

  function clearError() {
    const banner = $("#app-banner");
    const text = $("#app-banner-text");
    if (text) text.textContent = "";
    if (banner) banner.classList.add("hidden");
  }

  function stillCurrent(token) {
    return token == null || token === viewToken;
  }

  function emptyState({ icon, title, body }) {
    return `<div class="empty-state" role="status">
      <div class="empty-state-icon" aria-hidden="true">${escapeHtml(icon)}</div>
      <h3>${escapeHtml(title)}</h3>
      <p>${escapeHtml(body)}</p>
    </div>`;
  }

  function setSidebarOpen(open) {
    const app = $(".app");
    const backdrop = $("#sidebar-backdrop");
    const toggle = $("#sidebar-toggle");
    if (!app || !backdrop || !toggle) return;
    app.classList.toggle("sidebar-open", open);
    backdrop.hidden = !open;
    toggle.setAttribute("aria-expanded", open ? "true" : "false");
    toggle.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  }

  const API_KEY_STORAGE = "retinascan_api_key";

  function storedApiKey() {
    try {
      return (localStorage.getItem(API_KEY_STORAGE) || "").trim();
    } catch (_) {
      return "";
    }
  }

  function apiHeaders(extra) {
    const headers = new Headers(extra || {});
    const key = storedApiKey();
    if (key && !headers.has("X-API-Key")) headers.set("X-API-Key", key);
    return headers;
  }

  async function api(path, options = {}) {
    const res = await fetch(path, { ...options, headers: apiHeaders(options.headers) });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const j = await res.json();
        detail = j.detail || JSON.stringify(j);
      } catch (_) {}
      throw new Error(detail);
    }
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) return res.json();
    return res;
  }

  async function openWithApiKey(url) {
    const res = await fetch(url, { headers: apiHeaders() });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const j = await res.json();
        detail = j.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    const objectUrl = URL.createObjectURL(await res.blob());
    window.open(objectUrl, "_blank", "noopener");
  }

  function hydrateProtectedImages(root) {
    if (!storedApiKey() || !root) return;
    root.querySelectorAll("img").forEach((img) => {
      const src = img.getAttribute("src") || "";
      if (!src.startsWith("/api/")) return;
      fetch(src, { headers: apiHeaders() })
        .then((res) => (res.ok ? res.blob() : null))
        .then((blob) => {
          if (blob) img.src = URL.createObjectURL(blob);
        })
        .catch(() => {});
    });
  }

  function setView(view) {
    const token = ++viewToken;
    state.view = view;
    clearError();
    $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    $$(".view").forEach((v) => v.classList.add("hidden"));
    const page = $(`#view-${view}`);
    if (page) page.classList.remove("hidden");
    const titles = {
      dashboard: "Clinical Dashboard",
      screening: "New Screening",
      history: "Screening History",
      audit: "Audit log",
      monitoring: "Monitoring",
      samples: "Test Samples",
      about: "About & Models",
    };
    $("#page-title").textContent = titles[view] || "RetinaScan AI";
    if (view === "dashboard") loadDashboard(token);
    if (view === "history") {
      const search = $("#history-search");
      loadHistory(search ? search.value.trim() : "", token);
    }
    if (view === "audit") loadAudit(token);
    if (view === "monitoring") loadMonitoring(token);
    if (view === "samples") loadSamples("#sample-library", false, token);
    if (view === "about") loadAbout(token);
    if (view === "screening") {
      loadSamples("#screening-samples", true, token);
      setStep(state.step);
    }
  }

  function setStep(step) {
    state.step = step;
    $$("#wizard-steps .step").forEach((s) => {
      const n = Number(s.dataset.step);
      s.classList.toggle("active", n === step);
      s.classList.toggle("done", n < step);
    });
    ["1", "2", "3", "4"].forEach((n) => {
      const el = $(`#wiz-${n}`);
      if (!el) return;
      el.classList.toggle("hidden", Number(n) !== step);
    });
  }

  function decisionClass(decision = "") {
    const d = decision.toUpperCase();
    if (d.includes("REFER")) return "refer";
    if (d.includes("RECAPTURE")) return "recapture";
    if (d.includes("REVIEW")) return "review";
    return "routine";
  }

  function fmtPct(v) {
    if (v == null || Number.isNaN(Number(v))) return "Not available";
    return `${(Number(v) * (v <= 1 ? 100 : 1)).toFixed(1)}%`;
  }

  function fmtProbPct(v) {
    if (v == null || v === "" || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    const pct = n <= 1 ? n * 100 : n;
    return `${pct.toFixed(1)}%`;
  }

  function fmtScore(v, digits = 3) {
    if (v == null || v === "" || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function fmtWhen(value) {
    if (!value) return "—";
    return String(value).slice(0, 19).replace("T", " ");
  }

  const GRADE_LABELS = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"];

  function rawSource(lesions, anatomy, key) {
    const sources = lesions && lesions.sources && typeof lesions.sources === "object" ? lesions.sources : {};
    let value = sources[key];
    if ((value == null || value === "") && anatomy && typeof anatomy === "object") {
      if (key === "vessel") value = anatomy.vessel_source;
      else if (key === "disc") value = anatomy.disc_source;
      if ((value == null || value === "") && anatomy.sources && typeof anatomy.sources === "object") {
        value = anatomy.sources[key];
      }
    }
    if (value == null || value === "") return null;
    return value;
  }

  function sourceCell(lesions, anatomy, key) {
    const value = rawSource(lesions, anatomy, key);
    if (value == null) return "—";
    return `<span class="source-tag">${escapeHtml(value)}</span>`;
  }

  function reportIsDownloadable(result) {
    if (!result) return false;
    const url = result.report_url;
    const path = result.report_path;
    if (!url || url === "#") return false;
    if (path == null || String(path).trim() === "") return false;
    return true;
  }

  function setReportDownload(result) {
    const link = $("#download-pdf");
    if (!link) return;
    if (!reportIsDownloadable(result)) {
      link.removeAttribute("href");
      link.removeAttribute("target");
      link.setAttribute("aria-disabled", "true");
      link.setAttribute("aria-label", "PDF report is not available");
      link.classList.add("is-disabled");
      return;
    }
    link.href = result.report_url;
    link.target = "_blank";
    link.setAttribute("aria-label", "Download PDF report");
    link.removeAttribute("aria-disabled");
    link.classList.remove("is-disabled");
  }

  function nvEstimateSubline(result) {
    const lesions = result.lesions || {};
    const cf = result.clinical_features || (result.grading && result.grading.clinical_features) || {};
    const method = lesions.neovascularization_method ?? cf.neovascularization_method ?? null;
    const nvAvailable = lesions.neovascularization_available ?? cf.neovascularization_available;
    let count = cf.nv_count ?? lesions.nv_count ?? null;
    if (count == null) {
      if (typeof lesions.neovascularization === "number") count = lesions.neovascularization;
      else if (typeof cf.neovascularization === "number") count = cf.neovascularization;
    }
    const exposed =
      method != null ||
      count != null ||
      (nvAvailable !== undefined && nvAvailable !== null);
    if (!exposed) return "";

    const methodLabel = method || "unavailable";
    let countLabel;
    if (count != null && !Number.isNaN(Number(count))) countLabel = String(Number(count));
    else if (nvAvailable === false) countLabel = "not available";
    else countLabel = "—";

    return `<p class="sub nv-estimate-line">NV estimate: ${escapeHtml(countLabel)} (method: ${escapeHtml(methodLabel)})</p>`;
  }

  function renderResults(result, rootSel = "#results-root") {
    const root = $(rootSel);
    const g = result.grading || {};
    const q = result.quality || {};
    const u = result.uncertainty || {};
    const ood = result.ood || {};
    const domain = result.domain_shift || {};
    const lesions = result.lesions || {};
    const anatomy = result.anatomy || {};
    const patient = result.patient || {};
    const arts = result.artifact_paths || {};
    const nvLine = nvEstimateSubline(result);
    const eyeBit = patient.laterality ? ` · Laterality: ${escapeHtml(patient.laterality)}` : "";
    const encBit = patient.encounter_id ? ` · Encounter: ${escapeHtml(patient.encounter_id)}` : "";
    let referableBit = "";
    if (result.referable_dr === true) referableBit = " · Referable DR: Yes";
    else if (result.referable_dr === false) referableBit = " · Referable DR: No";
    const energyCard =
      g.energy_score != null
        ? `<div class="card"><h3>Energy score</h3><p class="metric metric-sm">${escapeHtml(fmtScore(g.energy_score))}</p><div class="sub">Model energy, not a probability</div></div>`
        : "";

    const probs = g.probabilities || [];
    const probHtml = probs.length
      ? `<div class="prob-bars">${probs
          .map((p, i) => {
            const pct = (Number(p) * 100).toFixed(1);
            return `<div class="prob-row"><div>${i} — ${["No DR","Mild NPDR","Moderate NPDR","Severe NPDR","Proliferative DR"][i]}</div><div class="bar"><span style="width:${pct}%"></span></div><div>${pct}%</div></div>`;
          })
          .join("")}</div>`
      : "<p class='sub'>Probabilities not available.</p>";

    const xai = result.explainability || {};
    root.innerHTML = `
      <div class="results-stack">
      <div class="decision ${decisionClass(result.decision)}" role="region" aria-label="Triage decision">
        <strong class="decision-title">Triage decision: ${escapeHtml(result.decision || "Not available")}</strong>
        ${result.decision_reason ? `<p class="sub" style="margin-top:0.35rem">${escapeHtml(result.decision_reason)}</p>` : ""}
        <p class="decision-meta">Screening ID: ${escapeHtml(result.screening_id || "—")}${eyeBit}${encBit}</p>
      </div>
      <div class="grid grid-4">
        <div class="card"><h3>DR grade</h3><p class="metric">${g.grade != null ? `${escapeHtml(g.grade)} · ${escapeHtml(g.grade_name)}` : "Unavailable"}</p><div class="sub">${escapeHtml(result.grade_description || "")}</div></div>
        <div class="card"><h3>Confidence</h3><p class="metric">${u.confidence != null ? escapeHtml((u.confidence * 100).toFixed(1) + "%") : "N/A"}</p><div class="sub">Uncertainty: ${escapeHtml(u.uncertainty_level || "N/A")}</div></div>
        <div class="card"><h3>Image quality</h3><p class="metric">${q.overall != null ? escapeHtml(q.overall + "%") : "N/A"}</p><div class="sub">${escapeHtml(q.label || "")} · ${escapeHtml(q.status || "")}</div></div>
        <div class="card"><h3>OOD / Domain</h3><p class="metric">${escapeHtml(ood.level || "N/A")} / ${escapeHtml(domain.level || "N/A")}</p><div class="sub">Empirical percentile scores</div></div>
      </div>
      <div class="grid grid-3">
        <div class="card"><h3>P(referable)</h3><p class="metric">${escapeHtml(fmtProbPct(g.p_referable))}</p><div class="sub">Probability of grade ≥ 2${escapeHtml(referableBit)}</div></div>
        <div class="card"><h3>P(VT)</h3><p class="metric">${escapeHtml(fmtProbPct(g.p_vt))}</p><div class="sub">Severe NPDR or proliferative (grade ≥ 3)</div></div>
        ${energyCard}
      </div>
      <div class="card" style="margin-top:1rem">
        <div class="tabs">
          <button class="tab active" data-tab="overview">Overview</button>
          <button class="tab" data-tab="anatomy">Lesions & anatomy</button>
          <button class="tab" data-tab="xai">Explainability</button>
          <button class="tab" data-tab="probs">Probabilities</button>
        </div>
        <div class="tab-panel" id="tab-overview">
          <div class="viz-grid">
            <figure class="viz-card"><img src="${escapeHtml(arts.fundus || "")}" alt="Fundus"/><figcaption>Fundus image</figcaption></figure>
            <div>
              <table class="data">
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Focus</td><td>${escapeHtml(q.focus ?? "N/A")}</td></tr>
                <tr><td>Illumination</td><td>${escapeHtml(q.illumination ?? "N/A")}</td></tr>
                <tr><td>FOV</td><td>${escapeHtml(q.fov ?? "N/A")}</td></tr>
                <tr><td>Contrast</td><td>${escapeHtml(q.contrast ?? "N/A")}</td></tr>
                <tr><td>Plausibility</td><td>${escapeHtml(q.plausibility_reason || "N/A")}</td></tr>
              </table>
            </div>
          </div>
        </div>
        <div class="tab-panel hidden" id="tab-anatomy">
          <div class="viz-grid">
            <figure class="viz-card"><img src="${escapeHtml(arts.lesion_overlay || "")}" alt="Lesions"/><figcaption>Lesion overlay</figcaption></figure>
            <figure class="viz-card"><img src="${escapeHtml(arts.vessel_overlay || "")}" alt="Vessels"/><figcaption>Vessel overlay</figcaption></figure>
            <figure class="viz-card"><img src="${escapeHtml(arts.disc_overlay || "")}" alt="Disc"/><figcaption>Optic disc overlay</figcaption></figure>
            <div>
              <table class="data">
                <tr><th>Finding</th><th>Value</th><th>Source</th></tr>
                <tr><td>Microaneurysms</td><td>${escapeHtml(lesions.microaneurysms ?? "—")}</td><td>${sourceCell(lesions, anatomy, "ma")}</td></tr>
                <tr><td>Hemorrhages</td><td>${escapeHtml(lesions.hemorrhages ?? "—")}</td><td>${sourceCell(lesions, anatomy, "he")}</td></tr>
                <tr><td>Exudates</td><td>${escapeHtml(lesions.exudates ?? "—")}</td><td>${sourceCell(lesions, anatomy, "ex")}</td></tr>
                <tr><td>Neovascularization</td><td>${escapeHtml(lesions.neovascularization ?? "—")}</td><td>—</td></tr>
                <tr><td>Vessel density</td><td>${escapeHtml(fmtScore(anatomy.vessel_density, 4))}</td><td>${sourceCell(lesions, anatomy, "vessel")}</td></tr>
                <tr><td>Disc diameter</td><td>${escapeHtml(fmtScore(anatomy.disc_diameter, 4))}</td><td>${sourceCell(lesions, anatomy, "disc")}</td></tr>
                <tr><td>Total lesions</td><td>${escapeHtml(lesions.total_lesions ?? "—")}</td><td>—</td></tr>
                <tr><td>Evidence</td><td>${escapeHtml(lesions.evidence ?? "—")}</td><td>—</td></tr>
              </table>
              ${nvLine}
              <p class="sub">${escapeHtml(lesions.neovascularization_note || "")}</p>
            </div>
          </div>
        </div>
        <div class="tab-panel hidden" id="tab-xai">
          ${
            arts.gradcam_overlay
              ? `<div class="viz-grid">
                  <figure class="viz-card"><img src="${escapeHtml(arts.gradcam_overlay)}" alt="Grad-CAM"/><figcaption>Grad-CAM attribution (CNN)</figcaption></figure>
                  <figure class="viz-card"><img src="${escapeHtml(arts.lesion_overlay || "")}" alt="Lesions"/><figcaption>Lesion segmentation (separate)</figcaption></figure>
                </div>
                <p class="sub">${escapeHtml(xai.method || "")}</p>
                <p class="sub">${escapeHtml(xai.note || "")}</p>`
              : `<p class="sub">Explainability not available.</p>`
          }
        </div>
        <div class="tab-panel hidden" id="tab-probs">${probHtml}</div>
      </div>
      <div class="disclaimer">${escapeHtml(result.disclaimer || state.disclaimer)}</div>
      </div>
    `;

    $$(".tab", root).forEach((tab) => {
      tab.addEventListener("click", () => {
        $$(".tab", root).forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        $$(".tab-panel", root).forEach((p) => p.classList.add("hidden"));
        $(`#tab-${tab.dataset.tab}`, root).classList.remove("hidden");
      });
    });
    hydrateProtectedImages(root);
  }

  function updateHealthPill(health, ready) {
    const pill = $("#health-pill");
    if (!pill) return;
    pill.classList.remove("pill-warn");
    if (ready && ready.ready === false) {
      pill.textContent = `Degraded · grading not ready · ${health.device}`;
      pill.classList.add("pill-warn");
      return;
    }
    pill.textContent = `Online · ${health.device} · ${health.model_version}`;
  }

  function updateDashEvalBanner(evaluation) {
    const banner = $("#dash-eval-banner");
    if (!banner) return;
    if (evaluation && evaluation.available) {
      const kappa =
        evaluation.cohen_kappa != null ? Number(evaluation.cohen_kappa).toFixed(3) : "—";
      const acc =
        evaluation.accuracy != null
          ? `${(Number(evaluation.accuracy) * 100).toFixed(1)}%`
          : "—";
      banner.textContent = `Internal hold-out κ=${kappa} · Acc=${acc} (not clinical validation)`;
      banner.classList.remove("hidden");
      return;
    }
    banner.textContent = "";
    banner.classList.add("hidden");
  }

  async function loadDashboard(token) {
    try {
      const [stats, health, recent, evaluation, ready] = await Promise.all([
        api("/api/stats"),
        api("/api/health"),
        api("/api/screenings?limit=8"),
        api("/api/evaluation").catch(() => ({ available: false })),
        api("/api/ready").catch(() => null),
      ]);
      if (!stillCurrent(token)) return;
      state.disclaimer = health.disclaimer || "";
      $("#dash-disclaimer").textContent = state.disclaimer;
      updateHealthPill(health, ready);
      updateDashEvalBanner(evaluation);
      const byDecision = stats.by_decision || {};
      const referReview =
        (Number(byDecision["HUMAN REVIEW"]) || 0) +
        (Number(byDecision["REFER TO OPHTHALMOLOGIST"]) || 0);
      $("#dash-metrics").innerHTML = `
        <div class="card"><h3>Total screenings</h3><p class="metric">${escapeHtml(stats.total_screenings)}</p><div class="sub">Stored locally</div></div>
        <div class="card"><h3>Last screening</h3><p class="metric" style="font-size:1.05rem">${stats.last_screening_at ? escapeHtml(stats.last_screening_at.slice(0,19).replace("T"," ")) : "—"}</p><div class="sub">UTC</div></div>
        <div class="card"><h3>Refer / review</h3><p class="metric">${escapeHtml(referReview)}</p><div class="sub">Refer and human review</div></div>
        <div class="card"><h3>Model</h3><p class="metric" style="font-size:1.05rem">${escapeHtml(health.model_version)}</p><div class="sub">${escapeHtml(health.device)}</div></div>
      `;
      const rows = recent.screenings || [];
      $("#dash-recent").innerHTML = rows.length
        ? `<table class="data"><thead><tr><th>ID</th><th>Patient</th><th>Grade</th><th>Decision</th></tr></thead><tbody>
          ${rows
            .map(
              (r) =>
                `<tr><td>${escapeHtml(r.screening_id)}</td><td>${escapeHtml(r.patient_id || "—")}</td><td>${escapeHtml(r.grade_name || "—")}</td><td>${escapeHtml(r.decision || "—")}</td></tr>`
            )
            .join("")}</tbody></table>`
        : emptyState({
            icon: "◎",
            title: "No screenings yet",
            body: "Run your first fundus analysis from New Screening, or pick a bundled image from Test Samples.",
          });
    } catch (e) {
      if (!stillCurrent(token)) return;
      const pill = $("#health-pill");
      if (pill) {
        pill.classList.remove("pill-warn");
        pill.textContent = "Backend offline";
      }
      updateDashEvalBanner(null);
      showError(e.message || "Could not load the dashboard.");
      $("#dash-metrics").innerHTML = `<div class="card"><p class="sub">${escapeHtml(e.message)}</p></div>`;
    }
  }

  async function loadSamples(sel, pickable, token) {
    const box = $(sel);
    if (!box) return;
    try {
      const data = await api("/api/samples");
      if (!stillCurrent(token)) return;
      const samples = (data.samples || []).filter((s) => !s.folder.includes("invalid") || sel === "#sample-library");
      box.innerHTML = samples
        .map(
          (s) => `<div class="sample-item" data-url="${escapeHtml(s.url)}" data-name="${escapeHtml(s.name)}">
            <img src="${escapeHtml(s.url)}" alt="${escapeHtml(s.name)}" loading="lazy"/>
            <div>${escapeHtml(s.folder)}<br/>${escapeHtml(s.name)}</div>
          </div>`
        )
        .join("");
      if (pickable) {
        $$(".sample-item", box).forEach((item) => {
          item.addEventListener("click", async () => {
            const url = item.dataset.url;
            const name = item.dataset.name;
            const blob = await fetch(url).then((r) => r.blob());
            state.file = new File([blob], name, { type: blob.type || "image/png" });
            state.fileName = name;
            $("#preview-img").src = url;
            $("#preview-name").textContent = `${name} (sample)`;
            $("#preview-wrap").classList.remove("hidden");
            $("#run-analysis").disabled = false;
          });
        });
      }
    } catch (e) {
      if (!stillCurrent(token)) return;
      showError(e.message || "Could not load test samples.");
      box.innerHTML = `<p class="sub">${escapeHtml(e.message)}</p>`;
    }
  }

  function historyPdfControl(row) {
    if (!row || !row.report_path) {
      return `<a class="btn btn-teal btn-compact is-disabled" aria-disabled="true" aria-label="PDF report is not available">PDF</a>`;
    }
    const id = escapeHtml(encodeURIComponent(row.screening_id || ""));
    return `<a class="btn btn-teal btn-compact" href="/api/screenings/${id}/report" target="_blank">PDF</a>`;
  }

  function displayLaterality(row) {
    const value = row && row.laterality;
    if (value == null || String(value).trim() === "") return "—";
    return String(value);
  }

  async function loadHistory(search = "", token) {
    const table = $("#history-table");
    if (!table) return;
    try {
      const q = search ? `&search=${encodeURIComponent(search)}` : "";
      const data = await api(`/api/screenings?limit=100${q}`);
      if (!stillCurrent(token)) return;
      const rows = data.screenings || [];
      table.innerHTML = rows.length
        ? `<div class="table-scroll"><table class="data"><thead><tr><th>Screening</th><th>Patient</th><th>Laterality</th><th>Grade</th><th>Decision</th><th>When</th><th></th></tr></thead><tbody>
          ${rows
            .map((r) => {
              const id = escapeHtml(r.screening_id);
              return `<tr>
              <td>${id}</td>
              <td>${escapeHtml(r.patient_id || "—")}</td>
              <td>${escapeHtml(displayLaterality(r))}</td>
              <td>${escapeHtml(r.grade_name || "—")}</td>
              <td>${escapeHtml(r.decision || "—")}</td>
              <td>${escapeHtml(fmtWhen(r.created_at))}</td>
              <td class="row-actions-cell"><button class="btn btn-ghost btn-compact" type="button" data-open="${id}">Open</button>
              ${historyPdfControl(r)}
              <button class="btn btn-danger btn-compact" type="button" data-delete="${id}">Delete</button></td>
            </tr>`;
            })
            .join("")}</tbody></table></div>`
        : emptyState({
            icon: "⌕",
            title: search ? "No matching screenings" : "History is empty",
            body: search
              ? "Try another patient or screening ID, or clear the search to see all records."
              : "Completed analyses appear here. Start with New Screening when you are ready.",
          });

      $$("[data-open]", table).forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = btn.dataset.open;
          const openToken = viewToken;
          showLoader("Loading screening…");
          try {
            const rec = await api(`/api/screenings/${encodeURIComponent(id)}`);
            if (!stillCurrent(openToken)) return;
            state.historyOpenId = id;
            const detail = $("#history-detail");
            detail.classList.remove("hidden");
            const result = rec.result || {};
            if (result.report_path == null && rec.report_path != null) result.report_path = rec.report_path;
            if (!result.patient) result.patient = {};
            if (!result.patient.laterality && rec.laterality) result.patient.laterality = rec.laterality;
            renderResults(result, "#history-detail");
          } catch (e) {
            if (!stillCurrent(openToken)) return;
            showError(e.message || "Could not open that screening.");
          } finally {
            hideLoader();
          }
        });
      });

      $$("[data-delete]", table).forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = btn.dataset.delete;
          if (!id) return;
          if (!window.confirm(`Delete screening ${id}? This removes the stored record.`)) return;
          const deleteToken = viewToken;
          clearError();
          showLoader("Deleting screening…");
          try {
            await api(`/api/screenings/${encodeURIComponent(id)}`, { method: "DELETE" });
            if (!stillCurrent(deleteToken)) return;
            if (state.historyOpenId === id) {
              state.historyOpenId = null;
              const detail = $("#history-detail");
              if (detail) {
                detail.classList.add("hidden");
                detail.innerHTML = "";
              }
            }
            const searchBox = $("#history-search");
            await loadHistory(searchBox ? searchBox.value.trim() : "", viewToken);
          } catch (e) {
            if (!stillCurrent(deleteToken)) return;
            showError(e.message || "Could not delete that screening.");
          } finally {
            hideLoader();
          }
        });
      });
    } catch (e) {
      if (!stillCurrent(token)) return;
      showError(e.message || "Could not load screening history.");
      table.innerHTML = `<div class="card"><p class="sub">${escapeHtml(e.message)}</p></div>`;
    }
  }

  async function exportScreeningsCsv() {
    clearError();
    showLoader("Preparing CSV…");
    try {
      const res = await fetch("/api/screenings.csv", { headers: apiHeaders() });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          const body = await res.json();
          detail = body.detail || JSON.stringify(body);
        } catch (_) {}
        throw new Error(detail || "CSV export failed.");
      }
      const blob = await res.blob();
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = objectUrl;
      link.download = "screenings.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
    } catch (e) {
      showError(e.message || "CSV export failed.");
    } finally {
      hideLoader();
    }
  }

  function tallyRows(recentMap, previousMap) {
    const recent = recentMap && typeof recentMap === "object" ? recentMap : {};
    const previous = previousMap && typeof previousMap === "object" ? previousMap : {};
    const keys = Array.from(new Set([...Object.keys(recent), ...Object.keys(previous)])).sort((a, b) =>
      a.localeCompare(b, undefined, { numeric: true })
    );
    if (!keys.length) return `<tr><td colspan="3">—</td></tr>`;
    return keys
      .map((key) => {
        const label = key === "" || key === "null" ? "—" : key;
        const recentCount = Object.prototype.hasOwnProperty.call(recent, key) ? recent[key] : null;
        const previousCount = Object.prototype.hasOwnProperty.call(previous, key) ? previous[key] : null;
        return `<tr><td>${escapeHtml(label)}</td><td>${escapeHtml(recentCount != null ? recentCount : "—")}</td><td>${escapeHtml(previousCount != null ? previousCount : "—")}</td></tr>`;
      })
      .join("");
  }

  async function loadAudit(token) {
    const box = $("#audit-table");
    if (!box) return;
    try {
      const data = await api("/api/audit?limit=200");
      if (!stillCurrent(token)) return;
      const events = data.events || [];
      box.innerHTML = events.length
        ? `<div class="table-scroll"><table class="data"><thead><tr>
            <th>When</th><th>Event</th><th>Screening</th><th>Patient</th><th>Laterality</th><th>Encounter</th><th>Grade</th><th>Decision</th><th>P(referable)</th>
          </tr></thead><tbody>
          ${events
            .map(
              (ev) => `<tr>
            <td>${escapeHtml(fmtWhen(ev.timestamp_utc))}</td>
            <td>${escapeHtml(ev.event_type || "—")}</td>
            <td>${escapeHtml(ev.screening_id || "—")}</td>
            <td>${escapeHtml(ev.patient_id || "—")}</td>
            <td>${escapeHtml(ev.laterality || "—")}</td>
            <td>${escapeHtml(ev.encounter_id || "—")}</td>
            <td>${escapeHtml(ev.grade != null ? ev.grade : "—")}</td>
            <td>${escapeHtml(ev.decision || "—")}</td>
            <td>${escapeHtml(fmtProbPct(ev.p_referable))}</td>
          </tr>`
            )
            .join("")}
          </tbody></table></div>
          <p class="sub">${escapeHtml(data.count != null ? data.count : events.length)} event(s) · limit ${escapeHtml(data.limit != null ? data.limit : "—")}</p>`
        : emptyState({
            icon: "☰",
            title: "No audit events",
            body: "Screening and delete events appear here after the first recorded action on this server.",
          });
    } catch (e) {
      if (!stillCurrent(token)) return;
      showError(e.message || "Could not load the audit log.");
      box.innerHTML = `<p class="sub">${escapeHtml(e.message || "Could not load the audit log.")}</p>`;
    }
  }

  async function loadMonitoring(token) {
    const root = $("#drift-root");
    if (!root) return;
    try {
      const data = await api("/api/drift");
      if (!stillCurrent(token)) return;
      const label = data.label || "local sample drift research metric";
      if (!data.available) {
        root.innerHTML = `
          <p class="sub">${escapeHtml(label)}</p>
          ${emptyState({
            icon: "◌",
            title: "Drift comparison not shown",
            body: data.reason || "Not enough local screenings to compare grade and decision windows.",
          })}
          <p class="sub">Stored screenings: ${escapeHtml(data.total != null ? data.total : "—")} · Minimum for a comparison: ${escapeHtml(data.minimum_total != null ? data.minimum_total : "—")} · PSI: —</p>`;
        return;
      }
      const recent = data.recent || {};
      const previous = data.previous || {};
      const psi =
        data.psi_grade != null && !Number.isNaN(Number(data.psi_grade)) ? Number(data.psi_grade).toFixed(3) : null;
      root.innerHTML = `
        <p class="sub">${escapeHtml(data.note || label)}</p>
        <div class="grid grid-3" style="margin:0.8rem 0 1rem">
          <div class="card"><h3>Recent window</h3><p class="metric">${escapeHtml(recent.count != null ? recent.count : "—")}</p><div class="sub">Newest local screenings</div></div>
          <div class="card"><h3>Previous window</h3><p class="metric">${escapeHtml(previous.count != null ? previous.count : "—")}</p><div class="sub">Screenings before that window</div></div>
          ${
            psi != null
              ? `<div class="card"><h3>PSI (grade)</h3><p class="metric metric-sm">${escapeHtml(psi)}</p><div class="sub">Population stability on this local sample</div></div>`
              : ""
          }
        </div>
        <h3 class="about-subhead">Grade window</h3>
        <div class="table-scroll"><table class="data"><thead><tr><th>Grade</th><th>Recent</th><th>Previous</th></tr></thead><tbody>${tallyRows(recent.by_grade, previous.by_grade)}</tbody></table></div>
        <h3 class="about-subhead" style="margin-top:1rem">Decision window</h3>
        <div class="table-scroll"><table class="data"><thead><tr><th>Decision</th><th>Recent</th><th>Previous</th></tr></thead><tbody>${tallyRows(recent.by_decision, previous.by_decision)}</tbody></table></div>
        <p class="sub" style="margin-top:0.8rem">Total stored screenings: ${escapeHtml(data.total != null ? data.total : "—")}${data.window != null ? ` · Window size: ${escapeHtml(data.window)}` : ""}</p>`;
    } catch (e) {
      if (!stillCurrent(token)) return;
      showError(e.message || "Could not load drift metrics.");
      root.innerHTML = `<p class="sub">${escapeHtml(e.message || "Could not load drift metrics.")}</p>`;
    }
  }

  function recallEntry(report, grade) {
    if (!report || typeof report !== "object") return null;
    const name = GRADE_LABELS[grade];
    return report[String(grade)] || report[`${grade}.0`] || report[grade] || report[name] || null;
  }

  function renderRecallTable(report) {
    const rows = [0, 1, 2, 3, 4]
      .map((grade) => {
        const entry = recallEntry(report, grade);
        const recall = entry && typeof entry === "object" ? entry.recall : null;
        const support = entry && typeof entry === "object" ? entry.support : null;
        const supportText =
          support == null || support === "" || Number.isNaN(Number(support))
            ? "—"
            : String(Number.isInteger(Number(support)) ? Number(support) : support);
        return `<tr>
          <td>${grade}</td>
          <td>${escapeHtml(GRADE_LABELS[grade])}</td>
          <td>${escapeHtml(fmtProbPct(recall))}</td>
          <td>${escapeHtml(supportText)}</td>
        </tr>`;
      })
      .join("");
    return `
      <h3 class="about-subhead" style="margin-top:1rem">Per-class recall (grades 0–4)</h3>
      <p class="sub">From the INTERNAL_HOLDOUT classification report. Not FDA-comparable and not a clinical performance claim.</p>
      <div class="table-scroll"><table class="data"><thead><tr><th>Grade</th><th>Name</th><th>Recall</th><th>Support</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function renderReferableTable(ref) {
    if (!ref || typeof ref !== "object") return "";
    const sens = ref.sensitivity != null && !Number.isNaN(Number(ref.sensitivity)) ? Number(ref.sensitivity).toFixed(3) : "—";
    const spec = ref.specificity != null && !Number.isNaN(Number(ref.specificity)) ? Number(ref.specificity).toFixed(3) : "—";
    const rows = [
      ["Definition", ref.referable_definition || "—"],
      ["Sensitivity", sens],
      ["Specificity", spec],
      ["Referable positive (n)", ref.n_referable_positive != null ? ref.n_referable_positive : "—"],
      ["Referable negative (n)", ref.n_referable_negative != null ? ref.n_referable_negative : "—"],
    ];
    return `
      <h3 class="about-subhead" style="margin-top:1rem">Referable DR metrics</h3>
      <div class="table-scroll"><table class="data"><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>
        ${rows.map(([label, value]) => `<tr><td>${escapeHtml(label)}</td><td>${escapeHtml(value)}</td></tr>`).join("")}
      </tbody></table></div>`;
  }

  function fmtWilsonBand(entry) {
    if (!entry || typeof entry !== "object") return "—";
    const point = entry.point != null ? Number(entry.point) : null;
    const lower = entry.lower != null ? Number(entry.lower) : null;
    const upper = entry.upper != null ? Number(entry.upper) : null;
    if (point == null || Number.isNaN(point) || lower == null || upper == null) return "—";
    return `${point.toFixed(3)} [${lower.toFixed(3)}, ${upper.toFixed(3)}]`;
  }

  function renderWilsonSection(evaluation) {
    const wi = evaluation && evaluation.wilson_intervals;
    const perClass = evaluation && evaluation.per_class_wilson_recall;
    const calibration = evaluation && evaluation.calibration;
    if (!wi && !perClass && !calibration) return "";
    let html = `<h3 class="about-subhead" style="margin-top:1rem">Wilson 95% intervals</h3>
      <p class="sub">Exact binomial intervals on the stored INTERNAL_HOLDOUT confusion-matrix counts — not a new experiment and not FDA-comparable.</p>`;
    if (wi && typeof wi === "object") {
      const sens = wi.referable_sensitivity || wi.sensitivity;
      const spec = wi.referable_specificity || wi.specificity;
      html += `<div class="table-scroll"><table class="data"><thead><tr><th>Metric</th><th>Point [95% Wilson]</th></tr></thead><tbody>
        <tr><td>Referable sensitivity</td><td>${escapeHtml(fmtWilsonBand(sens))}</td></tr>
        <tr><td>Referable specificity</td><td>${escapeHtml(fmtWilsonBand(spec))}</td></tr>
      </tbody></table></div>`;
    }
    if (perClass && typeof perClass === "object") {
      const rows = [0, 1, 2, 3, 4]
        .map((grade) => {
          const entry = perClass[String(grade)] || perClass[grade];
          return `<tr><td>${grade}</td><td>${escapeHtml(GRADE_LABELS[grade])}</td><td>${escapeHtml(fmtWilsonBand(entry))}</td></tr>`;
        })
        .join("");
      html += `<h3 class="about-subhead" style="margin-top:1rem">Per-class recall with Wilson 95%</h3>
        <div class="table-scroll"><table class="data"><thead><tr><th>Grade</th><th>Name</th><th>Recall [95% Wilson]</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    }
    if (calibration && typeof calibration === "object") {
      const ece =
        calibration.ece == null
          ? "null (not computed)"
          : Number.isNaN(Number(calibration.ece))
            ? "—"
            : Number(calibration.ece).toFixed(4);
      html += `<p class="sub" style="margin-top:0.75rem">Calibration ECE: <strong>${escapeHtml(ece)}</strong>${
        calibration.note ? ` — ${escapeHtml(calibration.note)}` : ""
      }</p>`;
    }
    return html;
  }

  async function loadAbout(token) {
    try {
      const [health, models, evaluation] = await Promise.all([
        api("/api/health"),
        api("/api/models/status"),
        api("/api/evaluation").catch(() => ({ available: false })),
      ]);
      if (!stillCurrent(token)) return;
      $("#about-disclaimer").textContent = health.disclaimer || "";
      const rows = Object.entries(models.components || {})
        .map(([k, v]) => `<tr><td>${escapeHtml(k)}</td><td>${escapeHtml(v)}</td></tr>`)
        .join("");
      let evalHtml = `<div class="card" style="margin-top:1rem"><h3>Locked hold-out evaluation</h3>`;
      if (evaluation && evaluation.available) {
        const ref = evaluation.referable_dr_metrics || {};
        const acc = evaluation.accuracy != null ? `${(Number(evaluation.accuracy) * 100).toFixed(1)}%` : "—";
        const kappa = evaluation.cohen_kappa != null ? Number(evaluation.cohen_kappa).toFixed(3) : "—";
        const sens = ref.sensitivity != null ? Number(ref.sensitivity).toFixed(3) : "—";
        const spec = ref.specificity != null ? Number(ref.specificity).toFixed(3) : "—";
        const scope = evaluation.validation_scope || "INTERNAL_HOLDOUT";
        const n = (evaluation.metadata && evaluation.metadata.n_samples) || "—";
        evalHtml += `
        <p class="sub">Scope: <strong>${escapeHtml(scope)}</strong> · n=${escapeHtml(n)} · APTOS stratified 15% hold-out (seed 42). INTERNAL_HOLDOUT only. Not FDA-comparable.</p>
        <div class="grid grid-4" style="margin-top:0.8rem">
          <div class="card"><h3>Accuracy</h3><p class="metric">${escapeHtml(acc)}</p></div>
          <div class="card"><h3>Quadratic κ</h3><p class="metric">${escapeHtml(kappa)}</p></div>
          <div class="card"><h3>Referable sens.</h3><p class="metric">${escapeHtml(sens)}</p></div>
          <div class="card"><h3>Referable spec.</h3><p class="metric">${escapeHtml(spec)}</p></div>
        </div>
        ${renderRecallTable(evaluation.classification_report)}
        ${evaluation.referable_dr_metrics ? renderReferableTable(evaluation.referable_dr_metrics) : ""}
        ${renderWilsonSection(evaluation)}
        <p class="sub" style="margin-top:0.75rem">${escapeHtml(evaluation.note || "")}</p>`;
      } else {
        evalHtml += `<p class="sub">${escapeHtml((evaluation && evaluation.note) || "No evaluation metrics file yet.")}</p>`;
      }
      evalHtml += `</div>`;
      $("#model-status").innerHTML = `
      <p class="sub">Device: ${escapeHtml(models.device)} · Version: ${escapeHtml(models.model_version)}</p>
      <table class="data"><thead><tr><th>Component</th><th>Status</th></tr></thead><tbody>${rows}</tbody></table>
      ${evalHtml}`;
    } catch (e) {
      if (!stillCurrent(token)) return;
      showError(e.message || "Could not load model status.");
      $("#model-status").innerHTML = `<div class="card"><p class="sub">${escapeHtml(e.message)}</p></div>`;
    }
  }

  function bindApiKeyForm() {
    const input = $("#api-key-input");
    const status = $("#api-key-status");
    const save = $("#api-key-save");
    const clear = $("#api-key-clear");
    if (!input || !save || !clear) return;
    const setStatus = (text) => {
      if (status) status.textContent = text;
    };
    const existing = storedApiKey();
    if (existing) {
      input.value = existing;
      setStatus("A key is saved in this browser and will be sent as X-API-Key.");
    } else {
      setStatus("No API key saved. The local demo does not require one.");
    }
    save.addEventListener("click", () => {
      const value = input.value.trim();
      try {
        if (value) {
          localStorage.setItem(API_KEY_STORAGE, value);
          setStatus("Saved. Requests from this browser include X-API-Key.");
        } else {
          localStorage.removeItem(API_KEY_STORAGE);
          setStatus("Cleared. Requests will not send an API key.");
        }
      } catch (err) {
        setStatus("Could not access browser storage.");
      }
    });
    clear.addEventListener("click", () => {
      input.value = "";
      try {
        localStorage.removeItem(API_KEY_STORAGE);
      } catch (_) {}
      setStatus("Cleared. Requests will not send an API key.");
    });
  }

  function bindUpload() {
    const zone = $("#upload-zone");
    const input = $("#file-input");
    const onFile = (file) => {
      if (!file) return;
      state.file = file;
      state.fileName = file.name;
      const url = URL.createObjectURL(file);
      $("#preview-img").src = url;
      $("#preview-name").textContent = file.name;
      $("#preview-wrap").classList.remove("hidden");
      $("#run-analysis").disabled = false;
    };
    input.addEventListener("change", (e) => onFile(e.target.files[0]));
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("drag");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag");
      onFile(e.dataTransfer.files[0]);
    });
  }

  async function runAnalysis() {
    if (!state.file) return;
    const patientId = $("#patient_id").value.trim();
    if (!patientId) {
      showError("Patient ID is required.");
      setStep(1);
      return;
    }
    clearError();
    setStep(3);
    showLoader("Running AI screening pipeline…");
    try {
      const fd = new FormData();
      const lateralityEl = $("#laterality");
      const encounterEl = $("#encounter_id");
      fd.append("file", state.file, state.fileName || "fundus.jpg");
      fd.append("patient_id", patientId);
      fd.append("patient_name", $("#patient_name").value.trim());
      fd.append("age", $("#age").value || "");
      fd.append("gender", $("#gender").value || "");
      fd.append("screening_date", $("#screening_date").value || "");
      fd.append("clinical_notes", $("#clinical_notes").value.trim());
      fd.append("laterality", (lateralityEl && lateralityEl.value) || "unknown");
      fd.append("encounter_id", encounterEl ? encounterEl.value.trim() : "");
      const result = await api("/api/screen", { method: "POST", body: fd });
      state.result = result;
      setStep(4);
      renderResults(result);
      setReportDownload(result);
    } catch (e) {
      showError(`Screening failed: ${e.message}`);
      setReportDownload(null);
      setStep(2);
    } finally {
      hideLoader();
    }
  }

  function resetWizard() {
    state.file = null;
    state.fileName = null;
    state.result = null;
    ["patient_id", "patient_name", "age", "clinical_notes", "encounter_id"].forEach((id) => {
      const el = $(`#${id}`);
      if (el) el.value = "";
    });
    $("#gender").value = "";
    const laterality = $("#laterality");
    if (laterality) laterality.value = "unknown";
    $("#preview-wrap").classList.add("hidden");
    $("#run-analysis").disabled = true;
    $("#file-input").value = "";
    setReportDownload(null);
    setStep(1);
  }

  function init() {
    const today = new Date().toISOString().slice(0, 10);
    $("#screening_date").value = today;

    $$(".nav-btn").forEach((btn) =>
      btn.addEventListener("click", () => {
        setView(btn.dataset.view);
        if (window.matchMedia("(max-width: 980px)").matches) setSidebarOpen(false);
      })
    );
    $$("[data-goto]").forEach((btn) =>
      btn.addEventListener("click", () => {
        if (btn.dataset.goto === "screening") resetWizard();
        setView(btn.dataset.goto);
      })
    );

    $("#to-upload").addEventListener("click", () => {
      if (!$("#patient_id").value.trim()) {
        showError("Patient ID is required.");
        return;
      }
      clearError();
      setStep(2);
    });
    $("#back-patient").addEventListener("click", () => setStep(1));
    $("#run-analysis").addEventListener("click", runAnalysis);
    $("#new-screening").addEventListener("click", () => {
      resetWizard();
      setView("screening");
    });
    $("#history-refresh").addEventListener("click", () => loadHistory($("#history-search").value.trim(), viewToken));
    const historySearch = $("#history-search");
    if (historySearch) {
      historySearch.addEventListener("keydown", (event) => {
        if (event.key === "Enter") loadHistory(historySearch.value.trim(), viewToken);
      });
    }
    const historyExport = $("#history-export");
    if (historyExport) historyExport.addEventListener("click", exportScreeningsCsv);
    const auditRefresh = $("#audit-refresh");
    if (auditRefresh) auditRefresh.addEventListener("click", () => loadAudit(viewToken));
    const bannerDismiss = $("#app-banner-dismiss");
    if (bannerDismiss) bannerDismiss.addEventListener("click", clearError);

    bindUpload();
    bindApiKeyForm();
    document.addEventListener("click", (event) => {
      const link = event.target.closest && event.target.closest("a");
      if (!link) return;
      if (link.getAttribute("aria-disabled") === "true" || link.classList.contains("is-disabled")) {
        event.preventDefault();
        return;
      }
      if (!storedApiKey()) return;
      const href = link.getAttribute("href") || "";
      if (!href.startsWith("/api/")) return;
      event.preventDefault();
      openWithApiKey(href).catch((err) => showError(err.message || "Download failed."));
    });

    const sidebarToggle = $("#sidebar-toggle");
    const sidebarBackdrop = $("#sidebar-backdrop");
    if (sidebarToggle) {
      sidebarToggle.addEventListener("click", () => {
        setSidebarOpen(!$(".app").classList.contains("sidebar-open"));
      });
    }
    if (sidebarBackdrop) {
      sidebarBackdrop.addEventListener("click", () => setSidebarOpen(false));
    }
    setView("dashboard");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
