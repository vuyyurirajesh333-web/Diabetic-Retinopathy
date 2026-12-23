async function initDashboard() {
  document.getElementById("chrome").innerHTML = RetinaScan.renderHeader("dashboard");
  const [health, stats, history] = await Promise.all([
    RetinaScan.apiGet("/api/health"),
    RetinaScan.apiGet("/api/stats"),
    RetinaScan.apiGet("/api/history?limit=8"),
  ]);

  document.getElementById("metric-total").textContent = stats.total_screenings ?? 0;
  document.getElementById("metric-last").textContent = stats.last_screening_at
    ? stats.last_screening_at.replace("T", " ").slice(0, 19)
    : "—";
  const loaded = Object.values(health.models || {}).filter((v) => v === "loaded").length;
  document.getElementById("metric-models").textContent = String(loaded);
  document.getElementById("metric-device").textContent = String(health.device || "cpu").toUpperCase();

  const tbody = document.querySelector("#history-table tbody");
  tbody.innerHTML = "";
  (history.items || []).forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><a href="/report.html?id=${row.screening_id}">${row.screening_id}</a></td>
      <td>${(row.created_at || "").replace("T", " ").slice(0, 19)}</td>
      <td>${row.patient_id || "—"}</td>
      <td>${row.grade_name ?? "—"}</td>
      <td>${row.decision || "—"}</td>
      <td>${row.confidence != null ? (row.confidence * 100).toFixed(1) + "%" : "—"}</td>`;
    tbody.appendChild(tr);
  });

  const statusBody = document.querySelector("#model-table tbody");
  statusBody.innerHTML = "";
  Object.entries(health.models || {}).forEach(([k, v]) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${k}</td><td>${v}</td>`;
    statusBody.appendChild(tr);
  });

  document.getElementById("disclaimer").textContent = health.disclaimer || "";
}

initDashboard().catch((e) => {
  console.error(e);
  RetinaScan.toast(e.message || "Failed to load dashboard");
});
