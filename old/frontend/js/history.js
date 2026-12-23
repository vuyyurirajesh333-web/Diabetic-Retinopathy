async function loadHistory() {
  document.getElementById("chrome").innerHTML = RetinaScan.renderHeader("history");
  const q = document.getElementById("search").value.trim();
  const data = await RetinaScan.apiGet(`/api/history?limit=100${q ? `&search=${encodeURIComponent(q)}` : ""}`);
  const tbody = document.querySelector("#table tbody");
  tbody.innerHTML = "";
  (data.items || []).forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><a href="/report.html?id=${row.screening_id}">${row.screening_id}</a></td>
      <td>${(row.created_at || "").replace("T", " ").slice(0, 19)}</td>
      <td>${row.patient_id || "—"}</td>
      <td>${row.patient_name || "—"}</td>
      <td>${row.grade_name ?? "—"}</td>
      <td>${row.decision || "—"}</td>
      <td>${row.quality ?? "—"}</td>
      <td>
        <a class="btn secondary" style="padding:0.35rem 0.7rem;display:inline-block" href="/report.html?id=${row.screening_id}">Open</a>
        <a class="btn teal" style="padding:0.35rem 0.7rem;display:inline-block;margin-left:0.3rem" href="/api/screenings/${row.screening_id}/pdf">PDF</a>
      </td>`;
    tbody.appendChild(tr);
  });
}

document.getElementById("chrome").innerHTML = RetinaScan.renderHeader("history");
document.getElementById("search-btn").onclick = () => loadHistory().catch((e) => RetinaScan.toast(e.message));
loadHistory().catch((e) => RetinaScan.toast(e.message));
