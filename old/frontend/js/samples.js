async function initSamples() {
  document.getElementById("chrome").innerHTML = RetinaScan.renderHeader("samples");
  const data = await RetinaScan.apiGet("/api/samples");
  document.getElementById("note").textContent = data.note || "";
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  (data.items || []).forEach((item) => {
    const el = document.createElement("div");
    el.className = "sample-item";
    el.innerHTML = `<img src="${item.url}" alt="${item.name}"><span>${item.category}<br>${item.name}</span>`;
    el.onclick = async () => {
      if (!confirm(`Run screening on sample?\n${item.id}`)) return;
      const fd = new FormData();
      fd.append("sample_id", item.id);
      fd.append("patient_id", `SAMPLE-${item.category}`);
      fd.append("patient_name", "Sample Patient");
      fd.append("age", "55");
      fd.append("clinical_notes", `QA sample: ${item.id}`);
      try {
        RetinaScan.toast("Running sample screening…");
        const result = await RetinaScan.apiForm("/api/screen/sample", fd);
        location.href = `/report.html?id=${result.screening_id}`;
      } catch (e) {
        RetinaScan.toast(e.message);
      }
    };
    grid.appendChild(el);
  });
}
initSamples().catch((e) => RetinaScan.toast(e.message));
