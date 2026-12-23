"use strict";
/* One small file, no libraries. Text from the server is always added as text, never as HTML. */

const main = document.getElementById("main");
const GRADES = ["No retinopathy", "Mild", "Moderate", "Severe", "Proliferative"];
const EYES = { OD: "Right eye", OS: "Left eye", unknown: "Eye not stated" };
const TONE = { Urgent: "alert", Soon: "alert", Planned: "warn", Retake: "warn", Routine: "ok" };
const DECISIONS = {
  "REFER TO OPHTHALMOLOGIST": ["Refer to an eye specialist", "alert"],
  "HUMAN REVIEW": ["Needs a person to check", "warn"],
  "RECAPTURE": ["Take the photo again", "warn"],
  "ROUTINE FOLLOW-UP": ["Routine follow-up", "ok"],
};
let picked = null;
let pageNumber = 0;

function h(tag, props, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "class") node.className = v;
    else if (k === "style") node.setAttribute("style", v);
    else if (k in node && typeof v !== "string") node[k] = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat(3).filter((c) => c != null && c !== false).map((c) => (c instanceof Node ? c : String(c))));
  return node;
}
const show = (...nodes) => { main.replaceChildren(...nodes.flat().filter(Boolean)); };
const percent = (v, digits = 0) => v == null ? "Not available" : v < 0.01 && v > 0 && !digits ? "under 1%" : v > 0.99 && v < 1 && !digits ? "over 99%" : (100 * v).toFixed(digits) + "%";
const when = (t) => { const d = new Date(t); return isNaN(d) ? "" : d.toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" }); };
const waiting = (text) => h("p", { class: "wait", role: "status" }, h("span", { class: "spin" }), h("span", {}, text));
const problem = (text) => h("div", { class: "note alert", role: "alert" }, text);
const facts = (rows) => h("dl", { class: "facts" }, rows.filter(Boolean).map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))));

/* ---------- talking to the server ---------- */
const key = () => { try { return sessionStorage.getItem("retinascan-key") || ""; } catch { return ""; } };
async function api(path, options = {}) {
  const headers = key() ? { "X-API-Key": key() } : {};
  let res;
  try { res = await fetch(path, { ...options, headers }); }
  catch { throw new Error("The server is not answering. Check that the program is still running."); }
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail; } catch { /* no details sent */ }
    if (res.status === 401) throw new Error("This server needs an access key. Enter it on the About page.");
    throw new Error(typeof detail === "string" && detail ? detail : `Something went wrong (error ${res.status}).`);
  }
  return res;
}
const getJson = async (path, options) => (await api(path, options)).json();
async function fill(img, url) {
  try { img.src = URL.createObjectURL(await (await api(url)).blob()); }
  catch { img.replaceWith(h("p", { class: "soft", style: "padding:24px;color:#fff" }, "This picture is not available.")); }
}
async function download(url, name) {
  const link = h("a", { href: URL.createObjectURL(await (await api(url)).blob()), download: name });
  document.body.append(link); link.click(); link.remove();
}

/* ---------- screen a photo ---------- */
async function screenPage() {
  const several = location.hash === "#/several";
  picked = null;
  const status = h("div", { "aria-live": "polite" });
  const send = h("button", { class: "main", type: "submit", disabled: true }, several ? "Screen these photos" : "Screen this photo");
  const input = h("input", { type: "file", id: "photo", accept: ".jpg,.jpeg,.png", multiple: several });
  const drop = h("div", { class: "drop" });

  function empty() {
    drop.className = "drop";
    drop.replaceChildren(input, h("h2", {}, several ? "Add up to 32 retina photos" : "Add a retina photo"),
      h("p", { class: "soft" }, `${several ? "Drop them here, or choose files" : "Drop it here, or choose a file"}. JPG or PNG, up to 20 MB${several ? " each" : ""}.`),
      h("button", { type: "button", onclick: () => input.click() }, several ? "Choose photos" : "Choose a photo"));
  }
  function choose(files) {
    files = [...files].filter((f) => /\.(jpe?g|png)$/i.test(f.name)).slice(0, several ? 32 : 1);
    status.replaceChildren();
    if (!files.length) { status.append(problem("Please choose a JPG or PNG photo.")); return; }
    picked = files; send.disabled = false;
    if (several) {
      drop.replaceChildren(input, h("h2", {}, `${files.length} ${files.length === 1 ? "photo" : "photos"} ready`),
        h("p", { class: "soft small" }, files.slice(0, 6).map((f) => f.name).join(", ") + (files.length > 6 ? " and more" : "")),
        h("button", { type: "button", onclick: () => input.click() }, "Choose different photos"));
    } else {
      drop.className = "drop has";
      drop.replaceChildren(input, h("img", { src: URL.createObjectURL(files[0]), alt: "The photo you chose" }));
      again.hidden = false;
    }
  }
  const again = h("button", { type: "button", class: "plain", hidden: true, onclick: () => input.click() }, "Choose a different photo");
  empty();
  input.addEventListener("change", () => input.files.length && choose(input.files));
  for (const e of ["dragover", "dragleave", "drop"]) drop.addEventListener(e, (ev) => {
    ev.preventDefault(); drop.classList.toggle("over", e === "dragover");
    if (e === "drop") choose(ev.dataTransfer.files);
  });

  const eye = h("fieldset", { class: "field" }, h("legend", {}, "Which eye?"), h("div", { class: "choices" },
    [["OD", "Right"], ["OS", "Left"], ["unknown", "Not sure"]].map(([v, t]) => h("label", {}, h("input", { type: "radio", name: "laterality", value: v, checked: v === "unknown" }), t))));
  const today = new Date(Date.now() - new Date().getTimezoneOffset() * 6e4).toISOString().slice(0, 10);
  const form = h("form", { onsubmit: submit },
    several
      ? h("div", { class: "field" }, h("label", { for: "prefix" }, "Name for this group ", h("span", { class: "soft" }, "(optional)")), h("input", { id: "prefix", name: "patient_id_prefix", maxlength: "64", placeholder: "For example: clinic-A" }))
      : h("div", { class: "field" }, h("label", { for: "pid" }, "Patient ID"), h("input", { id: "pid", name: "patient_id", required: true, maxlength: "64", autocomplete: "off" }), h("p", { class: "soft small", style: "margin-top:6px" }, "Use a number or code, not a real name.")),
    several ? null : eye,
    several ? null : h("details", { class: "field" }, h("summary", {}, "More details (optional)"),
      h("div", { class: "pair" },
        h("div", { class: "field" }, h("label", { for: "age" }, "Age"), h("input", { id: "age", name: "age", type: "number", min: "0", max: "120" })),
        h("div", { class: "field" }, h("label", { for: "sex" }, "Sex"), h("select", { id: "sex", name: "gender" }, ["", "Female", "Male", "Other"].map((v) => h("option", { value: v }, v || "Not stated"))))),
      h("div", { class: "pair" },
        h("div", { class: "field" }, h("label", { for: "date" }, "Photo date"), h("input", { id: "date", name: "screening_date", type: "date", value: today })),
        h("div", { class: "field" }, h("label", { for: "visit" }, "Visit number"), h("input", { id: "visit", name: "encounter_id", maxlength: "64" }))),
      h("div", { class: "field" }, h("label", { for: "notes" }, "Notes"), h("textarea", { id: "notes", name: "clinical_notes", maxlength: "2000" }))),
    status, h("div", { class: "row" }, send));

  async function submit(event) {
    event.preventDefault();
    if (!picked) return;
    const data = new FormData(form);
    send.disabled = true;
    const start = Date.now();
    const text = h("span", {}, several ? "Sending the photos" : "Checking the photo");
    status.replaceChildren(h("p", { class: "wait", role: "status" }, h("span", { class: "spin" }), text));
    const clock = several ? 0 : setInterval(() => { text.textContent = `Checking the photo. ${Math.round((Date.now() - start) / 1000)} seconds so far.`; }, 1000);
    try {
      if (several) {
        picked.forEach((f) => data.append("files", f));
        const { job } = await getJson("/api/batches", { method: "POST", body: data });
        location.hash = `#/group/${job.id}`;
      } else {
        data.append("file", picked[0]);
        const result = await getJson("/api/screen", { method: "POST", body: data });
        location.hash = `#/record/${result.screening_id}`;
      }
    } catch (err) { status.replaceChildren(problem(err.message)); send.disabled = false; }
    finally { clearInterval(clock); }
  }

  const samples = h("div", { class: "samples" });
  show(h("h1", {}, several ? "Screen several photos" : "Check a retina photo for diabetic eye disease"),
    h("p", { class: "lead" }, several ? "Each photo is saved as its own record, one after another." : "Add one photo of the back of the eye. You get a grade, a next step, and the marks the model found."),
    h("div", { class: "two" },
      h("div", {}, drop, h("div", { class: "row between", style: "margin-top:8px" }, again,
        several ? h("a", { href: "#/" }, "Screen one photo instead") : h("a", { href: "#/several" }, "Screen several photos"))),
      form),
    several ? null : h("section", { style: "margin-top:56px" }, h("h2", {}, "No photo? Try a sample"), h("p", { class: "soft small" }, "These photos were not used for training. The grade under each one is the dataset label, not a result from this tool."), samples));

  if (several) return;
  try {
    const here = pageNumber;
    const { samples: all } = await getJson("/api/samples");
    if (here !== pageNumber) return;
    for (let g = 0; g < 5; g++) {
      const s = all.find((x) => x.folder === "held_out" && x.name.startsWith(`grade_${g}_`));
      if (!s) continue;
      samples.append(h("button", { type: "button", onclick: async () => {
        const blob = await (await api(s.url)).blob();
        choose([new File([blob], s.name, { type: blob.type })]);
        const id = document.getElementById("pid"); if (!id.value) id.value = `SAMPLE-${g}`;
        window.scrollTo({ top: 0 }); send.focus({ preventScroll: true });
      } }, h("img", { src: s.url, alt: "", loading: "lazy" }), `${g}: ${GRADES[g]}`));
    }
  } catch { samples.append(h("p", { class: "soft" }, "Samples are not available.")); }
}

/* ---------- progress of a group ---------- */
async function groupPage(id) {
  const here = pageNumber;
  const list = h("div", {}, waiting("Loading"));
  show(h("h1", {}, "Your photos"), list);
  while (here === pageNumber) {
    let job;
    try { job = await getJson(`/api/batches/${encodeURIComponent(id)}`); }
    catch (err) { list.replaceChildren(problem(err.message)); return; }
    if (here !== pageNumber) return;
    const items = job.items || [];
    const done = items.filter((i) => i.status === "done" || i.status === "failed").length;
    list.replaceChildren(
      done < items.length ? waiting(`${done} of ${items.length} finished`) : h("p", { role: "status" }, `All ${items.length} photos are finished.`),
      h("table", { class: "cards" }, h("thead", {}, h("tr", {}, ["Photo", "Patient ID", "Status"].map((t) => h("th", { scope: "col" }, t)))),
        h("tbody", {}, items.map((i) => h("tr", {}, h("td", { "data-label": "Photo" }, i.filename || ""), h("td", { "data-label": "Patient ID" }, i.patient_id || ""),
          h("td", { "data-label": "Status" }, i.status === "done" ? h("a", { href: `#/record/${i.screening_id}` }, "Open result") : i.status === "failed" ? `Could not be screened: ${i.error || "unknown reason"}` : i.status === "running" ? "Checking now" : "Waiting"))))));
    if (done >= items.length) return;
    await new Promise((r) => setTimeout(r, 1500));
  }
}

/* ---------- one result ---------- */
function gradeScale(grade) {
  return h("ol", { class: "scale", "aria-label": "Grade from 0 to 4" }, GRADES.map((name, i) => h("li", { "aria-current": i === grade ? "true" : null }, h("b", {}, i), name)));
}

function viewer(paths, colours) {
  const views = [["fundus", "Photo", "The photo, cropped to the retina."],
    ["red_free", "Red-free", "Green light only, with more contrast. Small bleeds and vessels are easier to see."],
    ["lesion_overlay", "Marks", "Outlines drawn by the lesion model. They can be wrong, and small spots are often missed."],
    ["anatomy_overlay", "Vessels and disc", "Vessels, the optic disc, and the centre of vision with a circle one disc width around it."],
    ["gradcam_overlay", "Where it looked", "A rough guide to the areas that raised the grade. It does not outline disease."]].filter(([k]) => paths[k]);
  if (!views.length) return h("p", { class: "soft" }, "No pictures were saved for this record.");
  const picture = h("div", { class: "viewer" });
  const text = h("p", { class: "soft small", style: "margin-top:10px" });
  const legend = h("ul", { class: "key" }, colours.map((c) => h("li", {}, h("i", { style: `--c:${c.colour}` }), c.label)));
  const tabs = h("div", { class: "tabs", role: "group", "aria-label": "Choose a view" }, views.map(([k, name]) => h("button", { type: "button", "data-view": k, onclick: () => select(k) }, name)));
  const cache = {};
  function select(k) {
    for (const b of tabs.children) b.setAttribute("aria-pressed", String(b.dataset.view === k));
    const [, name, about] = views.find((v) => v[0] === k);
    if (!cache[k]) { cache[k] = h("img", { alt: `${name}: ${about}` }); fill(cache[k], paths[k]); }
    picture.replaceChildren(cache[k]); text.textContent = about; legend.hidden = k !== "lesion_overlay";
  }
  select("fundus" in paths ? "fundus" : views[0][0]);
  return h("div", {}, tabs, picture, text, legend);
}

function reviewForm(id, review, grade) {
  const box = h("section", {});
  const said = { agree: "Agreed with the grade", change: "Changed the grade", ungradable: "Said the photo cannot be graded" };
  function saved(r) {
    box.replaceChildren(h("h2", {}, "Checked by a person"), facts([["Outcome", said[r.outcome] || r.outcome], r.reviewer_grade != null && ["Their grade", `${r.reviewer_grade}: ${GRADES[r.reviewer_grade]}`],
      r.reviewer && ["Name", r.reviewer], r.comment && ["Comment", r.comment], ["Date", when(r.reviewed_at)]]), h("button", { class: "plain", type: "button", onclick: edit }, "Change this"));
  }
  function edit() {
    const status = h("div", { "aria-live": "polite" });
    const pick = h("div", { class: "field", hidden: true }, h("label", { for: "right-grade" }, "Correct grade"), h("select", { id: "right-grade", name: "grade" }, h("option", { value: "" }, "Choose a grade"), GRADES.map((g, i) => h("option", { value: String(i) }, `${i}: ${g}`))));
    const options = [grade != null && ["agree", "I agree"], ["change", grade != null ? "The grade is wrong" : "Give a grade"], ["ungradable", "Cannot be graded"]].filter(Boolean);
    const form = h("form", { onsubmit: async (e) => {
      e.preventDefault();
      const data = new FormData(form);
      if (!data.get("outcome")) { status.replaceChildren(problem("Choose one answer.")); return; }
      if (data.get("outcome") === "change" && data.get("grade") === "") { status.replaceChildren(problem("Choose the correct grade.")); return; }
      if (data.get("outcome") !== "change") data.delete("grade");
      try { saved(await getJson(`/api/screenings/${id}/review`, { method: "POST", body: data })); } catch (err) { status.replaceChildren(problem(err.message)); }
    } }, h("fieldset", { class: "field" }, h("legend", {}, "Is the grade right?"), h("div", { class: "choices" }, options.map(([v, t]) => h("label", {}, h("input", { type: "radio", name: "outcome", value: v, onchange: () => { pick.hidden = v !== "change"; } }), t)))),
      pick, h("div", { class: "field" }, h("label", { for: "who" }, "Your name ", h("span", { class: "soft" }, "(optional)")), h("input", { id: "who", name: "reviewer", maxlength: "120" })),
      h("div", { class: "field" }, h("label", { for: "why" }, "Comment ", h("span", { class: "soft" }, "(optional)")), h("textarea", { id: "why", name: "comment", maxlength: "2000" })), status, h("button", { type: "submit" }, "Save check"));
    box.replaceChildren(h("h2", {}, "Check this result"), h("p", { class: "soft small" }, "For an eye doctor or trained grader."), form);
  }
  review ? saved(review) : edit();
  return box;
}

async function recordPage(id) {
  show(waiting("Loading the result"));
  const here = pageNumber;
  const [record, meta, health] = await Promise.all([getJson(`/api/screenings/${encodeURIComponent(id)}`), getJson("/api/grades"), getJson("/api/health")]);
  if (here !== pageNumber) return;
  const r = record.result, g = r.grading || {}, q = r.quality || {}, les = r.lesions || {}, mac = r.macula || {}, patient = r.patient || {};
  const [title, tone] = DECISIONS[r.decision] || [r.decision || "No decision", "warn"];
  const old = r.model_version !== health.model_version;
  const grade = g.grade ?? null;
  const count = (k) => typeof les[k] === "object" && les[k] ? les[k].total : les[k];
  const status = h("div", {});
  show(
    h("p", { class: "soft" }, `Patient ${record.patient_id || "without ID"}, ${(EYES[patient.laterality] || "eye not stated").toLowerCase()}, ${when(record.created_at)}`),
    old ? h("div", { class: "note warn" }, "This record was made by an older model. Screen the photo again before you use it.") : null,
    h("div", { class: `answer tone-${TONE[r.urgency] || tone}` }, h("h1", {}, title), h("p", {}, r.decision_reason || ""),
      r.timing ? h("p", {}, h("strong", {}, r.urgency === "Retake" ? "Next: " : `${r.urgency}: `), r.timing) : null,
      (r.flags || []).length ? h("ul", {}, r.flags.map((f) => h("li", {}, f))) : null,
      (r.photo_advice || []).length ? h("ul", {}, r.photo_advice.map((f) => h("li", {}, f))) : null),
    h("div", { class: "two" },
      h("div", {}, viewer(r.artifact_paths || {}, meta.lesions || [])),
      h("div", {},
        h("section", {}, h("h2", {}, grade == null ? "No grade given" : `Grade ${grade}: ${GRADES[grade]}`), gradeScale(grade),
          facts([["Chance of disease that needs a specialist", percent(g.p_referable)], r.referable_threshold != null && ["Referral limit", percent(r.referable_threshold)], ["Chance of severe disease", percent(g.p_vt)],
            ["Photo quality", q.overall == null ? "Not available" : `${{ GOOD: "Good", BORDERLINE: "Borderline", BAD: "Not usable" }[q.label] || q.label}, ${Math.round(q.overall)} of 100`],
            ["Similar to the training photos", { LOW: "Yes", MEDIUM: "Partly", HIGH: "No" }[(r.ood || {}).level] || "Not available"]])),
        les.available === false || (old && !r.macula) ? null : h("section", {}, h("h2", {}, "Marks on the photo"),
          facts([...(meta.lesions || []).map((l) => [l.label, String(count(l.id) ?? "Not available")]),
            ["Exudates near the centre of vision", mac.exudates_near_fovea == null ? "Not available" : mac.exudates_near_fovea ? "Yes" : "None marked"], ["New vessels", "Not checked"]]),
          h("p", { class: "soft small", style: "margin-top:10px" }, "Counts are approximate. The grade comes from a separate model, not from these counts.")),
        g.probabilities && !old ? h("details", { class: "field" }, h("summary", {}, "Chance of each grade"), facts(g.probabilities.map((p, i) => [`${i}: ${GRADES[i]}`, percent(p)]))) : null,
        reviewForm(id, record.review, grade), status,
        h("div", { class: "row" },
          h("button", { class: "main", type: "button", onclick: () => download(r.report_url, `${id}.pdf`).catch((e) => status.replaceChildren(problem(e.message))) }, "Download PDF"),
          h("a", { class: "button", href: "#/" }, "Screen another"),
          h("button", { class: "plain", type: "button", onclick: async () => { if (await remove(id, record.patient_id)) location.hash = "#/records"; } }, "Delete record")))));
}

async function remove(id, patient) {
  if (!confirm(`Delete the record for patient ${patient || id}? The photo copies and the PDF are deleted too. This cannot be undone.`)) return false;
  try { await api(`/api/screenings/${encodeURIComponent(id)}`, { method: "DELETE" }); return true; } catch (err) { alert(err.message); return false; }
}

/* ---------- records ---------- */
async function recordsPage() {
  const list = h("div", {}, waiting("Loading records"));
  const search = h("input", { id: "find", type: "search", placeholder: "Patient ID or record number" });
  let timer, ask = 0;
  search.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(load, 250); });
  show(h("div", { class: "row between" }, h("h1", {}, "Records"), h("button", { type: "button", onclick: () => download("/api/screenings.csv", "screenings.csv").catch((e) => list.prepend(problem(e.message))) }, "Download list (CSV)")),
    h("div", { class: "field", style: "max-width:420px;margin-top:16px" }, h("label", { for: "find" }, "Search"), search), list);
  async function load() {
    const mine = ++ask;
    try {
      const { screenings: rows } = await getJson("/api/screenings?limit=200&search=" + encodeURIComponent(search.value.trim()));
      if (mine !== ask) return;
      if (!rows.length) { list.replaceChildren(h("p", { class: "soft" }, search.value ? "No records match." : "No records yet. Screen a photo to make the first one.")); return; }
      list.replaceChildren(h("table", { class: "cards" }, h("thead", {}, h("tr", {}, ["Patient", "Eye", "Date", "Grade", "Next step", "Checked", ""].map((t) => h("th", { scope: "col" }, t)))),
        h("tbody", {}, rows.map((s) => {
          const [name, tone] = DECISIONS[s.decision] || [s.decision, "warn"];
          const row = h("tr", {}, h("td", { "data-label": "Patient" }, h("a", { href: `#/record/${s.screening_id}` }, s.patient_id || "No ID")), h("td", { "data-label": "Eye" }, { OD: "Right", OS: "Left" }[s.laterality] || "Not stated"),
            h("td", { "data-label": "Date" }, when(s.created_at)), h("td", { "data-label": "Grade" }, s.grade == null ? "None" : `${s.grade}: ${GRADES[s.grade]}`),
            h("td", { "data-label": "Next step" }, h("span", { class: `dot tone-${tone}` }, name)), h("td", { "data-label": "Checked" }, s.review ? "Yes" : "No"),
            h("td", { "data-label": "" }, h("button", { class: "plain small", type: "button", style: "min-height:0;padding:0", "aria-label": `Delete record for ${s.patient_id || s.screening_id}`, onclick: async () => { if (await remove(s.screening_id, s.patient_id)) row.remove(); } }, "Delete")));
          return row;
        }))));
    } catch (err) { list.replaceChildren(problem(err.message)); }
  }
  await load();
}

/* ---------- accuracy ---------- */
const range = (w) => w && w.point != null ? `${percent(w.lower, 0)} to ${percent(w.upper, 0)}` : "";
async function accuracyPage() {
  show(waiting("Loading test results"));
  const here = pageNumber;
  const data = await getJson("/api/evaluation");
  if (here !== pageNumber) return;
  const all = data.results, t = all.test_metrics;
  if (!t) { show(h("h1", {}, "How accurate is it?"), h("p", {}, data.note)); return; }
  const old = all.old_metrics, m = all.messidor_metrics, om = all.old_messidor_metrics, L = (all.lesions || {}).classes;
  const most = t.confusion_matrix.map((r) => r.reduce((a, b) => a + b, 0));
  show(h("h1", {}, "How accurate is it?"),
    h("p", { class: "lead" }, `Tested on ${t.n + t.not_graded} photos from the same public dataset as the training photos (APTOS 2019, India)${m ? `, and on ${m.n.toLocaleString("en")} photos from France` : ""}. None of them was used for training.`),
    data.matches_current_model ? null : h("div", { class: "note warn" }, "These results belong to a different version of the grading model. Run the tests again."),
    m ? h("section", {}, h("h2", {}, "On photos from other hospitals"),
      h("div", { class: "note alert" }, `It missed many more eyes there. In ${m.n.toLocaleString("en")} photos from France (Messidor-2), the grading model found ${percent(m.sensitivity.point, 1)} of eyes needing a specialist, not ${percent(t.sensitivity.point, 1)}. After all the safety rules, ${m.workflow.referable_not_sent_home.of - m.workflow.referable_not_sent_home.count} of ${m.workflow.referable_not_sent_home.of} such eyes still got "routine follow-up". Do not rely on a "routine" result.`),
      h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, ["", "India, same dataset as training", "France, other hospitals", om && "France, old model"].filter((x) => x !== null && x !== undefined).map((x, i) => h("th", { scope: "col", class: i ? "num" : null }, x)))),
        h("tbody", {}, [["Eyes needing a specialist found", "sensitivity"], ["Other eyes not referred", "specificity"], ["Weighted kappa", "quadratic_kappa"], ["Exact grade right", "accuracy"]].map(([n, k]) => h("tr", {}, h("td", {}, n), [t, m, om].filter(Boolean).map((x) => h("td", { class: "num" }, k === "quadratic_kappa" ? x[k].point.toFixed(3) : percent(x[k].point, 1))))))))) :
      h("div", { class: "note warn" }, "Not tested on another dataset yet, so nobody knows how well the tool works elsewhere."),
    h("h2", {}, "On photos like the training photos"),
    h("div", { class: "figures" },
      h("div", {}, h("strong", {}, percent(t.sensitivity.point, 1)), h("span", {}, `of eyes needing a specialist were found (range ${range(t.sensitivity)})`)),
      h("div", {}, h("strong", {}, percent(t.specificity.point, 1)), h("span", {}, `of other eyes were correctly not referred (range ${range(t.specificity)})`)),
      h("div", {}, h("strong", {}, t.quadratic_kappa.point.toFixed(3)), h("span", {}, "agreement with the labels, where 1 is perfect (weighted kappa)")),
      h("div", {}, h("strong", {}, percent(t.accuracy.point, 1)), h("span", {}, "of photos got exactly the right grade"))),
    h("div", { class: "two" },
      h("section", {}, h("h2", {}, "Right and wrong grades"), h("div", { class: "scroll" }, h("table", { class: "matrix" }, h("caption", {}, "Each row is the labelled grade. Each column is the model's grade."),
        h("thead", {}, h("tr", {}, h("td", {}), GRADES.map((_, i) => h("th", { scope: "col" }, i)))),
        h("tbody", {}, t.confusion_matrix.map((row, i) => h("tr", {}, h("th", { scope: "row" }, `${i} ${GRADES[i]}`), row.map((v, j) => { const a = most[i] ? v / most[i] : 0; return h("td", { style: `background:rgba(22,22,22,${(0.03 + 0.82 * a * a).toFixed(2)});color:${a > 0.83 ? "#fff" : "#161616"}` }, v); }))))))),
      h("section", {}, h("h2", {}, "Found in each grade"), h("table", {}, h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Labelled grade"), h("th", { scope: "col", class: "num" }, "Exact grade"), h("th", { scope: "col", class: "num" }, "Called referable"))),
        h("tbody", {}, GRADES.map((n, i) => { const a = t.recall_by_grade[i], b = t.called_referable_by_true_grade[i]; return h("tr", {}, h("td", {}, `${i} ${n}`), h("td", { class: "num" }, `${a.count} of ${a.of}`), h("td", { class: "num" }, `${b.count} of ${b.of}`)); }))))),
    old ? h("section", {}, h("h2", {}, "Before and after the rebuild"), h("div", { class: "scroll" }, h("table", {}, h("caption", {}, "Both models, same test photos."), h("thead", {}, h("tr", {}, ["", "Old model", "New model"].map((x, i) => h("th", { scope: "col", class: i ? "num" : null }, x)))),
      h("tbody", {}, [["Weighted kappa", "quadratic_kappa"], ["Eyes needing a specialist found", "sensitivity"], ["Other eyes not referred", "specificity"], ["Exact grade right", "accuracy"]].map(([n, k]) => h("tr", {}, h("td", {}, n), [old, t].map((x) => h("td", { class: "num" }, k === "quadratic_kappa" ? x[k].point.toFixed(3) : percent(x[k].point, 1))))))))) : null,
    h("div", { class: "two" },
      L ? h("section", {}, h("h2", {}, "Marks on the photo"), h("table", {}, h("caption", {}, `Tested on ${all.lesions.photos} photos outlined by experts (IDRiD).`), h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Type"), h("th", { scope: "col", class: "num" }, "Spots found"), h("th", { scope: "col", class: "num" }, "Overlap (Dice)"))),
        h("tbody", {}, [["microaneurysms", "Microaneurysms"], ["hemorrhages", "Haemorrhages"], ["hard_exudates", "Hard exudates"], ["soft_exudates", "Cotton wool spots"], ["optic_disc", "Optic disc"]].map(([k, n]) => h("tr", {}, h("td", {}, n), h("td", { class: "num" }, percent(L[k].lesions_found)), h("td", { class: "num" }, L[k].dice.toFixed(2))))))) : null,
      h("section", {}, h("h2", {}, "Other parts"), facts([all.vessels && [`Vessel overlap (${all.vessels.photos} photos)`, all.vessels.dice.toFixed(2)],
        all.landmarks && ["Centre of vision found within half a disc width", percent(all.landmarks.fovea.within_half_disc_width)],
        all.quality && ["Good photos accepted", percent(all.quality.clean_accepted)], all.quality && ["Photos damaged on purpose, caught", percent(all.quality.damaged_rejected_or_flagged)],
        all.heatmap && ["Heatmap peak on or beside a lesion", percent(all.heatmap.peak_on_or_next_to_lesion)]]))));
}

/* ---------- activity ---------- */
async function activityPage() {
  show(waiting("Loading activity"));
  const here = pageNumber;
  const [stats, drift, audit] = await Promise.all([getJson("/api/stats"), getJson("/api/drift"), getJson("/api/audit?limit=50")]);
  if (here !== pageNumber) return;
  const rv = stats.reviews || {};
  const word = (e) => e.event_type === "delete" ? "Deleted" : e.event_type === "review" ? "Checked by a person" : e.event_type === "batch_screen" ? "Screened in a group" : "Screened";
  const events = (audit.events || []).slice().sort((a, b) => String(b.timestamp_utc).localeCompare(String(a.timestamp_utc)));
  show(h("h1", {}, "Activity"), h("p", { class: "lead" }, "What has been screened on this computer."),
    h("div", { class: "two" },
      h("section", {}, h("h2", {}, `${stats.total_screenings} records`), facts(Object.entries(DECISIONS).map(([k, [n]]) => [n, String((stats.by_decision || {})[k] || 0)]))),
      h("section", {}, h("h2", {}, `${rv.reviewed || 0} checked by a person`), facts([["Same grade as the model", `${rv.same_grade || 0} of ${rv.graded_by_both || 0}`], ["Model grade was too low", String(rv.model_too_low || 0)], ["Model grade was too high", String(rv.model_too_high || 0)], ["Photo could not be graded", String(rv.ungradable || 0)]]))),
    h("section", {}, h("h2", {}, "Is the mix of grades changing?"), h("p", { class: "text" }, !drift.available ? `This compares the latest 50 records with the 50 before. It needs at least ${drift.minimum_total} records; there are ${drift.total}.`
      : drift.psi_grade == null ? "There are not enough earlier records to compare with yet."
      : `${drift.psi_grade < 0.1 ? "No real change" : drift.psi_grade < 0.25 ? "Some change" : "A large change. Check the camera, the patients and the photo quality"} (stability index ${drift.psi_grade.toFixed(2)}).`)),
    h("section", {}, h("h2", {}, "Log"), events.length ? h("table", { class: "cards" }, h("caption", {}, "Newest first. Names and notes are never written to this log."), h("thead", {}, h("tr", {}, ["When", "What", "Patient ID", "Grade"].map((t) => h("th", { scope: "col" }, t)))),
      h("tbody", {}, events.map((e) => h("tr", {}, h("td", { "data-label": "When" }, when(e.timestamp_utc)), h("td", { "data-label": "What" }, word(e)), h("td", { "data-label": "Patient ID" }, e.patient_id || ""), h("td", { "data-label": "Grade" }, e.grade ?? "None"))))) : h("p", { class: "soft" }, "Nothing yet.")));
}

/* ---------- about ---------- */
async function aboutPage() {
  show(waiting("Loading"));
  const here = pageNumber;
  const health = await getJson("/api/health");
  if (here !== pageNumber) return;
  const names = { grading: "Grading", quality: "Photo quality", lesions: "Lesion marks", vessel: "Vessels", landmarks: "Optic disc and centre of vision", reference_statistics: "Unusual photo check", onnx: "Faster version for small computers" };
  const input = h("input", { id: "key", type: "password", autocomplete: "off", value: key() });
  const saved = h("p", { class: "soft small", role: "status" });
  const steps = [["Quality", "A photo that is too poor is not graded."], ["Grade", "One model gives a grade from 0 to 4, on the international scale."], ["Marks", "Other models outline bleeds, exudates, vessels and the optic disc."], ["Next step", "Fixed rules turn this into a referral, a check by a person, or routine follow-up. Signs of severe disease are always referred."]];
  show(h("h1", {}, "About"), h("div", { class: "two", style: "margin-top:24px" },
    h("div", { class: "text" },
      h("section", {}, h("h2", {}, "What it does"), h("p", {}, "Diabetes can damage the small vessels at the back of the eye. This is called diabetic retinopathy. It often has no symptoms until sight is lost, so people with diabetes need regular eye photos. This tool sorts those photos."), h("ol", {}, steps.map(([a, b]) => h("li", {}, h("strong", {}, a + ". "), b)))),
      h("section", {}, h("h2", {}, "What it cannot do"), h("ul", {}, ["It is not approved for medical use and has not been tested in a clinic.", "It cannot see new vessels directly or measure swelling of the retina. That needs an examination and an OCT scan.", "It only sees the part of the retina in the photo.", "It does not check for glaucoma, cataract or other eye diseases.", "It misses many eyes that need a specialist when the photos come from other hospitals. See the Accuracy page.", "It has not been tested for fairness between ages, sexes or ethnic groups."].map((t) => h("li", {}, t)))),
      h("section", {}, h("h2", {}, "Privacy"), h("p", {}, "Photos and records stay on this computer. Nothing is sent to the internet. Use codes instead of names."))),
    h("div", {},
      h("section", {}, h("h2", {}, "Models in use"), facts([...Object.entries(health.models).filter(([k]) => names[k]).map(([k, v]) => [names[k], /^loaded/.test(v) ? "Ready" : /^off/.test(v) ? "Off" : v]), ["Runs on", /cuda/.test(health.device) ? "Graphics card" : "Processor"], ["Version", health.model_version]])),
      h("section", {}, h("h2", {}, "Access key"), h("p", { class: "soft small" }, "Only needed if this server was set up with a key. It is kept until you close the tab."),
        h("form", { onsubmit: (e) => { e.preventDefault(); try { input.value ? sessionStorage.setItem("retinascan-key", input.value) : sessionStorage.removeItem("retinascan-key"); saved.textContent = "Saved."; } catch { saved.textContent = "Your browser blocked saving."; } } }, h("label", { for: "key" }, "Key"), h("div", { class: "row", style: "flex-wrap:nowrap" }, input, h("button", { type: "submit" }, "Save")), saved)))));
}

/* ---------- pages ---------- */
async function route() {
  pageNumber++;
  const [page = "", id] = location.hash.replace(/^#\/?/, "").split("/");
  const pages = { "": ["screen", screenPage, "Screen a photo"], several: ["screen", screenPage, "Screen several photos"], group: ["screen", () => groupPage(id), "Your photos"], record: ["records", () => recordPage(id), "Result"], records: ["records", recordsPage, "Records"], accuracy: ["accuracy", accuracyPage, "Accuracy"], activity: ["activity", activityPage, "Activity"], about: ["about", aboutPage, "About"] };
  const [name, open, title] = pages[page] || pages[""];
  document.title = `${title} | RetinaScan`;
  for (const a of document.querySelectorAll("nav a")) a.dataset.page === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  window.scrollTo(0, 0);
  try { await open(); } catch (err) { show(h("h1", {}, "This page could not be opened"), problem(err.message)); }
}
window.addEventListener("hashchange", () => { route(); main.focus({ preventScroll: true }); });
route();
