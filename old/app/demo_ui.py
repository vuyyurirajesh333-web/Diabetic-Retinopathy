"""
RetinaScan AI — Professional diabetic retinopathy screening application.
"""
from __future__ import annotations

import os
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.constants import DISCLAIMER, GRADE_NAMES, MODEL_VERSION
from src.core.image_utils import decode_image_bytes, validate_upload
from src.core.model_registry import get_registry
from src.core.pipeline import run_screening
from src.db.screening_db import ScreeningDB
from src.report.pdf_report import generate_pdf_report

_page_cfg = {
    "page_title": "RetinaScan AI",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}
if (ROOT / "assets" / "favicon.png").exists():
    _page_cfg["page_icon"] = str(ROOT / "assets" / "favicon.png")
st.set_page_config(**_page_cfg)

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:wght@500;600&display=swap');

:root {
  --navy: #0A2540;
  --teal: #0D9488;
  --blue: #1B4F72;
  --bg: #F5F7FA;
  --card: #FFFFFF;
  --border: #E2E8F0;
  --text: #1A2332;
  --muted: #64748B;
}

html, body, [class*="css"] {
  font-family: 'IBM Plex Sans', sans-serif;
  color: var(--text);
}

.stApp { background: var(--bg); }

.block-container {
  padding-top: 1.4rem;
  padding-bottom: 2rem;
  max-width: 1200px;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.brand-bar {
  background: var(--navy);
  color: white;
  padding: 1.1rem 1.4rem;
  border-radius: 10px;
  margin-bottom: 1.2rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.brand-bar h1 {
  font-family: 'IBM Plex Serif', serif;
  font-size: 1.55rem;
  margin: 0;
  font-weight: 600;
  letter-spacing: 0.02em;
}
.brand-bar p {
  margin: 0.2rem 0 0 0;
  opacity: 0.85;
  font-size: 0.92rem;
}
.brand-pill {
  background: rgba(13,148,136,0.2);
  border: 1px solid rgba(13,148,136,0.55);
  color: #99F6E4;
  padding: 0.35rem 0.75rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
}

.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.1rem 1.2rem;
  margin-bottom: 0.9rem;
}
.card h3 {
  margin: 0 0 0.35rem 0;
  font-size: 0.95rem;
  color: var(--muted);
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.card .value {
  font-size: 1.55rem;
  font-weight: 700;
  color: var(--navy);
  margin: 0;
}
.card .sub {
  color: var(--muted);
  font-size: 0.85rem;
  margin-top: 0.2rem;
}

.section-title {
  font-family: 'IBM Plex Serif', serif;
  color: var(--navy);
  font-size: 1.35rem;
  font-weight: 600;
  margin: 0.4rem 0 0.8rem 0;
}

.decision-box {
  border-left: 4px solid var(--teal);
  background: white;
  border: 1px solid var(--border);
  border-left-width: 4px;
  border-radius: 8px;
  padding: 0.9rem 1rem;
  margin: 0.6rem 0 1rem 0;
}
.decision-box.refer { border-left-color: #DC2626; }
.decision-box.review { border-left-color: #D97706; }
.decision-box.recapture { border-left-color: #7C3AED; }
.decision-box.routine { border-left-color: #059669; }

.disclaimer {
  background: #FFF7ED;
  border: 1px solid #FED7AA;
  color: #9A3412;
  border-radius: 8px;
  padding: 0.85rem 1rem;
  font-size: 0.86rem;
  line-height: 1.45;
  margin-top: 1rem;
}

.step-chip {
  display: inline-block;
  background: #E6FFFA;
  color: #0F766E;
  border: 1px solid #99F6E4;
  border-radius: 6px;
  padding: 0.2rem 0.55rem;
  font-size: 0.8rem;
  font-weight: 600;
  margin-bottom: 0.6rem;
}

div[data-testid="stSidebar"] {
  background: #FFFFFF;
  border-right: 1px solid var(--border);
}

.stButton > button {
  background: var(--navy);
  color: white;
  border: none;
  border-radius: 8px;
  font-weight: 600;
  padding: 0.5rem 1.1rem;
}
.stButton > button:hover {
  background: var(--blue);
  color: white;
}
</style>
""",
    unsafe_allow_html=True,
)


def _db() -> ScreeningDB:
    if "db" not in st.session_state:
        st.session_state.db = ScreeningDB()
    return st.session_state.db


def _ensure_state():
    defaults = {
        "nav": "Dashboard",
        "wizard_step": 1,
        "patient": {},
        "upload_bytes": None,
        "upload_name": None,
        "upload_path": None,
        "preview_bgr": None,
        "screening_result": None,
        "report_path": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _decision_class(decision: str) -> str:
    d = (decision or "").upper()
    if "REFER" in d:
        return "refer"
    if "RECAPTURE" in d:
        return "recapture"
    if "REVIEW" in d:
        return "review"
    return "routine"


def _metric_card(title: str, value: str, sub: str = ""):
    st.markdown(
        f"""
        <div class="card">
          <h3>{title}</h3>
          <p class="value">{value}</p>
          <div class="sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _cleanup_temp(path: str | None):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def brand_header():
    st.markdown(
        """
        <div class="brand-bar">
          <div>
            <h1>RetinaScan AI</h1>
            <p>Diabetic Retinopathy Screening Assistant</p>
          </div>
          <div class="brand-pill">Research screening support · Not a medical device</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_dashboard():
    st.markdown('<div class="section-title">Clinical Dashboard</div>', unsafe_allow_html=True)
    db = _db()
    stats = db.stats()
    registry = get_registry()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _metric_card("Total screenings", str(stats["total_screenings"]), "Stored locally")
    with c2:
        last = stats["last_screening_at"] or "None yet"
        _metric_card("Last screening", last[:19].replace("T", " ") if last != "None yet" else "—", "UTC timestamp")
    with c3:
        loaded = sum(1 for v in registry.summary().values() if v == "loaded")
        _metric_card("Models loaded", str(loaded), f"Version {MODEL_VERSION}")
    with c4:
        device = "CUDA" if "cuda" in str(registry.device) else "CPU"
        _metric_card("Compute", device, str(registry.device))

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Recent screenings")
        rows = db.list_screenings(limit=8)
        if not rows:
            st.info("No screenings stored yet. Start a new screening from the sidebar.")
        else:
            df = pd.DataFrame(rows)[
                [
                    "screening_id",
                    "created_at",
                    "patient_id",
                    "grade_name",
                    "decision",
                    "confidence",
                ]
            ]
            st.dataframe(df, use_container_width=True, hide_index=True)

        if stats["by_grade"]:
            st.markdown("#### Grade distribution (stored results only)")
            grade_df = pd.DataFrame(
                [{"Grade": k, "Count": v} for k, v in stats["by_grade"].items()]
            )
            st.bar_chart(grade_df.set_index("Grade"))

    with right:
        st.markdown("#### Quick actions")
        if st.button("Start new screening", use_container_width=True):
            st.session_state.nav = "New Screening"
            st.session_state.wizard_step = 1
            st.rerun()
        if st.button("Open screening history", use_container_width=True):
            st.session_state.nav = "History"
            st.rerun()

        st.markdown("#### Model status")
        status_rows = [{"Component": k, "Status": v} for k, v in registry.summary().items()]
        st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

        st.markdown("#### System")
        st.write(
            {
                "Application": "RetinaScan AI",
                "Model version": MODEL_VERSION,
                "Device": str(registry.device),
                "Database": str(Path("data/db/screenings.db").resolve()),
            }
        )

    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def page_new_screening():
    st.markdown('<div class="section-title">New Screening</div>', unsafe_allow_html=True)
    step = st.session_state.wizard_step
    steps = ["Patient", "Upload", "Analysis", "Results"]
    st.progress(step / 4.0, text=f"Step {step} of 4 — {steps[step-1]}")

    if step == 1:
        st.markdown('<span class="step-chip">Step 1 · Patient information</span>', unsafe_allow_html=True)
        with st.form("patient_form"):
            c1, c2 = st.columns(2)
            with c1:
                patient_id = st.text_input("Patient ID *", value=st.session_state.patient.get("patient_id", ""))
                age = st.number_input(
                    "Age",
                    min_value=0,
                    max_value=120,
                    value=int(st.session_state.patient.get("age") or 0),
                )
                screening_date = st.date_input(
                    "Screening date",
                    value=st.session_state.patient.get("screening_date") or date.today(),
                )
            with c2:
                patient_name = st.text_input(
                    "Patient name (optional)",
                    value=st.session_state.patient.get("patient_name", ""),
                )
                gender = st.selectbox(
                    "Gender (optional)",
                    ["", "Female", "Male", "Other", "Prefer not to say"],
                    index=0,
                )
            clinical_notes = st.text_area(
                "Relevant clinical information (optional)",
                value=st.session_state.patient.get("clinical_notes", ""),
                height=100,
            )
            submitted = st.form_submit_button("Continue to image upload")
            if submitted:
                if not patient_id.strip():
                    st.error("Patient ID is required.")
                else:
                    st.session_state.patient = {
                        "patient_id": patient_id.strip(),
                        "patient_name": patient_name.strip() or None,
                        "age": int(age) if age else None,
                        "gender": gender or None,
                        "screening_date": screening_date.isoformat(),
                        "clinical_notes": clinical_notes.strip() or None,
                    }
                    st.session_state.wizard_step = 2
                    st.rerun()

    elif step == 2:
        st.markdown('<span class="step-chip">Step 2 · Fundus image upload</span>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload fundus image (JPG / JPEG / PNG)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            data = uploaded.getvalue()
            ok, msg = validate_upload(uploaded.name, data)
            if not ok:
                st.error(msg)
            else:
                img = decode_image_bytes(data)
                st.session_state.upload_bytes = data
                st.session_state.upload_name = uploaded.name
                st.session_state.preview_bgr = img
                st.image(_bgr_to_rgb(img), caption=uploaded.name, use_container_width=True)
                st.success("Image validated and ready for analysis.")

        cols = st.columns(2)
        with cols[0]:
            if st.button("Back"):
                st.session_state.wizard_step = 1
                st.rerun()
        with cols[1]:
            if st.button("Run AI analysis", type="primary", disabled=st.session_state.preview_bgr is None):
                # Persist upload to managed temp file
                _cleanup_temp(st.session_state.upload_path)
                suffix = Path(st.session_state.upload_name or "image.jpg").suffix or ".jpg"
                tmp = tempfile.NamedTemporaryFile(
                    delete=False, suffix=suffix, dir=str(ROOT / "outputs" / "uploads")
                )
                Path(ROOT / "outputs" / "uploads").mkdir(parents=True, exist_ok=True)
                tmp.write(st.session_state.upload_bytes)
                tmp.close()
                st.session_state.upload_path = tmp.name
                st.session_state.wizard_step = 3
                st.rerun()

    elif step == 3:
        st.markdown('<span class="step-chip">Step 3 · AI analysis</span>', unsafe_allow_html=True)
        st.write("Running the screening pipeline on the uploaded fundus image…")
        with st.spinner("Analyzing image quality, lesions, grading, uncertainty, and explainability…"):
            try:
                result = run_screening(
                    image_path=st.session_state.upload_path,
                    img_bgr=st.session_state.preview_bgr,
                    patient=st.session_state.patient,
                    include_gradcam=True,
                    include_mc_dropout=False,
                )
                # Persist PDF + DB
                pdf_path = generate_pdf_report(result)
                result["report_path"] = pdf_path
                _db().save_screening(
                    result,
                    image_path=st.session_state.upload_path,
                    report_path=pdf_path,
                )
                _db().update_report_path(result["screening_id"], pdf_path)
                st.session_state.screening_result = result
                st.session_state.report_path = pdf_path
                st.session_state.wizard_step = 4
                st.rerun()
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                if st.button("Back to upload"):
                    st.session_state.wizard_step = 2
                    st.rerun()

    elif step == 4:
        render_results(st.session_state.screening_result)
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("New screening"):
                _cleanup_temp(st.session_state.upload_path)
                st.session_state.wizard_step = 1
                st.session_state.upload_bytes = None
                st.session_state.preview_bgr = None
                st.session_state.upload_path = None
                st.session_state.screening_result = None
                st.session_state.report_path = None
                st.session_state.patient = {}
                st.rerun()
        with c2:
            if st.button("Back to dashboard"):
                st.session_state.nav = "Dashboard"
                st.rerun()
        with c3:
            if st.session_state.report_path and Path(st.session_state.report_path).exists():
                with open(st.session_state.report_path, "rb") as f:
                    st.download_button(
                        "Download PDF report",
                        data=f.read(),
                        file_name=Path(st.session_state.report_path).name,
                        mime="application/pdf",
                    )


def render_results(result: dict | None):
    if not result:
        st.warning("No screening result available.")
        return

    st.markdown('<div class="section-title">Screening Results</div>', unsafe_allow_html=True)
    decision = result.get("decision", "Not available")
    st.markdown(
        f"""
        <div class="decision-box {_decision_class(decision)}">
          <strong>Triage decision:</strong> {decision}<br/>
          <span style="color:#475569">{result.get('decision_reason','')}</span><br/>
          <span style="color:#64748B;font-size:0.85rem">Screening ID: {result.get('screening_id')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    grading = result.get("grading") or {}
    quality = result.get("quality") or {}
    unc = result.get("uncertainty") or {}
    ood = result.get("ood") or {}
    domain = result.get("domain_shift") or {}
    lesions = result.get("lesions") or {}

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        g = grading.get("grade")
        _metric_card(
            "DR grade",
            f"{g} · {grading.get('grade_name')}" if g is not None else "Unavailable",
            result.get("grade_description") or "",
        )
    with m2:
        conf = unc.get("confidence")
        _metric_card("Confidence", f"{conf*100:.1f}%" if conf is not None else "N/A", f"Uncertainty: {unc.get('uncertainty_level')}")
    with m3:
        _metric_card("Image quality", f"{quality.get('overall', 'N/A')}%", quality.get("label", ""))
    with m4:
        _metric_card("OOD / Domain", f"{ood.get('level')} / {domain.get('level')}", "Empirical percentile scores")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Overview", "Lesions & anatomy", "Explainability", "Probabilities"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Fundus image**")
            st.image(_bgr_to_rgb(result["image"]["display_bgr"]), use_container_width=True)
        with c2:
            st.markdown("**Quality breakdown**")
            qdf = pd.DataFrame(
                [
                    {"Metric": "Focus", "Score": quality.get("focus")},
                    {"Metric": "Illumination", "Score": quality.get("illumination")},
                    {"Metric": "FOV", "Score": quality.get("fov")},
                    {"Metric": "Contrast", "Score": quality.get("contrast")},
                    {"Metric": "Artifacts", "Score": quality.get("artifact_level")},
                ]
            )
            st.dataframe(qdf, hide_index=True, use_container_width=True)
            st.caption(quality.get("plausibility_reason", ""))
            st.markdown("**Patient**")
            st.json(result.get("patient") or {})

    with tab2:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Lesion overlay**")
            st.image(_bgr_to_rgb(result["visuals"]["lesion_overlay"]), use_container_width=True)
        with c2:
            st.markdown("**Vessel overlay**")
            st.image(_bgr_to_rgb(result["visuals"]["vessel_overlay"]), use_container_width=True)
        with c3:
            st.markdown("**Optic disc overlay**")
            st.image(_bgr_to_rgb(result["visuals"]["disc_overlay"]), use_container_width=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {"Finding": "Microaneurysms", "Value": lesions.get("microaneurysms")},
                    {"Finding": "Hemorrhages", "Value": lesions.get("hemorrhages")},
                    {"Finding": "Exudates", "Value": lesions.get("exudates")},
                    {"Finding": "Neovascularization", "Value": lesions.get("neovascularization")},
                    {"Finding": "Total lesions", "Value": lesions.get("total_lesions")},
                    {"Finding": "Density / Mpx", "Value": round(float(lesions.get("density_per_million") or 0), 2)},
                    {"Finding": "Evidence", "Value": lesions.get("evidence")},
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.info(lesions.get("neovascularization_note", "Neovascularization: Not available"))

    with tab3:
        xai = result.get("explainability") or {}
        if xai.get("available") and xai.get("overlay") is not None:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Grad-CAM overlay (model attribution)**")
                st.image(_bgr_to_rgb(xai["overlay"]), use_container_width=True)
            with c2:
                st.markdown("**Lesion segmentation (separate)**")
                st.image(_bgr_to_rgb(result["visuals"]["lesion_overlay"]), use_container_width=True)
            st.caption(xai.get("method", ""))
            st.caption(xai.get("note", ""))
        else:
            st.warning(f"Explainability not available. {xai.get('note', '')}")

    with tab4:
        probs = grading.get("probabilities")
        if probs is not None:
            pdf = pd.DataFrame(
                {
                    "Grade": [f"{i} — {GRADE_NAMES[i]}" for i in range(5)],
                    "Probability": [float(p) for p in probs],
                }
            )
            st.bar_chart(pdf.set_index("Grade"))
            st.dataframe(
                pdf.assign({"Probability": lambda s: (s * 100).round(2).astype(str) + "%"}),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.warning(grading.get("error") or "Probabilities not available.")

    if st.session_state.report_path and Path(st.session_state.report_path).exists():
        with open(st.session_state.report_path, "rb") as f:
            st.download_button(
                "Download professional PDF report",
                data=f.read(),
                file_name=Path(st.session_state.report_path).name,
                mime="application/pdf",
                key="pdf_dl_results",
            )

    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def page_history():
    st.markdown('<div class="section-title">Screening History</div>', unsafe_allow_html=True)
    db = _db()
    search = st.text_input("Search by patient ID, name, or screening ID")
    rows = db.list_screenings(limit=100, search=search or None)
    if not rows:
        st.info("No matching screenings.")
        return
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    ids = [r["screening_id"] for r in rows]
    selected = st.selectbox("Open screening", ids)
    if selected:
        record = db.get_screening(selected)
        if record:
            st.write(
                {
                    "screening_id": record["screening_id"],
                    "created_at": record["created_at"],
                    "patient_id": record["patient_id"],
                    "grade_name": record["grade_name"],
                    "decision": record["decision"],
                    "confidence": record["confidence"],
                }
            )
            report_path = record.get("report_path")
            if report_path and Path(report_path).exists():
                with open(report_path, "rb") as f:
                    st.download_button(
                        "Download stored PDF report",
                        data=f.read(),
                        file_name=Path(report_path).name,
                        mime="application/pdf",
                    )
            else:
                st.caption("Stored PDF not found on disk. Re-run screening to regenerate.")


def page_about():
    st.markdown('<div class="section-title">About RetinaScan AI</div>', unsafe_allow_html=True)
    st.write(
        """
        RetinaScan AI is a research-oriented diabetic retinopathy screening assistant.
        It combines image quality assessment, lesion-aware clinical features, and an
        evidence-aware deep learning classifier to support screening workflows.

        **This software is not clinically validated and is not a medical device.**
        """
    )
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
    reg = get_registry()
    st.markdown("#### Loaded components")
    st.json(reg.summary())


def main():
    _ensure_state()
    Path(ROOT / "outputs" / "uploads").mkdir(parents=True, exist_ok=True)
    Path(ROOT / "outputs" / "reports").mkdir(parents=True, exist_ok=True)

    brand_header()

    with st.sidebar:
        st.markdown("### Navigation")
        nav = st.radio(
            "Go to",
            ["Dashboard", "New Screening", "History", "About"],
            index=["Dashboard", "New Screening", "History", "About"].index(st.session_state.nav),
            label_visibility="collapsed",
        )
        st.session_state.nav = nav
        st.markdown("---")
        st.caption(f"Model: {MODEL_VERSION}")
        st.caption("Local SQLite history · GPU-accelerated when available")

    if nav == "Dashboard":
        page_dashboard()
    elif nav == "New Screening":
        page_new_screening()
    elif nav == "History":
        page_history()
    else:
        page_about()


if __name__ == "__main__":
    main()
