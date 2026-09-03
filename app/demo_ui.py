import sys
from pathlib import Path

# Add project root to sys.path so that `src` and `simulink` are importable
sys.path.append(str(Path(__file__).parent.parent))

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import io
from contextlib import redirect_stdout

# Import project modules
from src.quality.utils import load_image, resize_image
from src.quality.quality_assessment import assess_image
from src.grading.ordinal import grade_with_ordinal
from src.lesions.lesion_analysis import analyze_lesions
from src.segmentation.retinal_structure import analyze_retinal_structure
from src.explainability.explainability import run_explainability_analysis
from src.triage.triage import run_triage
from src.report.report_generator import generate_clinical_report
from src.explainability.trust_panel import generate_trust_panel
from simulink.rural_digital_twin import print_simulation_report
from simulink.dynamic_allocation import run_dynamic_allocation_simulation

import onnxruntime as ort

def grade_with_onnx(img_bgr):
    """Run grading using ONNX model if available, else fallback to PyTorch."""
    try:
        # Load session once
        if not hasattr(grade_with_onnx, "session"):
            grade_with_onnx.session = ort.InferenceSession("models/grading_fusion_int8.onnx")
        session = grade_with_onnx.session

        # Preprocess image
        import cv2
        import numpy as np
        from PIL import Image
        import torchvision.transforms as transforms

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        img_tensor = transform(pil_img).unsqueeze(0).numpy()
        # Extract clinical features using existing function
        from src.grading.evidence_aware import extract_clinical_features
        clinical = extract_clinical_features(img_bgr).astype(np.float32).reshape(1, -1)

        # Run ONNX inference
        inputs = {"image": img_tensor, "clinical": clinical}
        logits = session.run(None, inputs)[0][0]
        probs = np.exp(logits) / np.sum(np.exp(logits))
        grade = int(np.argmax(probs))
        return grade, probs
    except Exception as e:
        print(f"ONNX inference failed: {e}, falling back to PyTorch")
        from src.grading.evidence_aware import grade_with_evidence
        return grade_with_evidence(img_bgr)

# Page config
st.set_page_config(page_title="RetinaScan AI", page_icon="🩺", layout="wide")

# ---------- Custom CSS ----------
st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Hero header */
    .hero {
        background: linear-gradient(135deg, #0D6EFD 0%, #00B4D8 100%);
        padding: 2rem 3rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 20px rgba(0,0,0,0.1);
    }
    .hero h1 {
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 1px;
    }
    .hero p {
        font-size: 1.2rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }

    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 10px rgba(0,0,0,0.05);
        border: 1px solid #E9ECEF;
        transition: transform 0.2s, box-shadow 0.2s;
        margin-bottom: 1rem;
        text-align: center;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.1);
    }
    .metric-icon {
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6C757D;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #212529;
        margin-top: 0.2rem;
    }

    /* Decision badge */
    .decision-badge {
        display: inline-block;
        padding: 8px 20px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 1rem;
        margin: 10px 0;
    }
    .badge-refer { background: #FFE5E5; color: #C0392B; border: 1px solid #F5B7B1; }
    .badge-review { background: #FEF9E7; color: #B7950B; border: 1px solid #F9E79F; }
    .badge-recapture { background: #E8DAEF; color: #6C3483; border: 1px solid #D2B4DE; }
    .badge-trust { background: #D5F5E3; color: #1E8449; border: 1px solid #A9DFBF; }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        border-bottom: 2px solid #E9ECEF;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1.1rem;
        font-weight: 600;
        padding: 0.8rem 1rem;
        color: #495057;
    }
    .stTabs [aria-selected="true"] {
        color: #0D6EFD !important;
        border-bottom: 3px solid #0D6EFD;
    }

    /* Sidebar */
    .sidebar .sidebar-content {
        background: #F8F9FA;
    }

    /* Buttons */
    .stButton>button {
        border-radius: 30px;
        background: #0D6EFD;
        color: white;
        font-weight: 600;
        padding: 0.6rem 2rem;
        border: none;
        box-shadow: 0 4px 10px rgba(13,110,253,0.3);
        transition: all 0.2s;
    }
    .stButton>button:hover {
        background: #0B5ED7;
        transform: scale(1.02);
        box-shadow: 0 6px 15px rgba(13,110,253,0.4);
    }

    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 700;
    }

    /* Trust panel */
    .trust-panel {
        background: #FFFFFF;
        border: 1px solid #E0E0E0;
        border-radius: 12px;
        padding: 20px;
        white-space: pre-line;
        font-family: 'Segoe UI', sans-serif;
        font-size: 0.95rem;
        line-height: 1.6;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        color: #212529;
    }

    /* Report panel */
    .report-panel {
        background: #FFFFFF;
        border: 1px solid #E0E0E0;
        border-radius: 12px;
        padding: 25px;
        white-space: pre-line;
        font-family: 'Segoe UI', sans-serif;
        font-size: 0.95rem;
        line-height: 1.6;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        color: #212529;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Helper functions ----------
def metric_card(label, value, icon=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

def decision_badge(decision):
    mapping = {
        "REFER TO DOCTOR": "badge-refer",
        "REFER TO OPHTHALMOLOGIST": "badge-refer",
        "HUMAN REVIEW": "badge-review",
        "RECAPTURE": "badge-recapture",
        "AI prediction trusted": "badge-trust"
    }
    css_class = mapping.get(decision, "badge-review")
    st.markdown(f'<span class="decision-badge {css_class}">{decision}</span>', unsafe_allow_html=True)

# ---------- Header ----------
st.markdown("""
<div class="hero">
    <h1>🩺 RetinaScan AI</h1>
    <p>Diabetic Retinopathy Screening & Decision Support System</p>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📤 Upload Fundus Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        img = resize_image(load_image(tmp_path))
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Uploaded Image", use_container_width=True)
        # Store in session
        st.session_state['image_path'] = tmp_path
        st.session_state['image'] = img
    else:
        st.info("Please upload a fundus image to begin.")

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("This system uses AI to screen for diabetic retinopathy. It evaluates image quality, detects lesions, grades severity, and provides a triage recommendation.")
    # Removed the © 2024 RetinaScan AI line as requested

# ---------- Main Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Screening", "🧠 Explainability", "📋 Clinical Report", "🌍 Rural Deployment"])

if 'image_path' in st.session_state and st.session_state.image_path:
    tmp_path = st.session_state.image_path
    img = st.session_state.image

    # Tab 1: Screening
    with tab1:
        st.markdown("## Screening Analysis")
        if st.button("Run Full Analysis", key="run_analysis"):
            with st.spinner("Running AI pipeline..."):
                triage_result = run_triage(tmp_path)
                trust_panel = generate_trust_panel(tmp_path)
                # Store results
                st.session_state['triage_result'] = triage_result
                st.session_state['trust_panel'] = trust_panel
                st.session_state['analysis_done'] = True

        if st.session_state.get('analysis_done', False):
            triage_result = st.session_state['triage_result']
            trust_panel = st.session_state['trust_panel']

            # Decision badge
            decision_badge(triage_result["decision"])

            # Metrics grid
            col1, col2, col3 = st.columns(3)
            with col1:
                metric_card("DR Level", f"Level {triage_result['grade']} ({triage_result['grade_name']})", "📊")
            with col2:
                metric_card("Confidence", f"{triage_result['confidence']*100:.1f}%", "🎯")
            with col3:
                metric_card("Uncertainty", triage_result["uncertainty"], "❓")

            col4, col5, col6 = st.columns(3)
            with col4:
                metric_card("OOD Score", triage_result["ood"], "🚨")
            with col5:
                metric_card("Lesion Evidence", triage_result["lesion_evidence"], "🩸")
            with col6:
                metric_card("Domain Shift", triage_result["domain_shift"], "🌐")

            st.markdown("---")
            st.subheader("Trust Panel")
            # Use styled container instead of plain text
            st.markdown(f'<div class="trust-panel">{trust_panel}</div>', unsafe_allow_html=True)

    # Tab 2: Explainability
    with tab2:
        st.markdown("## Explainability Maps")
        if st.button("Generate Explainability", key="run_explain"):
            with st.spinner("Computing evidence maps..."):
                explain_result = run_explainability_analysis(img)
                evidence_map = explain_result["evidence_map"]
                st.session_state['evidence_map'] = evidence_map
                st.session_state['explain_result'] = explain_result

        if 'evidence_map' in st.session_state:
            st.image(cv2.cvtColor(st.session_state.evidence_map, cv2.COLOR_BGR2RGB),
                     caption="Evidence Map (Grad-CAM + Lesions + Vessels)", use_container_width=True)
            metric_card("Explanation Consistency (IoU)",
                        f"{st.session_state.explain_result['consistency']['iou']:.3f}", "🔗")

    # Tab 3: Clinical Report
    with tab3:
        st.markdown("## Clinical Report")
        if st.button("Generate Report", key="run_report"):
            with st.spinner("Generating report..."):
                report_text = generate_clinical_report(tmp_path)
                st.session_state['report_text'] = report_text

        if 'report_text' in st.session_state:
            # Use styled container instead of code block
            st.markdown(f'<div class="report-panel">{st.session_state.report_text}</div>', unsafe_allow_html=True)

    # Tab 4: Rural Deployment
    with tab4:
        st.markdown("## Rural Deployment Simulation")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🏥 Digital Twin")
            if st.button("Run Simulation", key="run_sim"):
                params = {
                    "arrival_rate_per_phc": 20,
                    "num_phcs": 10,
                    "camera_throughput_per_phc": 25,
                    "network_bandwidth": 200,
                    "edge_capacity": 150,
                    "cloud_capacity": 500,
                    "doctor_capacity": 100,
                    "referral_rate": 0.15,
                    "total_days": 365
                }
                f = io.StringIO()
                with redirect_stdout(f):
                    print_simulation_report(params)
                sim_output = f.getvalue()
                st.session_state['sim_output'] = sim_output
            if 'sim_output' in st.session_state:
                st.text(st.session_state.sim_output)

        with col2:
            st.markdown("### ⚙️ Resource Optimization")
            if st.button("Optimize Resources", key="run_alloc"):
                f = io.StringIO()
                with redirect_stdout(f):
                    run_dynamic_allocation_simulation()
                alloc_output = f.getvalue()
                st.session_state['alloc_output'] = alloc_output
            if 'alloc_output' in st.session_state:
                st.text(st.session_state.alloc_output)

else:
    st.info("👈 Please upload a fundus image from the sidebar to start the demo.")

# Footer removed as requested