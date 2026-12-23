# RetinaScan AI  
## Project Competitive Analysis and Innovation Report

**Product name:** RetinaScan AI (repository: `dr-screening`)  
**Document type:** Technical audit + competitive analysis  
**Audience:** Faculty evaluators, senior engineers, technical judges, recruiters  
**Document date:** 16 November 2026  
**Primary entry point:** `python run_website.py` → http://127.0.0.1:8000  

> **Regulatory posture (from project code):** This system is **not** a medical device. Outputs support research and screening *workflow prototyping* only. They are **not** clinically validated diagnoses and have **not** been regulatory-approved for autonomous diagnosis (`src/core/constants.py`).

---

## 1. Cover Page

| Field | Value |
|-------|--------|
| Project | RetinaScan AI — Diabetic Retinopathy Screening Platform |
| Domain | Medical imaging / computer vision / clinical decision-support prototyping |
| Stack | FastAPI, vanilla HTML/CSS/JS, PyTorch, segmentation_models_pytorch, SQLite, ReportLab |
| Core task | 5-class ICDR-style DR grading (0–4) from still fundus photographs |
| Evidence basis | Full repository inspection of `backend/`, `frontend/`, `src/`, `models/`, `scripts/`, `samples/`, `data/` |
| Competing landscape | FDA/CE commercial SaMD + academic OSS DR graders |
| Central question | *Why does this project deserve attention when similar solutions already exist, and what does it genuinely do better or differently?* |

---

## 2. Executive Summary

RetinaScan AI is a **local research screening platform** that accepts a fundus photograph, runs a **multi-stage PyTorch pipeline** (image quality → anatomy/lesion features → evidence-aware fusion grading → uncertainty/OOD → Grad-CAM → rule-based triage), then stores results in **SQLite**, writes **JPEG artifacts**, and generates a **PDF report** through a **FastAPI + clinical web UI**.

It is **not** comparable to FDA-cleared autonomous products (e.g., LumineticsCore / IDx-DR, EyeArt, AEYE-DS) on clinical evidence, regulatory status, or deployment maturity. Against typical open-source APTOS classifiers, it is **substantially more complete as a CDSS-shaped integration**: quality gating, lesion intermediates, triage language, explainability hooks, history, and reporting are implemented in one runnable product surface.

**Honest bottom line**

| Dimension | Verdict |
|-----------|---------|
| As a *learning / research integration reference* | Strong differentiator vs. most GitHub DR demos |
| As a *clinical screening replacement* | Not ready; explicitly disclaimed |
| Reproducible published accuracy | **Internal APTOS hold-out:** 79.3% acc, κ 0.850, referable sens/spec 0.879/0.942 (n=550) — not FDA-comparable |
| Strongest genuine advantages | Unified multi-model workflow, triage + QC + uncertainty/OOD, inspectable OSS stack |
| Strongest weaknesses | No multi-site external clinical validation; PHI/security gaps; NV is heuristic unless `nv_unet.pth` exists |

---

## 3. Project Overview

**What it does (from implementation, not marketing):**

1. User enters optional patient metadata and uploads a JPG/PNG fundus image (or picks a bundled sample).
2. Backend validates the upload, runs `run_screening` (`src/core/pipeline.py`).
3. Models under `models/` produce grade probabilities (0–4), quality status, lesion overlays, Grad-CAM, uncertainty, and OOD/domain-shift scores.
4. Rule-based triage returns one of: **RECAPTURE**, **HUMAN REVIEW**, **REFER TO OPHTHALMOLOGIST**, **ROUTINE FOLLOW-UP**.
5. Results are persisted (`data/db/screenings.db`), artifacts saved under `outputs/screenings/`, PDF under `outputs/reports/`.

**What it does *not* do:**

- Autonomous diagnosis without clinician oversight  
- FDA/CE regulatory claims  
- Video / OCT / multi-disease (AMD, glaucoma) screening in the live path  
- Runtime ONNX/INT8 inference (files exist; PyTorch is used)  
- Production authentication / encryption of PHI by default  

---

## 4. Problem Statement

Diabetic retinopathy (DR) is a leading cause of preventable vision loss among people with diabetes. Standard care recommends periodic dilated or fundus exams, but:

- Specialist capacity is limited relative to the diabetes population.
- Many patients are screened late or not at all in primary-care settings.
- Manual grading does not scale to population programs.
- Image quality failures and ungradable captures are common in real clinics.

**Technical problem addressed by this project:** build an *inspectable* end-to-end software system that (a) grades still fundus images on the ICDR 0–4 scale, (b) exposes intermediate clinical signals (lesions, vessels, disc), (c) abstains or escalates under poor quality / uncertainty / distribution shift, and (d) produces a screening report suitable for research demos and engineering evaluation.

---

## 5. Motivation and Real-World Relevance

| Stakeholder | Relevance |
|-------------|-----------|
| Engineering / ML students | Learn how screening CDSS pipelines are assembled beyond a single CNN |
| Clinical informatics researchers | Prototype triage policies, QC gates, and reporting UX |
| Primary-care screening programs (aspirational) | Need referable-DR tools; this repo is a *blueprint*, not a substitute for cleared devices |
| Public-health programs (e.g., LMIC screening) | Real deployments use systems like Google ARDA with CE marking and large post-market studies — out of scope for this repo today |

Commercial systems already exist for point-of-care **more-than-mild DR (mtmDR)** detection. The motivation for *this* project is therefore primarily **technical transparency and workflow completeness** in an open codebase, not claiming to outperform FDA pivotal trials.

---

## 6. Proposed Solution

**RetinaScan AI** proposes a **multi-model, evidence-aware screening pipeline** wrapped in a clinical-style website:

```
Fundus image
    → Quality assessment + fundus plausibility gate
    → Vessel / optic-disc / lesion (MA, HE, EX) segmentation
    → 8-D clinical feature vector + ResNet18 image branch
    → EvidenceAwareFusion 5-class grader (temperature-scaled)
    → Uncertainty + OOD + domain-shift scores
    → Grad-CAM overlay
    → Rule-based triage decision
    → Artifacts + PDF + SQLite history
```

**Design principles visible in code:**

- Fail closed when grading weights are missing  
- Explicit research disclaimer in API and UI  
- Prefer human review under uncertainty or shift  
- Separate display resolution from clinical feature extraction resolution  

---

## 7. System Architecture

```mermaid
flowchart TB
  UI["frontend/index.html + js/app.js"] --> API["backend/main.py FastAPI"]
  API --> PIPE["src/core/pipeline.py run_screening"]
  PIPE --> REG["ModelRegistry PyTorch"]
  REG --> M["models/*.pth + ood_stats.npz + temperature.txt"]
  PIPE --> ART["outputs/screenings/{id}/*.jpg"]
  PIPE --> PDF["src/report/pdf_report.py"]
  PIPE --> DB[("data/db/screenings.db")]
  ART --> API
  PDF --> API
  DB --> API
```

### Entry points

| Entry | Role |
|-------|------|
| `run_website.py` | Canonical launcher → `backend.main:app` |
| `backend/main.py` | Live API + static frontend |
| `backend/app.py` | **Legacy** alternate FastAPI app (deprecated) |
| `scripts/demos/run_full_ai.py` | CLI full pipeline |
| `app/demo_ui.py` | Deprecated Streamlit UI |

### Model components (on disk under `models/`)

| Checkpoint | Role | Used at runtime? |
|------------|------|------------------|
| `grading_fusion.pth` | Primary 5-class fusion grader | Yes |
| `quality_model.pth` | Image quality CNN | Yes |
| `vessel_unet.pth` | Vessel segmentation | Yes |
| `optic_disc_unet.pth` | Optic disc | Yes |
| `ma_unet.pth` / `he_unet.pth` / `ex_unet.pth` | Lesion masks | Yes |
| `fovea_regression.pth` | Fovea localization | Loaded; not in hot `run_screening` path |
| `ood_stats.npz` | OOD / domain reference stats | Yes |
| `temperature.txt` | Softmax temperature (~1.049) | Yes |
| `grading_fusion.onnx` / `_int8.onnx` | Export / quantization experiments | **No** (PyTorch only) |

---

## 8. Complete Workflow

1. **Client** opens SPA; health check hits `GET /api/health`.
2. **New Screening** wizard collects patient fields → image upload or sample selection.
3. **`POST /api/screen`** multipart upload → `validate_upload` → decode → temp file under `outputs/uploads/`.
4. **`run_screening`** executes quality, clinical features, grading, OOD, uncertainty, Grad-CAM, triage.
5. **Artifacts** written; **PDF** generated; **DB** row saved; temp upload cleaned (config-controlled).
6. **UI** renders decision banner, grade probabilities, overlays, disclaimer; PDF download via `GET /api/screenings/{id}/report`.
7. **History / Dashboard** list prior screenings from SQLite.

Optional: if `RETINASCAN_API_KEY` is set (or `security.require_api_key: true` in `configs/config.yaml`), `POST /api/screen` requires `X-API-Key`.

---

## 9. Technology Stack

| Layer | Technology | Why used |
|-------|------------|----------|
| API | FastAPI + Uvicorn | Typed routes, multipart uploads, static hosting |
| Frontend | Vanilla HTML/CSS/JS | Zero build step; clinical SPA |
| Deep learning | PyTorch 2.x + torchvision | Training + inference for CNNs |
| Segmentation | segmentation_models_pytorch (U-Net ResNet34) | Standard medical segmentation stack |
| Vision I/O | OpenCV, Pillow | Decode, resize, overlays |
| Reports | ReportLab | PDF generation |
| Persistence | SQLite (`sqlite3`) | Lightweight local history |
| Export tooling | ONNX + ONNX Runtime | Offline quantize/export (not live inference) |
| Config | PyYAML (`configs/config.yaml`) | Runtime CORS, upload, security settings |
| Tests | pytest | API/utils/triage unit tests |

---

## 10. Major Features and Modules

### Implemented and wired to the website

- 5-class DR grading (ICDR-style names in `GRADE_NAMES`)
- Evidence-aware fusion (image + clinical features)
- Quality assessment + fundus plausibility veto
- Lesion / vessel / disc overlays
- Grad-CAM explainability
- Uncertainty (entropy; optional MC dropout)
- OOD and domain-shift scoring
- Rule-based triage
- PDF clinical-style report
- Screening history + dashboard stats
- Bundled test samples (`samples/grade_0`…`grade_4`, `samples/invalid`)

### Partial / demo-only / incomplete

| Item | Status |
|------|--------|
| Neovascularization (`nv_count`) | Always forced to **0** at inference |
| ONNX / INT8 runtime | Exported; **not** used in `src/` inference |
| Cloud edge (`src/edge/cloud_edge.py`) | Local fallback; no cloud endpoint |
| Privacy module | Explicitly demo / non-cryptographic |
| Feedback loop | Simulated random clinician overrides |
| Fairness subgroup evaluation | Module present; not productized |
| Legacy multi-page frontend | Orphaned relative to `backend.main` SPA |
| `configs/config.yaml` | Now populated; not every threshold is dynamically consumed by ML modules |

---

## 11. Existing Solutions and Competitor Analysis

Research date: **16 November 2026**. Claims below are tied to public sources. Uncertain items are marked.

### 11.1 Ecosystem datasets (context, not competitors)

| Dataset | Role in the field | Relevance to this project |
|---------|-------------------|---------------------------|
| [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) | 3,662 labeled train images, ICDR 0–4, QWK metric | Primary grading training path (`data/raw/aptos`) |
| EyePACS / Kaggle DR 2015 | Large 5-class fundus corpus | Industry pretraining standard; not the live training script default |
| Messidor / Messidor-2 | External validation staple (e.g., Gulshan 2016) | Present under `data/raw/messidor`; bundled `grades.csv` generation script historically produced **random demo labels** — invalid for claims |
| [IDRiD](https://idrid.grand-challenge.org/) | Lesion segmentation + grading | Lesion / disc / fovea training |
| DRIVE | Vessel segmentation | Vessel U-Net |
| [DDR](https://github.com/nkicsl/DDR-dataset) | Large Chinese grading/seg benchmark | Not used in current training scripts |

### 11.2 Commercial / clinical systems

#### 1. LumineticsCore® (formerly IDx-DR) — Digital Diagnostics

- **Type:** Commercial SaMD  
- **Objective:** Autonomous detection of **more-than-mild DR (mtmDR)** at point of care  
- **Regulatory:** FDA De Novo **DEN180001** (decision 11 Apr 2018); subsequent 510(k) pathway; Topcon NW400 indicated  
- **Strengths:** First FDA autonomous DR diagnostic; prospective primary-care evidence; CPT 92229 workflow  
- **Limitations:** Camera-locked indication; mtmDR triage (not full open ICDR staging product); not a full eye exam  
- **Sources:** [FDA De Novo record](https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/denovo.cfm?id=DEN180001), [DEN180001 review PDF](https://www.accessdata.fda.gov/cdrh_docs/reviews/DEN180001.pdf), [product page](https://www.digitaldiagnostics.com/products/eye-disease/lumineticscore/)

#### 2. EyeArt® — Eyenuk

- **Type:** Commercial SaMD  
- **Objective:** Autonomous **mtmDR** and **vision-threatening DR (vtDR)** including DME pathways  
- **Regulatory:** FDA 510(k) (e.g., K200667 / later clearances); EU MDR Class IIb (vendor/NICE documentation)  
- **Strengths:** Dual endpoints; quality handling; marketed explainability / lesion-correlated highlights (NICE MIB265)  
- **Limitations:** Specified camera ecosystems; proprietary cloud/server analysis  
- **Sources:** [FDA K200667 PDF](https://www.accessdata.fda.gov/cdrh_docs/pdf20/K200667.pdf), [NICE MIB265](https://www.nice.org.uk/advice/mib265/chapter/The-technologies), [Eyenuk clinical evidence](https://www.eyenuk.com/clinical-evidence)

#### 3. ARDA — Google Research / Verily (+ partners)

- **Type:** Research → licensed clinical AI  
- **Objective:** DR (+ DME) detection for population screening (notably India)  
- **Regulatory:** CE Class IIa / MHRA Class IIa cited in secondary literature; **FDA clearance not claimed** in compared commercial tables  
- **Strengths:** Large real-world screening volumes; peer-reviewed performance studies  
- **Limitations:** Not a DIY open model; ungradable rates matter operationally  
- **Sources:** [JAMA Network Open India performance](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2831702), [Google ARDA licensing blog](https://blog.google/company-news/inside-google/around-the-globe/google-asia/arda-diabetic-retinopathy-india-thailand/), [Nature npj Digital Medicine commercial AI table](https://www.nature.com/articles/s41746-025-01726-8/tables/1)

#### 4. SELENA+ — eyRIS

- **Type:** Commercial SaMD  
- **Objective:** Referable DR (+ DME), glaucoma suspect, AMD from fundus  
- **Regulatory:** CE Class IIa; Singapore HSA / Malaysia MDA (vendor announcements); FDA not in Nature table row  
- **Strengths:** Multi-disease single exam  
- **Limitations:** Proprietary; multi-disease ≠ open lesion-tutorial stack  
- **Sources:** [eyRIS CE announcement](https://eyris.io/latest_news.cfm?id=18), [Nature table](https://www.nature.com/articles/s41746-025-01726-8/tables/1)

#### 5. AEYE-DS — AEYE Health

- **Type:** Commercial SaMD  
- **Objective:** Autonomous mtmDR with portable camera pathways  
- **Regulatory:** FDA 510(k) (e.g., K221183, K240058)  
- **Strengths:** Handheld / portable deployment narrative; CPT 92229  
- **Limitations:** mtmDR-focused label; architecture not public  
- **Sources:** [FDA K221183 PDF](https://www.accessdata.fda.gov/cdrh_docs/pdf22/K221183.pdf), [product page](https://www.aeyehealth.com/aeye-diagnostic-screening)

#### 6. RetinaLyze — RetinaLyze System A/S

- **Type:** Commercial CDSS / triage (vendor FAQ: not a diagnosis)  
- **Objective:** AI triage for DR / glaucoma / AMD signs  
- **Regulatory:** CE (Class I historically; MDR Class IIa transition described by vendor)  
- **Strengths:** Broad camera support claims; telemedicine escalation  
- **Limitations:** Not FDA; FAQ states it does **not** output ICDR/ETDRS grades; tech descriptions conflict across secondary sources (**SVM vs CNN** — uncertain)  
- **Sources:** [RetinaLyze FAQ](https://retinalyze.com/faq/), [NICE MIB265 regulatory](https://www.nice.org.uk/advice/mib265/chapter/Regulatory-information)

#### 7. Retmarker Screening DR / DAIRET — Retmarker / METEDA

- **Type:** Commercial SaMD  
- **Objective:** DR presence screening + longitudinal **microaneurysm turnover** biomarker  
- **Regulatory:** CE Class IIa (Nature table)  
- **Strengths:** Temporal progression signal uncommon in single-visit classifiers  
- **Limitations:** Not US FDA; binary screening framing vs full ICDR product  
- **Sources:** [retmarker.com](https://www.retmarker.com/), [Nature table](https://www.nature.com/articles/s41746-025-01726-8/tables/1)

### 11.3 Research / open-source baselines

#### 8. Gulshan et al., JAMA 2016 (Google)

- Deep CNN for **referable DR** and referable DME; train ~128k images; EyePACS-1 + Messidor-2 validation  
- Landmark operating-point evidence; **no public production weights** verified for this report  
- Source: [JAMA 2016](https://jamanetwork.com/journals/jama/fullarticle/2588763)

#### 9. mikelkl/APTOS2019

- EfficientNet B3/B4/B5 ensembles; APTOS (+2015) competition pipeline  
- ~**51★** (GitHub API check, 16 Nov 2026)  
- Strong Kaggle methodology; not a clinical website/CDSS  
- Source: [GitHub](https://github.com/mikelkl/APTOS2019)

#### 10. souravs17031999/Retinal_blindness_detection_Pytorch

- ResNet-152 + Tkinter GUI demo on APTOS  
- ~**106★** (GitHub API check, 16 Nov 2026)  
- End-to-end student demo; limited QC/triage/explainability stack  
- Source: [GitHub](https://github.com/souravs17031999/Retinal_blindness_detection_Pytorch)

---

## 12. Detailed Competitor Comparison Table

**Legend:** ● strong / present · ◐ partial · ○ absent or not applicable · ? unknown / not publicly verified  

Comparisons are **not** claims of superior clinical accuracy. Direct metric comparison is **not possible** without matching evaluation protocols.

| Dimension | RetinaScan AI (ours) | LumineticsCore | EyeArt | ARDA | AEYE-DS | RetinaLyze | mikelkl APTOS | Retinal_blindness OSS |
|-----------|----------------------|----------------|--------|------|---------|------------|---------------|------------------------|
| Problem coverage | 5-class + triage workflow prototype | mtmDR autonomous | mtmDR + vtDR | DR/DME screening | mtmDR | Multi-disease triage | 5-class competition | 5-class demo |
| Core functionality | Grade + QC + lesions + PDF + history | Auton. diagnostic | Auton. diagnostic | Program screening | Auton. diagnostic | Triage CDSS | Train/infer scripts | GUI classify |
| Architecture | Multi-model PyTorch fusion | Proprietary DL | Proprietary DL | Proprietary DL | Proprietary DL | CNN/rules (?SVM) | EfficientNet ensemble | ResNet-152 |
| Datasets (training) | APTOS + IDRiD + DRIVE | Proprietary trial | Large proprietary | EyePACS+India scale | Trial data | EU screening data | APTOS+2015 | APTOS |
| Accuracy / eval evidence | **No locked published metrics in-repo** | FDA pivotal sens/spec | FDA clearances | Peer-reviewed RW | FDA clearances | Vendor studies | Kaggle QWK claims | Demo only |
| Explainability | Grad-CAM + overlays | Limited public | Marketed lesion highlights | Program monitoring | Limited public | Alert-oriented | Minimal | Minimal |
| Uncertainty / OOD | ● entropy + OOD/domain | ○ public | ◐ quality | ◐ ungradable | ◐ quality | ◐ | ○ | ○ |
| Image QC gate | ● | ● (device) | ● | ● | ● | ◐ | ○ | ○ |
| UX / clinical website | ● SPA | ● product UI | ● | Partner UX | ● | ● | ○ | Tkinter |
| Deployment feasibility | Local research | Clinic PoC | Cloud/server | Networked programs | Portable | Cloud EU | Research | Desktop demo |
| Hardware cost | Consumer GPU/CPU | Fundus camera locked | Specified cameras | Clinic cameras | Handheld path | Many cameras | GPU train | GPU/CPU |
| Regulatory | None (disclaimed) | FDA | FDA + CE | CE | FDA | CE | None | None |
| Innovation vs peers | Open multi-stage CDSS skeleton | Auton. regulatory first | Dual endpoints | Scale RW | Portability | Hardware agnostic | Ensemble craft | Simple demo |
| Practical usability today | Research / teaching | Clinical (labeled) | Clinical | Clinical (licensed) | Clinical | Clinical CDSS | ML practitioners | Students |

### Where evidence forbids ranking

- We **cannot** claim higher sensitivity/specificity than FDA devices.  
- We **cannot** claim better QWK than APTOS leaderboards without a locked re-run.  
- Placeholder metrics previously printable by `src/evaluation/dashboard.py` were **removed**; absence of `outputs/external_metrics.json` means **no validated dashboard numbers**.

---

## 13. What Makes Our Project Different

1. **Product-shaped OSS** — Not only a classifier checkpoint: API, SPA, history, PDF, samples, triage.  
2. **Multi-stage clinical intermediates** — Vessels, disc, MA/HE/EX feed an 8-D feature vector into fusion grading.  
3. **Operational decisions, not only labels** — RECAPTURE / HUMAN REVIEW / REFER / ROUTINE.  
4. **Trust machinery** — Quality gate, uncertainty, OOD/domain-shift, Grad-CAM.  
5. **Honesty as design** — Explicit non-device disclaimer; refusal to ship fabricated accuracy in the dashboard path.  
6. **Apples-to-apples caveat** — Differentiation is clearest vs. OSS demos; commercial systems win on evidence and liability.

---

## 14. Our Strongest Competitive Advantages

### A. Existing and implemented

| Advantage | What we do | What alternatives do | Why it matters | Evidence | Limitations |
|-----------|------------|----------------------|----------------|----------|-------------|
| End-to-end screening surface | FastAPI + SPA + DB + PDF | Most OSS: scripts/GUI only | Screening is a workflow | `backend/main.py`, `frontend/` | No auth by default |
| Multi-model pipeline | QC → lesions → fusion → triage | OSS: single CNN | Closer to CDSS structure | `src/core/pipeline.py` | Error compounds across stages |
| Evidence-aware fusion | Image + clinical MLP | Pixel-only CNN | Aligns with lesion reasoning | `EvidenceAwareFusion` train script | NV always 0 |
| Triage vocabulary | Four operational decisions | Softmax class only | Usable screening language | `_triage_decision` | Heuristic, unvalidated |
| QC + plausibility | Reject blank/non-fundus | Many demos grade anything | Reduces silly failures | `image_utils`, quality path | QC generalization unproven |
| Trust signals | Uncertainty + OOD + Grad-CAM | Rare in OSS demos | Supports human-in-the-loop | `grading_ops`, `ood_detection` | Not prospectively validated |
| Honest labeling | Research-only badge/disclaimer | Some OSS overclaim | Responsible engineering | `DISCLAIMER`, UI badge | Does not create clinical value alone |

### B. Supported by actual testing (engineering)

- Unit/API tests: **9 passed** (`pytest tests/`) covering upload validation, fundus plausibility, triage rules, and mocked `/api/health`.  
- Existing local runs evidenced by `outputs/screenings/RS-*` and `data/db/screenings.db`.  
- **No clinical accuracy test suite** is present; engineering tests ≠ clinical performance.

### C. Potential advantages requiring validation

- Fusion beats image-only baselines on locked APTOS/external sets  
- Triage policy reduces harm under fixed human-review budgets  
- OOD escalation correctly flags camera/domain shift  
- Grad-CAM–lesion overlap correlates with expert disagreement  

### D. Future differentiators (not built / not active)

- Runtime ONNX/INT8 edge path  
- Real NV detection for PDR  
- Auth, encryption, audit logs  
- Longitudinal MA turnover (Retmarker-like)  
- Multi-disease (SELENA+-like)  
- Prospective clinical study package  

---

## 15. Technical Innovations

**Innovations relative to typical student DR repos (implemented):**

1. **Evidence-aware fusion architecture** — ResNet18 + clinical feature MLP with temperature scaling.  
2. **Unified screening orchestration** — Single `run_screening` pass with cached intermediates.  
3. **Distribution-aware abstention** — OOD/domain stats (`ood_stats.npz`) integrated into triage.  
4. **Explainability tied to lesion pipeline** — Grad-CAM plus lesion overlays for consistency inspection.  
5. **Export/quantization tooling** — ONNX FP32 and INT8 artifacts prepared for future edge work.

**Not claimed as novel relative to the broader research literature:** CNNs for DR, U-Nets for vessels/lesions, Grad-CAM, temperature scaling, and referable-DR triage are established techniques. The contribution is **systems integration and productization of those techniques in an open research platform**, not a new SOTA algorithm paper.

---

## 16. Performance and Evaluation

### What exists

| Item | Status |
|------|--------|
| Training scripts with validation accuracy prints | Present (`scripts/train/…`) |
| Locked hold-out evaluation | **`scripts/tools/run_locked_evaluation.py`** → `outputs/external_metrics.json` |
| Dashboard placeholders (94.2% etc.) | **Removed** — real JSON only |
| Messidor demo labels | Script can create random grades — **must not** be used for claims |
| Class imbalance (APTOS) | Heavy skew; CE loss without class weights in training |

### Measured results (INTERNAL APTOS hold-out — 16 Nov 2026)

Protocol: stratified 15% hold-out from `data/raw/aptos/train.csv`, `random_state=42`, **n=550**, model `grading_fusion_v1` with temperature scaling and precomputed clinical features. Manifest: `outputs/locked_holdout.csv`. Details: `outputs/EVALUATION_NOTES.md`.

| Metric | Value |
|--------|-------|
| Accuracy | **79.3%** (default) / **80.4%** (weighted experimental) |
| Cohen's κ (quadratic) | **0.850** (default) / **0.866** (weighted) |
| Referable DR (grade ≥ 2) sensitivity | **0.879** (default) / **0.848** (weighted) |
| Referable DR specificity | **0.942** (default) / **0.960** (weighted) |

Default runtime keeps the higher-sensitivity checkpoint. Weighted model is opt-in (`grading.checkpoint`). See `outputs/checkpoint_comparison_holdout.json` and `docs/EVALUATION_SNAPSHOT.md`.

**Interpretation constraints (mandatory):**

- Same dataset family as training (APTOS) → **optimistic vs true external deployment**.
- **Not** multi-site external validation; **not** FDA-comparable.
- Grades 3–4 remain weaker (low support; adjacent-grade confusion).
- Live inference re-extracts clinical features; eval used precomputed CSV — small train/serve skew possible.

### Second internal check (APTOS processed test split)

When present, `outputs/aptos_processed_test_metrics.json` records a second **internal** pass on the processed APTOS test split (`data/processed/aptos/test`) — same model family, not external validation. Example snapshot (16 Nov 2026): accuracy **77.8%**, quadratic κ **0.850**, referable DR sensitivity **0.937** (n=550). Treat as a consistency check against the locked hold-out protocol, not a new benchmark claim.

### ONNX export parity (engineering check)

`scripts/tools/check_onnx_parity.py` → `outputs/onnx_parity.json`: **31/32** images with matching PyTorch vs ONNX argmax (**96.9%** agreement) on a small APTOS batch (INT8 ONNX artifact). This validates export fidelity only. **`use_onnx` remains false** in default `configs/config.yaml`; live API inference still loads PyTorch.

### Direct performance comparison vs commercial devices

Still **not valid** against FDA pivotal endpoints (different populations, cameras, mtmDR definitions, prospective protocols). These hold-out numbers support engineering transparency only.

---

## 17. Limitations and Weaknesses

Ranked by practical severity for anyone considering real patient use:

1. **No regulatory clearance; no prospective clinical validation**  
2. **Headline metrics are internal APTOS checks only** — optimistic vs real multi-site deployment (see §16).  
3. **Security (partial hardening):** optional `X-API-Key`; **Fernet PHI encryption** when `RETINASCAN_PHI_KEY` is set (otherwise plaintext SQLite/PDF fields with a startup warning); **per-IP rate limit** on `POST /api/screen` (default 30 / 5 min, in-memory); append-only audit JSONL logs IDs/grades only (`outputs/audit/screenings.jsonl`). Not production-grade IAM or HIPAA compliance.  
4. **Messidor / unverified label scripts:** demo helpers that fabricate random grades must **not** be used for validation claims — blocked for honest evaluation until authentic licensed labels exist.  
5. **PDR pathway incomplete:** `nv_count = 0` always  
6. **APTOS-centric training** with inconsistent split utilities across scripts  
7. **ONNX/INT8 parity checked (~96.9% argmax match) but runtime still PyTorch** → large memory footprint on CPU/GPU demos  
8. **No real fairness/subgroup metrics** — demographics metadata absent; `outputs/fairness_report.json` documents grade-stratum recall proxy only  
9. **No longitudinal progression analytics**  
10. **Lesion models trained on small IDRiD-scale sets** (~54 publicly released lesion-annotation training images per IDRiD; grading corpus is larger)  
11. **Quality CNN may be trained against heuristic pseudo-labels** (circularity risk)  
12. **Dual legacy surfaces** (`backend/app.py`, Streamlit, orphaned multi-page JS) still exist as confusion risks (now documented/deprecated)

---

## 18. Recommended Improvements

### Critical

1. **Locked evaluation protocol** — **implemented** (`outputs/external_metrics.json`, `run_locked_evaluation.py`); keep manifest/versioned and re-run after model changes.  
2. **Never use random Messidor labels for validation** — treat as blocked until authentic licensed labels; do not publish Messidor-based accuracy.  
3. **PHI hardening for shared deployments** — optional encryption exists; still need mandatory auth defaults, retention policy, and artifact encryption for non-demo hosts.  

### High priority

4. Implement / enable **NV detection** so PDR features are meaningful.  
5. Add **class-weighted / ordinal loss** and referable-DR AUROC tracking during training.  
6. **Wire ONNX Runtime** behind `use_onnx` after parity checks (**96.9%** argmax on sample batch); benchmark latency vs PyTorch.  
7. Align all training scripts to the **same** data splits and config file.  
8. Remove or archive dead frontend/backend duplicates to reduce operator error.  

### Medium priority

9. Expand external validation (Messidor-2, DDR, DeepDRiD) with proper licenses — **not started** honestly.  
10. **Fairness:** honest stub writes `outputs/fairness_report.json` (grade-stratum proxy); real subgroup monitoring needs demographics + governance.  
11. Lifespan startup — **done** in `backend/main.py`; keep health/ready endpoints current.  
12. Add end-to-end smoke test that runs one sample through `run_screening` (GPU/CPU marked).  

### Future enhancements

13. Longitudinal MA turnover  
14. DICOM / EMR integration  
15. Multi-disease screening  
16. Prospective multi-site study design for any clinical claim  

---

## 19. Future Scope

| Horizon | Scope |
|---------|--------|
| Near-term | Evaluation package, NV head, ONNX runtime flag, auth defaults |
| Mid-term | External multi-dataset benchmark report; calibration study; edge kit |
| Long-term | Only with clinical partners: prospective validation → regulatory pathway discussion |

---

## 20. Real-World Applications

**Appropriate today**

- Teaching multi-model medical imaging systems  
- Research prototyping of triage/QC policies  
- Demo of screening UX and PDF reporting  
- Engineering regression testing with `samples/`

**Not appropriate today**

- Autonomous patient diagnosis  
- Replacing ophthalmologist grading in clinical care  
- Publishing performance claims without locked metrics  
- Storing real PHI without security controls  

---

## 21. Conclusion

**Why does this project deserve attention when similar solutions already exist?**

Commercial DR AI already solves deployment for organizations that can purchase regulatory evidence and operational support. Those systems are closed and endpoint-focused. RetinaScan AI deserves attention as an **inspectable, honesty-forward CDSS-shaped reference implementation**: it integrates quality gating, lesion/anatomy intermediates, fusion grading, uncertainty and distribution-shift escalation, triage language, PDF reporting, and a clinical web workflow in one coherent open pipeline—while explicitly refusing to impersonate a validated medical device.

It does **not** deserve attention as a substitute for LumineticsCore, EyeArt, AEYE-DS, or ARDA in patient care. Against typical GitHub DR classifiers, it is less a Kaggle checkpoint and more a **systems skeleton** that can be critiqued, ablated, hardened, and—only after rigorous evaluation—extended toward real screening requirements.

**Genuine differentiators today:** workflow completeness, multi-stage evidence fusion, trust/triage machinery, and transparent non-clinical posture.  
**Gaps that must close before any stronger claim:** scientific evaluation, security, PDR completeness, and edge runtime.

---

## 22. References and Source Links

### Project evidence (local)

- `README.md`  
- `run_website.py`, `backend/main.py`, `frontend/index.html`, `frontend/js/app.js`  
- `src/core/pipeline.py`, `src/core/model_registry.py`, `src/core/grading_ops.py`, `src/core/constants.py`  
- `scripts/train/train_grading_fusion.py`, `scripts/tools/quantize_models.py`  
- `models/` checkpoints listed in §7  
- `configs/config.yaml`  
- `tests/` (pytest; 9 passed as of document engineering pass)

### External sources

1. FDA De Novo DEN180001 (IDx-DR): https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/denovo.cfm?id=DEN180001  
2. DEN180001 review PDF: https://www.accessdata.fda.gov/cdrh_docs/reviews/DEN180001.pdf  
3. LumineticsCore product: https://www.digitaldiagnostics.com/products/eye-disease/lumineticscore/  
4. EyeArt FDA K200667: https://www.accessdata.fda.gov/cdrh_docs/pdf20/K200667.pdf  
5. NICE MIB265 (EyeArt / RetinaLyze technologies): https://www.nice.org.uk/advice/mib265  
6. Gulshan et al., JAMA 2016: https://jamanetwork.com/journals/jama/fullarticle/2588763  
7. ARDA India performance (JAMA Network Open): https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2831702  
8. Google ARDA licensing blog: https://blog.google/company-news/inside-google/around-the-globe/google-asia/arda-diabetic-retinopathy-india-thailand/  
9. Nature npj Digital Medicine commercial AI table: https://www.nature.com/articles/s41746-025-01726-8/tables/1  
10. AEYE-DS FDA K221183: https://www.accessdata.fda.gov/cdrh_docs/pdf22/K221183.pdf  
11. APTOS 2019: https://www.kaggle.com/competitions/aptos2019-blindness-detection/data  
12. IDRiD: https://idrid.grand-challenge.org/  
13. DDR dataset repo: https://github.com/nkicsl/DDR-dataset  
14. mikelkl/APTOS2019: https://github.com/mikelkl/APTOS2019  
15. Retinal_blindness_detection_Pytorch: https://github.com/souravs17031999/Retinal_blindness_detection_Pytorch  
16. RetinaLyze FAQ: https://retinalyze.com/faq/  
17. Retmarker: https://www.retmarker.com/  
18. eyRIS SELENA+ CE note: https://eyris.io/latest_news.cfm?id=18  

---

*End of report.*
