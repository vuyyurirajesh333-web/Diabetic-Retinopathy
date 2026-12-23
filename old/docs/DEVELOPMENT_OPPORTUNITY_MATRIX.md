# RetinaScan AI — Development Opportunity Matrix

**Date:** 2026-11-16  
**Scope:** Research / educational diabetic retinopathy screening tool (not a medical device)  
**Constraints:** No paid APIs; no silent checkpoint replacement; no fabricated metrics; Messidor/NV U-Net blocked without real labels.

## Original assessment (Cycle 1)

Working FastAPI + vanilla SPA with real ResNet18 fusion grading, lesion U-Nets, quality gate, Grad-CAM, OOD, SQLite history, and PDF reports. Strengths: coherent pipeline, honest disclaimer, locked APTOS hold-out artifact. Gaps: concurrent inference unsafety, PDF path confinement, scientific mismatch (CSV clinical features vs live U-Nets), no referable probability operating point, weak UX error handling, unused fovea load, Docker CUDA pin.

## Scoring legend

Impact / Feasibility / Innovation scored 1–5. Priority = Impact × Feasibility.

---

## TIER 1 — CRITICAL

| ID | Improvement | Why | Approach | Complexity | Status |
|----|-------------|-----|----------|------------|--------|
| T1-1 | Inference lock on singleton models | Concurrent `/api/screen` corrupts Grad-CAM | `threading.RLock` around grade + Grad-CAM | Low | SELECTED |
| T1-2 | PDF write + download confinement | Path escape / cwd-relative reports | `PROJECT_ROOT/outputs/reports` + resolve check | Low | SELECTED |
| T1-3 | Constant-time API key compare | Timing side channel | `hmac.compare_digest` | Low | SELECTED |
| T1-4 | Non-loopback requires API key | Accidental LAN exposure | Startup check on bind host | Low | SELECTED |
| T1-5 | Rate-limiter thread safety | Race under concurrency | Lock around deque | Low | SELECTED |
| T1-6 | Security response headers | XSS/clickjacking baseline | Middleware nosniff, frame-deny, CSP | Low | SELECTED |
| T1-7 | Quarantine legacy `backend/app.py` | Open CORS accidental entry | Import guard / raise on lifespan | Low | SELECTED |

## TIER 2 — HIGH IMPACT

| ID | Improvement | Why | Approach | Complexity | Status |
|----|-------------|-----|----------|------------|--------|
| T2-1 | Referable probability (`p_referable`) | Clinical screening uses mtmDR not argmax | Sum P(≥2); triage threshold in YAML | Med | SELECTED |
| T2-2 | Lesion source labels in UI/API | Heuristic vs model honesty | Surface existing `sources` dict | Low | SELECTED |
| T2-3 | Laterality + encounter fields | Bilateral EyePACS-style workflow | Form fields + DB columns + rollup helper | Med | SELECTED |
| T2-4 | CSV export (non-PHI) | Analytics / research export | `GET /api/screenings.csv` | Low | SELECTED |
| T2-5 | Audit API + richer audit rows | Traceability | Extend JSONL + `GET /api/audit` | Low | SELECTED |
| T2-6 | About page per-class recall | Honest limitations (grade 1/3 weak) | Use existing classification_report | Low | SELECTED |
| T2-7 | Inline UI errors (no `alert`) | Product UX | Error banners + PDF disabled state | Med | SELECTED |
| T2-8 | Skip unused fovea load | RAM / startup | Config `load_fovea: false` | Low | SELECTED |
| T2-9 | Delete screening + artifacts | PHI retention control | DELETE API + filesystem cleanup | Med | SELECTED |
| T2-10 | SQLite WAL + db_path from config | Reliability / config honesty | PRAGMA + paths.db_path | Low | SELECTED |
| T2-11 | Wilson CI + ECE on hold-out metrics | Proper reporting | Enrich `external_metrics.json` (additive) | Med | DONE — Wilson 95% intervals from stored confusion counts; ECE null (no per-image probabilities) |
| T2-12 | Horizontal-flip TTA (flag off) | Robustness without new training | Average logits before temperature | Med | SELECTED |
| T2-13 | Two-checkpoint ensemble (flag off) | Deep ensemble without new training | Average probs of fusion + weighted | Med | SELECTED |

## TIER 3 — ADVANCED

| ID | Improvement | Why | Approach | Complexity | Status |
|----|-------------|-----|----------|------------|--------|
| T3-1 | Energy-based OOD score | Separate “unsure” from “off-distribution” | `-T logsumexp(logits/T)` alongside Mahalanobis | Med | SELECTED |
| T3-2 | Drift dashboard (local sample) | Post-market style monitoring | SQLite grade/decision histograms + PSI | Med | SELECTED |
| T3-3 | Batch screening job | Multi-image workflows | SQLite jobs + background thread | High | DONE (MVP) — `data/db/batches.db` plus sequential `POST /api/batches` |
| T3-4 | Exudate-near-fovea heuristic flag | Approximate DME cue ethically | Optional, labeled non-diagnostic | Med | DEFERRED if time |
| T3-5 | Conformal prediction sets | Set-valued grades | Carve calibration slice | High | DEFERRED |

## TIER 4 — RESEARCH (mostly deferred)

| ID | Improvement | Decision |
|----|-------------|----------|
| T4-1 | RETFound / EfficientNet backbone | REJECTED — breaks hold-out, temperature, OOD stats |
| T4-2 | INT8 ONNX default | REJECTED until parity script is strict (31/32 today) |
| T4-3 | MC dropout default | REJECTED — Dropout not in ResNet trunk |
| T4-4 | NV U-Net without masks | REJECTED — honesty rule |
| T4-5 | Messidor metrics without verified labels | REJECTED |
| T4-6 | LLM report narrator | REJECTED — not justified |

## TIER 5 — FUTURE

Celery/Redis, FHIR/DICOM, multi-tenant auth, true external multi-site validation, learned triage policy, mobile native app.

## Selected for this engineering cycle

T1-1…T1-7, T2-1…T2-13, T3-1…T3-3.

## Rejected / deferred with reasons

See Tier 4–5. Prefer decision-layer and reliability upgrades over new backbones.
