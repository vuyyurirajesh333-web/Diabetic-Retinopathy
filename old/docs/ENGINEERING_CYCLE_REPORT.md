# RetinaScan AI — Engineering Cycle Report

**Cycle date:** 2026-11-16  
**Role:** CTO-led multi-agent evolution of the documented research screener  
**Constraint compliance:** No paid APIs; no silent checkpoint replacement; no fabricated metrics; Messidor/NV blocked without real labels; research-only disclaimer preserved.

## A. Assessment

RetinaScan AI was already a coherent local research product (FastAPI SPA, fusion grader, lesion U-Nets, quality gate, Grad-CAM, SQLite, PDF). Gaps: concurrent inference unsafety, PDF path confinement, argmax-only triage, missing product ops (CSV/audit/drift/delete/batch), weak honesty surfaces (per-class recall, Wilson CIs), unused fovea load, legacy open-CORS app.

## B. Opportunity matrix

See `docs/DEVELOPMENT_OPPORTUNITY_MATRIX.md`. Selected Tier 1–3 reliability and decision-layer upgrades. Rejected backbone swaps, INT8 default, MC-dropout promotion, LLM reports, and microservices.

## C. What shipped

**Reliability / security:** inference lock (PyTorch, Grad-CAM, ONNX when enabled), PDF confinement, constant-time API key, non-loopback auth expectation, rate-limit lock, CSP/nosniff/frame-deny, legacy app quarantine, Docker CPU torch install path.

**Intelligence:** `p_referable` / `p_vt` / energy score; triage on referable probability; optional hflip TTA and two-checkpoint ensemble (both **off by default**, no claimed hold-out gains); Wilson 95% intervals + null ECE honesty on locked metrics.

**Product:** laterality + encounter, CSV export, delete, Audit + Monitoring UI, lesion source labels, inline error banner, About Wilson/per-class tables, batch API MVP with audit/PDF trail, fovea skipped unless configured.

## D. Validation

| Check | Result |
|-------|--------|
| `pytest tests/` | **79 passed** |
| Live smoke `:8011` | READY; headers; Wilson; screen OD/encounter; CSV/audit/drift OK |
| Blank invalid sample | RECAPTURE (prior behavior retained) |

## E. Still missing / next

1. Batch SPA UI (API-only today).  
2. Hold-out re-score with **live** clinical features (scientific integrity follow-up).  
3. Promote TTA/ensemble only after measured hold-out JSON deltas.  
4. Exudate-near-fovea heuristic / conformal sets (deferred).  
5. Official Messidor labels (blocked).

## F. Differentiation

A research CDSS surface — quality veto, referable-probability triage, Grad-CAM, confined PDF, audit, local drift — with honest INTERNAL_HOLDOUT metrics including Wilson intervals and an explicit null ECE, not a naked APTOS classifier claiming clinical clearance.
