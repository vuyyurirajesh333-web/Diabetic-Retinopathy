# RetinaScan AI — Completion Status Tracker

**Updated:** 2026-11-16 (post engineering cycle)  
**Test evidence:** `79 passed` (`python -m pytest tests/ -q`) then follow-up fixes; re-run after Wilson/ONNX/batch trail patches.

## Status legend

- **COMPLETE AND VERIFIED** — implemented and covered by tests and/or live smoke
- **IMPLEMENTED, NOT VERIFIED** — code present; limited automated proof
- **PARTIALLY COMPLETE** — usable but incomplete product surface
- **NOT STARTED**
- **BLOCKED** — waiting on data, labels, or policy

---

## TIER 1 — CRITICAL

| ID | Item | Status |
|----|------|--------|
| T1-1 | Inference lock (PyTorch + Grad-CAM + ONNX) | COMPLETE AND VERIFIED |
| T1-2 | PDF absolute path + download confinement | COMPLETE AND VERIFIED |
| T1-3 | `hmac.compare_digest` API key | COMPLETE AND VERIFIED |
| T1-4 | Non-loopback requires API key | COMPLETE AND VERIFIED |
| T1-5 | Rate-limiter lock | COMPLETE AND VERIFIED |
| T1-6 | Security headers middleware | COMPLETE AND VERIFIED (smoke on :8011) |
| T1-7 | Legacy `backend.app` quarantine | COMPLETE AND VERIFIED |

## TIER 2 — HIGH IMPACT

| ID | Item | Status |
|----|------|--------|
| T2-1 | Referable probability triage | COMPLETE AND VERIFIED |
| T2-2 | Lesion source labels in UI | COMPLETE AND VERIFIED |
| T2-3 | Laterality + encounter fields | COMPLETE AND VERIFIED (smoke) |
| T2-4 | CSV export | COMPLETE AND VERIFIED |
| T2-5 | Audit API + richer rows | COMPLETE AND VERIFIED |
| T2-6 | About per-class recall | COMPLETE AND VERIFIED |
| T2-7 | Inline UI errors (banner) | COMPLETE AND VERIFIED |
| T2-8 | Skip unused fovea load | COMPLETE AND VERIFIED (smoke: skipped) |
| T2-9 | Delete screening + artifacts | COMPLETE AND VERIFIED |
| T2-10 | SQLite WAL + db_path config | COMPLETE AND VERIFIED |
| T2-11 | Wilson CI on hold-out metrics | COMPLETE AND VERIFIED (About + `/api/evaluation`) |
| T2-12 | HFlip TTA (flag off) | COMPLETE AND VERIFIED (default off; no hold-out delta claimed) |
| T2-13 | Two-checkpoint ensemble (flag off) | COMPLETE AND VERIFIED (default off; no hold-out delta claimed) |

## TIER 3 — ADVANCED

| ID | Item | Status |
|----|------|--------|
| T3-1 | Energy score on grading payload | COMPLETE AND VERIFIED (smoke); not a triage gate |
| T3-2 | Drift / Monitoring page | COMPLETE AND VERIFIED |
| T3-3 | Batch screening MVP | PARTIALLY COMPLETE (API + audit/PDF trail; no SPA UI) |
| T3-4 | Exudate-near-fovea heuristic | NOT STARTED |
| T3-5 | Conformal prediction sets | NOT STARTED |

## BLOCKED / REJECTED

| Item | Status |
|------|--------|
| Messidor official evaluation | BLOCKED (no verified labels) |
| NV U-Net training | BLOCKED (no masks) |
| RETFound / new backbone | REJECTED (would invalidate locked metrics) |
| Default INT8 ONNX | REJECTED (parity incomplete) |
| FDA / clinical claims | REJECTED (research tool) |

## Live smoke (2026-11-16, port 8011)

- Ready: grading loaded; fovea skipped
- Security headers present
- Wilson intervals served from `/api/evaluation`
- Screen OD + encounter → ROUTINE FOLLOW-UP, grade 0, `p_referable` ≈ 1e-4
- CSV / audit / drift endpoints responding
