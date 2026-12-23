# RetinaScan AI — Acceptance Audit

**Updated:** 2026-11-16

Research screening prototype. This file records what this session ran or inspected. It is not a regulatory submission, and it does not claim FDA clearance or clinical-device performance.

Statuses:

- **COMPLETE AND VERIFIED** — a test was executed this session, or a stored artifact was opened and its numbers checked.
- **IMPLEMENTED NOT VERIFIED** — the code is present; this session did not exercise it in the running UI.
- **PARTIALLY COMPLETE** — some of the behavior works; a required piece is still missing.
- **BLOCKED** — the missing input is outside this repo (labels, masks, or a regulatory study).

## Tracker

| Task | Status | Evidence | Remaining Work |
|------|--------|----------|----------------|
| Optional API key in About | IMPLEMENTED NOT VERIFIED | `frontend/index.html` has `#api-key-input`, Save (`#api-key-save`), and Clear (`#api-key-clear`). `frontend/js/app.js` calls `bindApiKeyForm()` from `init()`, reads and writes `localStorage` key `retinascan_api_key`, and sends it as `X-API-Key` only when non-empty. `node --check frontend/js/app.js` passed. | Not clicked in a browser this session. Port 8000 is another application; the IDE browser did not load this app. A bookmarked `/api/...` URL still does not send the header. |
| Focus ring, eval banner, warning pill | IMPLEMENTED NOT VERIFIED | `frontend/css/app.css`: `:focus-visible` uses a 2px teal outline plus the existing ring; sidebar `.nav-btn:focus-visible` uses a light outline. `.dash-eval-banner` has a teal left bar and navy text. `.pill.pill-warn` is amber with a status dot. | Appearance was not screenshotted. Keyboard focus was not tabbed through in a browser. |
| `/api/ready` accepts `loaded (checkpoint)` | COMPLETE AND VERIFIED | `backend/main.py` `_grading_model_ready` treats status `loaded` or a `loaded…` prefix as ready. `tests/test_ready_endpoint.py` covers loaded, `loaded (grading_fusion.pth)`, missing, and error. Included in this session’s pytest run (43 passed). | Does not prove the checkpoint file on disk is valid; that is a separate model load. |
| PDF escapes `<` in clinical notes | COMPLETE AND VERIFIED | `src/report/pdf_report.py` `_paragraph` uses `xml.sax.saxutils.escape` before ReportLab parses the string. `tests/test_pdf_report.py` writes a PDF for notes `HbA1c < 7` and checks the file is non-empty. Passed in this session’s pytest run. | Other PDF strings go through the same helper. A hand-opened PDF was not reviewed visually. |
| Frontend XSS escaping | IMPLEMENTED NOT VERIFIED | `escapeHtml` in `app.js` turns `<>"'&` into entities. This session ran that function in Node: `<script>"'&` became `&lt;script&gt;&quot;&#39;&amp;`. `innerHTML` templates pass API and patient strings through `escapeHtml`. | No payload was injected into the live page. Probability bar widths are formatted numbers, not escaped text. |
| Quality accept / borderline thresholds | COMPLETE AND VERIFIED | `configs/config.yaml` sets `accept_threshold: 50` and `borderline_threshold: 40`. `compute_quality` maps below borderline to `BAD`/`REJECT`, and the band below accept to `BORDERLINE`/`REVIEW`. `tests/test_quality_thresholds.py` uses 45 → REVIEW and 35 → REJECT. Passed in this session’s pytest run. | Tests stub the per-channel scores. They do not score a real fundus file. |
| Invalid image → RECAPTURE | COMPLETE AND VERIFIED | `python scripts/tools/smoke_screen.py --sample samples/invalid/blank_black.jpg` this session: `grade: 0`, `grade_name: No DR`, `decision: RECAPTURE`. Unit test `test_triage_bad_quality_recapture` also passed. | The grader still emits grade 0 on that blank image. The triage label is RECAPTURE. `samples/invalid/not_an_image.txt` was not run. |
| Grade 2 sample → REFER | COMPLETE AND VERIFIED | This session: `samples/grade_2/moderate_npdr_001.png` and `moderate_npdr_002.png` both printed `grade: 2`, `grade_name: Moderate NPDR`, `decision: REFER TO OPHTHALMOLOGIST`. Unit test `test_triage_grade2_strong_lesions_refer` passed. Referral still requires grade ≥ 2 and lesion evidence other than `WEAK`; weak evidence stays `HUMAN REVIEW`. | Two bundled images only. Not a sensitivity study. |
| Default `smoke_screen.py` | COMPLETE AND VERIFIED | `python scripts/tools/smoke_screen.py` on `samples/grade_0/no_dr_001.png`: `grade: 0`, `grade_name: No DR`, `decision: ROUTINE FOLLOW-UP`. Exit code 0. | One image. Does not cover PDF download or the browser. |
| Automated tests | COMPLETE AND VERIFIED | `.venv/Scripts/python.exe -m pytest tests -q` → **49 passed**, 2 warnings (after config-wiring tests). Warnings: pytest `CallSpec2` rename, Starlette `httpx` deprecation. | API tests mock the model registry. The 550-image hold-out is not part of pytest. |
| Runtime config wiring | COMPLETE AND VERIFIED | `display_max_width`, `clinical_resize_max_width`, upload extensions/min resolution, `paths.models_dir` read via `runtime_config.py`. `tests/test_runtime_config_wiring.py` included in 49. | `app.model_version` / top-level YAML disclaimer still mirror `constants.py` (duplicate source of truth). |
| Locked APTOS hold-out metrics | COMPLETE AND VERIFIED | Inspected `outputs/external_metrics.json` (not re-run). n=550, accuracy 0.7927, quadratic κ 0.8503, referable sensitivity 0.8789, specificity 0.9419. Scope `INTERNAL_HOLDOUT`. Checkpoint `models/grading_fusion.pth`. Timestamp 2026-11-16T10:20:56Z. Referable counts from the binary matrix: 196/223 and 308/327. | Internal stratified 15% hold-out (seed 42). Not multi-site external validation. |
| Weighted checkpoint on the same hold-out | COMPLETE AND VERIFIED | Inspected `outputs/checkpoint_comparison_holdout.json`. Weighted accuracy 0.8036, quadratic κ 0.8659. Referable sensitivity and specificity recomputed this session from that confusion matrix: 189/223 = 0.8475 and 314/327 = 0.9602. | Default runtime checkpoint stays `models/grading_fusion.pth` (higher referable sensitivity). `outputs/weighted_training_log.txt` is empty. |
| ONNX parity artifact | COMPLETE AND VERIFIED | Inspected `outputs/onnx_parity.json`: 31/32 argmax agreement (0.96875) vs `grading_fusion_int8.onnx`. Max logit absolute difference on that sample set: 1.029. | Not re-run this session. `use_onnx` remains off. |
| Messidor / Messidor-2 graded evaluation | BLOCKED | Fundus files exist under `data/raw/messidor/`. `grades.csv` has 20 rows and columns `image,grade` only. `messidor_labels.verified` is absent. `scripts/tools/run_messidor_evaluation.py` refuses a file with no `label_source=official`. | Needs adjudicated labels (per-row `label_source=official` or the sidecar marker). Do not score the current CSV. |
| NV masks and trained NV U-Net | BLOCKED | `models/nv_unet.pth` is absent. `data/raw/nv` is absent. `scripts/train/train_nv.py` cannot train without masks. Heuristic NV unit tests in `tests/test_nv_estimation.py` passed inside the 43. | Ship masks and a trained checkpoint before citing an NV model. Until then the count is `heuristic_v1`. |
| FDA / device clearance | BLOCKED | Hold-out metadata and the API disclaimer say these figures are not device-performance claims. No prospective multi-site study is in this repo. | Regulatory clearance needs that study and a submission. This audit does not claim it. |
| History/stats gated when API key set | COMPLETE AND VERIFIED | `GET /api/history` and `GET /api/stats` use `Depends(_require_api_key)` same as screening reads. Default demo with no env key remains open. | — |
| Adversarial audit critical bugs fixed | COMPLETE AND VERIFIED | Ready false-positive, PDF `<` crash, XSS escape, borderline→HUMAN REVIEW, Grad-CAM non-fatal, Dockerfile pip fail-hard — covered by tests and/or E2E this session. | Residual: browser visual QA of CSS not screenshotted. |

## Commands this session

```text
.venv/Scripts/python.exe -m pytest tests -q
# 43 passed, 2 warnings in 7.14s

.venv/Scripts/python.exe scripts/tools/smoke_screen.py
# grade 0 / No DR / ROUTINE FOLLOW-UP

.venv/Scripts/python.exe scripts/tools/smoke_screen.py --sample samples/invalid/blank_black.jpg
# grade 0 / No DR / RECAPTURE

.venv/Scripts/python.exe scripts/tools/smoke_screen.py --sample samples/grade_2/moderate_npdr_001.png
.venv/Scripts/python.exe scripts/tools/smoke_screen.py --sample samples/grade_2/moderate_npdr_002.png
# both grade 2 / Moderate NPDR / REFER TO OPHTHALMOLOGIST
```
