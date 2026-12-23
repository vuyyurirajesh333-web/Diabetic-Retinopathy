# RetinaScan AI — Developer Guide

Canonical runtime: `python run_website.py`, which runs uvicorn on `backend.main:app`. The clinical UI is the SPA at `frontend/index.html`. Library code lives in `src/`. SQLite history lives at `data/db/screenings.db`.

This system supports a research screening workflow. It is not a medical device.

## Architecture

```
Browser
  frontend/index.html + frontend/js/app.js + frontend/css/app.css
        │  fetch /api/…   and static /css /js /samples
        ▼
backend/main.py          FastAPI
  auth (optional X-API-Key), upload checks, rate limit
  ScreeningDB, PDF, audit JSONL
        │
        ▼
src/core/pipeline.py     run_screening()
  quality → clinical features → grade → uncertainty
  → OOD / domain shift → Grad-CAM → triage
        │
        ▼
src/core/model_registry.py    one ModelRegistry, checkpoints under models/
src/core/runtime_config.py    reads configs/config.yaml
```

`backend/main.py` loads `configs/config.yaml` at import, calls `configure_registry(CONFIG)` on startup, and warms `get_registry()`. A screening request decodes the upload, calls `run_screening`, writes image artifacts, builds a PDF when that step succeeds, inserts a row in SQLite, and appends `outputs/audit/screenings.jsonl`.

The SPA is one HTML document. Sidebar buttons switch views (`dashboard`, `screening`, `history`, `audit`, `monitoring`, `samples`, `about`) inside `frontend/js/app.js`. FastAPI serves `index.html` at `/` and mounts `/css`, `/js`, and `/samples`.

## Directory map

| Path | Role |
|------|------|
| `run_website.py` | Process entry. Binds host/port and starts uvicorn. |
| `backend/main.py` | Supported FastAPI application. |
| `backend/batch_routes.py` | Batch screening routes (`/api/batches`). |
| `backend/serializers.py` | Used by the legacy module `backend/app.py`. |
| `frontend/index.html`, `frontend/js/app.js`, `frontend/css/app.css` | Live SPA. |
| `frontend/LEGACY.md` | Lists unused multi-page HTML/JS/CSS. |
| `src/core/` | Pipeline, model registry, runtime config, image checks, artifacts. |
| `src/db/screening_db.py` | SQLite history. |
| `src/db/audit_log.py` | Append-only JSONL audit (no patient name or notes). |
| `src/privacy/phi_crypto.py` | Optional Fernet encryption. |
| `src/report/pdf_report.py` | PDF report. |
| `src/quality/`, `src/lesions/`, `src/segmentation/` | Stage helpers used by the core pipeline. |
| `scripts/train/` | Training and temperature calibration. |
| `scripts/data/` | Hold-out manifest and dataset prep. |
| `scripts/tools/` | Locked eval, ONNX parity, export, cleanup, PHI key. |
| `scripts/demos/` | CLI demos. `run_full_ai.py` calls the same pipeline. |
| `scripts/bootstrap.py` | Puts the repo root on `sys.path` for scripts. |
| `configs/config.yaml` | Runtime flags the website and pipeline read. |
| `configs/splits.yaml` | Locked APTOS split (15% hold-out, seed 42). |
| `models/` | Checkpoints and `ood_stats.npz`. |
| `samples/` | Bundled fundus images and invalid files. |
| `outputs/` | Reports, screening artifacts, metrics, audit log. |
| `data/db/screenings.db` | Created on first `ScreeningDB` use. |
| `tests/` | Pytest. `tests/conftest.py` mocks the registry for API tests. |
| `docker-compose.yml`, `Dockerfile` | Local demo image. |
| `backend/app.py` | Legacy API. See below. |
| `app/demo_ui.py`, `app/DEPRECATED.md` | Legacy Streamlit UI. |

## Entry points

| Command | What it starts |
|---------|----------------|
| `python run_website.py` | Supported website and API. |
| `python -m pytest tests/ -q` | Engineering tests. |
| `python scripts/tools/smoke_screen.py` | One sample through `run_screening`. `--via-client` posts to `POST /api/screen` with `TestClient`. |
| `python scripts/tools/run_locked_evaluation.py` | Locked APTOS hold-out → `outputs/external_metrics.json`. |
| `python scripts/train/train_grading_fusion_weighted.py` | Class-weighted fusion trainer. |
| `python scripts/demos/run_full_ai.py path/to/fundus.jpg` | CLI screening demo. |

Host and port: environment `RETINASCAN_HOST` and `RETINASCAN_PORT` win. If either is unset, `run_website.py` reads `app.host` and `app.port` from `configs/config.yaml` (`127.0.0.1` and `8000`). Uvicorn `reload` is false.

Scripts call `scripts.bootstrap.setup_project_root()` so they can be launched from another working directory. The website launcher expects to live at the repo root (`Path(__file__).parent`).

## HTTP API

Auth turns on when `RETINASCAN_API_KEY` is non-empty, when `security.require_api_key` is true, or when the process is bound to a **non-loopback** host (`app.host` not in `127.0.0.1`, `localhost`, `::1`). Protected routes then require header `X-API-Key` equal to the environment value (`security.api_key_env`, default `RETINASCAN_API_KEY`). Keys are compared with `hmac.compare_digest`. A missing or wrong key returns **401**. On a public bind with no key configured, startup logs a critical warning and protected routes stay **401**.

Every HTTP response gets security headers from middleware: `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`.

`POST /api/screen` also uses an in-memory sliding window: `security.rate_limit_per_5min` requests per client IP per 300 seconds (default 30). Excess requests return **429**. The window is per process.

CORS origins come from `app.cors_origins` (default `http://127.0.0.1:8000` and `http://localhost:8000`).

| Method | Path | Auth | Behavior |
|--------|------|------|----------|
| GET | `/` | Open | `frontend/index.html`. |
| GET | `/api/health` | Open | `status`, `model_version`, device, registry summary, disclaimer. |
| GET | `/api/ready` | Open | `ready` is true when grading status is `loaded` or starts with `loaded`. |
| GET | `/api/models/status` | Open | Device and component status strings. |
| GET | `/api/evaluation` | Open | Reads `outputs/external_metrics.json` when present. |
| GET | `/api/grades` | Open | Grades 0–4 from `src/core/constants.py`. |
| GET | `/api/samples` | Open | Images under `samples/`, skipping `fundus/`. |
| GET | `/api/history` | Key | Alias of the history list. Query `limit` (1–200, default 50) and `search`. Body: `{items, count}`. |
| GET | `/api/stats` | Key | Counts by grade and decision from SQLite. |
| GET | `/api/screenings` | Key | Same query params. Body: `{screenings: [...]}`. |
| GET | `/api/screenings/{screening_id}` | Key | Stored result plus artifact URLs. **404** if unknown. |
| GET | `/api/screenings/{screening_id}/report` | Key | PDF file. **404** if the row or file is missing. |
| GET | `/api/artifacts/{screening_id}/{filename}` | Key | JPEG under `outputs/screenings/<id>/`. Path traversal is rejected (**400**). |
| GET | `/api/screenings.csv` | Key | CSV export via `SCREENING_CSV_COLUMNS` (no name or notes). |
| GET | `/api/audit` | Key | Query `limit` (1–1000, default 200). JSONL-backed events. |
| GET | `/api/drift` | Key | Local PSI on last 50 vs previous 50 screenings (min 30 total). |
| DELETE | `/api/screenings/{screening_id}` | Key | Removes DB row, artifacts, PDF; appends audit `delete` event. |
| POST | `/api/batches` | Key | Multipart `files` (≤32), optional `patient_id_prefix`, `laterality`. |
| GET | `/api/batches/{job_id}` | Key | Job status from `data/db/batches.db`. |
| POST | `/api/screen` | Key + rate limit | Multipart screening. |

`POST /api/screen` form fields:

| Field | Required | Notes |
|-------|----------|--------|
| `file` | Yes | `.jpg`, `.jpeg`, or `.png`. Default max 20 MB (`uploads.max_bytes`). Minimum side `uploads.min_resolution` (64). |
| `patient_id` | Yes | Stored in plaintext for search. |
| `patient_name` | No | Encrypted at rest when PHI encryption is active. |
| `age` | No | Integer or omitted. |
| `gender` | No | |
| `screening_date` | No | Defaults to today’s date. |
| `clinical_notes` | No | Encrypted at rest when PHI encryption is active. |
| `laterality` | No | `OD`, `OS`, `unknown`, or omit/null. Other values → **400**. |
| `encounter_id` | No | Optional visit id string. |

Success returns the public result (large image arrays stripped) plus `report_url`. Pipeline exceptions return **500**. Invalid uploads return **400**. Oversize `Content-Length` returns **413**.

Screening IDs look like `RS-YYYYMMDD-` plus 8 hex characters. Static mounts (`/css`, `/js`, `/samples`) are registered after the API routes.

The About page in the SPA stores an optional key in `localStorage` under `retinascan_api_key` and attaches it on `fetch`.

## Screening pipeline

`run_screening()` in `src/core/pipeline.py` is the single pass the API uses (`include_gradcam=True`, `include_mc_dropout=False`).

1. **Display resize.** If the image width is above `grading.display_max_width` (default 1000), `resize_image` scales width and height together. Height alone does not trigger a resize.
2. **Quality.** `compute_quality` mixes a ResNet18 score (`quality_model.pth`, scaled to 0–100) with focus, illumination, field-of-view, contrast, and a fundus-plausibility veto. Implausible images are forced to `BAD` / `REJECT`. Otherwise: below `quality.borderline_threshold` (40) is `BAD` / `REJECT`; below `quality.accept_threshold` (50) is `BORDERLINE` / `REVIEW`; at or above 50 the status is `ACCEPT`, and the label is `BORDERLINE` until the score reaches 60, then `GOOD`. Triage treats a `BORDERLINE` label as human review, including that 50–60 band.
3. **Clinical features.** Eight values, same order as training (`ma_count`, `he_count`, `ex_count`, `nv_count`, `total_lesions`, `lesion_density`, `vessel_density`, `disc_diameter`). Images are resized to `grading.clinical_resize_max_width` (default 512). Vessels, optic disc, and MA/HE/EX masks use U-Nets when those checkpoints load, otherwise heuristic fallbacks in `src/core/segmentation_ops.py`. NV uses `nv_unet.pth` when loaded; this tree falls back to `heuristic_v1`.
4. **Grade.** `EvidenceAwareFusion`: ResNet18 image tower (ImageNet mean/std, resize **224×224** hardcoded in `preprocess_fundus_tensor`) plus an MLP on the 8 clinical features, 5 logits. Temperature from `models/temperature.txt` scales logits before softmax. Argmax is the grade (`GRADE_NAMES`: 0 No DR through 4 Proliferative DR).
5. **Uncertainty.** Entropy of the softmax. The API does not run MC dropout.
6. **OOD and domain shift.** OOD needs `ood_stats.npz` and a loaded grader (Mahalanobis / PCA-whitened distance against training references). Missing stats yield level `Not available`, which triage treats as neutral.
7. **Grad-CAM.** Attempted when grading is available. Failure is recorded on the result and does not abort the request.
8. **Lesion evidence.** `STRONG`, `MODERATE`, or `WEAK` from lesion count and density.
9. **Triage** (`triage_runtime_options()`): quality and uncertainty rules first; then by default **`use_referable_probability: true`** compares `grading.p_referable` (sum of P(grade ≥ `referable_grade_min`)) to `referable_probability_threshold` (default 0.5) with lesion-evidence gating. Set `use_referable_probability: false` to use argmax-grade referral rules only.

After the pipeline returns, `save_screening_artifacts` writes JPEGs under `outputs/screenings/<id>/`, `generate_pdf_report` writes a PDF (a PDF failure is logged and the row is still saved), and `ScreeningDB.save_screening` stores a JSON payload with image arrays removed.

`model_version` on results is the constant `grading_fusion_v1` in `src/core/constants.py`.

## ModelRegistry

`src/core/model_registry.py` keeps one registry behind a lock. Each `ModelRegistry` exposes `inference_lock` (`threading.RLock`). `grade_image` and `compute_gradcam` acquire it so concurrent `/api/screen` requests do not corrupt shared GPU state. `get_registry()` builds it once. `configure_registry(config)` (called from the FastAPI lifespan) applies YAML and reloads the grading checkpoint if `grading.checkpoint` changed. `grading.load_fovea: false` skips loading the fovea checkpoint unless explicitly enabled.

| Registry key | File | Architecture |
|--------------|------|----------------|
| `grading` | Path in `grading.checkpoint` | `EvidenceAwareFusion` (ResNet18 + clinical MLP, 5 classes) |
| `quality` | `quality_model.pth` | ResNet18, 1 logit |
| `fovea` | `fovea_regression.pth` | ResNet18, 2 outputs. Loaded for status; `src/core` screening does not call it. |
| `vessel` | `vessel_unet.pth` | `smp.Unet`, encoder `resnet34`, 1 class |
| `optic_disc` | `optic_disc_unet.pth` | Same U-Net |
| `ma`, `he`, `ex`, `nv` | `ma_unet.pth`, `he_unet.pth`, `ex_unet.pth`, `nv_unet.pth` | Same U-Net |

Device is `cuda` when PyTorch sees a GPU, otherwise `cpu`. Checkpoints load with `weights_only=True` when that argument exists, and fall back for older pickles. A missing file sets status `missing: …` and stores `None`. `summary()` is what `/api/health` returns.

ONNX sessions, when enabled, use `CPUExecutionProvider` only.

## Config keys that are wired

`configs/config.yaml` is loaded by `backend/main.py` and by `src/core/runtime_config.py`. These keys change behavior:

| Key | Consumer |
|-----|----------|
| `app.host`, `app.port` | `run_website.py`, unless `RETINASCAN_HOST` / `RETINASCAN_PORT` are set. |
| `app.cors_origins` | CORS middleware in `backend/main.py`. |
| `uploads.max_bytes` | Reject oversized bodies (413) and `validate_upload`. |
| `uploads.allowed_extensions` | `validate_upload` (default `.jpg`, `.jpeg`, `.png`). |
| `uploads.min_resolution` | Minimum height and width (default 64). |
| `uploads.cleanup_temp_after_screen` | Delete the temp upload after the request (default true). |
| `quality.accept_threshold`, `quality.borderline_threshold` | `compute_quality`. |
| `triage.referable_grade_min` | Referable class cutoff for `p_referable` sum and PDF flag. |
| `triage.use_referable_probability` | When true (default), triage uses `p_referable` vs threshold. |
| `triage.referable_probability_threshold` | Default 0.5. |
| `grading.checkpoint` | Fusion weights loaded by `ModelRegistry`. |
| `grading.tta` | `none` (default) or `hflip` — average logits before temperature. |
| `grading.ensemble` | When true, average softmax with `grading.ensemble_checkpoint` (off by default). |
| `grading.load_fovea` | Skip fovea weights when false (default). |
| `paths.db_path` | SQLite path for `ScreeningDB` in `backend/main.py`. |
| `grading.use_onnx`, `grading.onnx_prefer_int8` | ONNX grading path. |
| `grading.display_max_width` | Display resize in `run_screening`. |
| `grading.clinical_resize_max_width` | Clinical-feature resize. |
| `paths.models_dir` | Directory `ModelRegistry` scans for the fixed filenames above. Relative paths are under the repo root. |
| `security.require_api_key`, `security.api_key_env` | Auth switch and env var name (default `RETINASCAN_API_KEY`). |
| `security.encrypt_phi` | Allows Fernet encryption when `RETINASCAN_PHI_KEY` is valid. |
| `security.rate_limit_per_5min` | `POST /api/screen` limiter. |

These YAML keys are documentation or duplicates of constants. Changing them does not move code:

| Key | What the code does instead |
|-----|----------------------------|
| `app.name`, `app.model_version` | Title is hardcoded; version is `MODEL_VERSION` in `src/core/constants.py`. |
| `grading.input_size` | Preprocess always resizes to 224×224. |
| `grading.temperature_file` | Registry reads `<models_dir>/temperature.txt`. |
| `paths.samples_dir`, `uploads_dir`, `reports_dir`, `artifacts_dir` | `backend/main.py` uses fixed defaults under the repo root; only `paths.db_path` is read for the screenings database. |
| `disclaimer` | Live text is `DISCLAIMER` in `src/core/constants.py` (it includes one extra sentence about clinical interpretation). |

`configs/splits.yaml` is read by `scripts/data/create_validation_set.py`. The weighted trainer and `run_locked_evaluation.py` hardcode the same 15% / seed 42 protocol and the manifest `outputs/locked_holdout.csv`.

## Tests, evaluation, and weighted training

Engineering tests (they mock weights in `conftest.py` and do not replace clinical validation):

```bash
python -m pytest tests/ -q
```

Coverage (**79 tests**, 2026-11-16) includes upload validation, quality thresholds, referable-probability triage, TTA/ensemble config, batch jobs, CSV/audit/drift/delete APIs, inference lock, PHI and rate limiting, ready/evaluation endpoints, ONNX-disabled fallback, NV helpers, PDF generation, and runtime-config wiring.

Locked internal evaluation (needs APTOS images and labels under `data/raw/aptos`, clinical features CSV, and the hold-out manifest):

```bash
python scripts/data/create_validation_set.py
python scripts/tools/run_locked_evaluation.py
```

The script scores the checkpoint currently configured in `grading.checkpoint` and writes `outputs/external_metrics.json`. The About page and `GET /api/evaluation` read that file. Metrics are an APTOS train-split hold-out, not an external or regulatory study.

Published snapshot for the default checkpoint (`grading_fusion.pth`, n=550): accuracy 79.3%, quadratic κ 0.850, referable sensitivity/specificity 0.879 / 0.942. The weighted file on the same hold-out: accuracy 80.4%, κ 0.866, referable sensitivity/specificity 0.848 / 0.960. See `docs/EVALUATION_SNAPSHOT.md`.

Compare both checkpoints on that hold-out:

```bash
python scripts/tools/compare_checkpoints_holdout.py
```

Weighted training (GPU recommended; APTOS images plus `data/processed/aptos/clinical_features.csv`):

```bash
python scripts/train/train_grading_fusion_weighted.py --class-weights auto
```

Behavior of that script:

- Excludes IDs in `outputs/locked_holdout.csv` (stratified 15%, seed 42).
- Takes a stratified 15% validation slice (seed 42) from the remaining pool.
- Saves the best validation quadratic κ to `models/grading_fusion_weighted.pth`.
- Leaves `models/grading_fusion.pth` unchanged unless you pass `--overwrite-main`.
- `--ordinal-penalty` (default `0`) blends weighted cross-entropy with a soft adjacent-grade target. This is not CORAL ordinal regression.
- Smoke run: `--max-epochs 1 --max-samples 64 --class-weights auto`.
- Other flags: `--epochs` (default 10), `--batch-size`, `--lr`, `--ordinal-bandwidth`, `--resume-from`, `--dry-run`, `--output`.

The older unweighted trainer is `scripts/train/train_grading_fusion.py`. It can overwrite `models/grading_fusion.pth` and does not use the locked split the same way. Prefer the weighted script for new training runs.

Messidor scoring is `scripts/tools/run_messidor_evaluation.py`. It refuses to run without a verified label marker.

Recompute OOD stats after a grading-weight change:

```bash
python scripts/tools/compute_ood_stats.py
```

## Switch the grading checkpoint

1. Set `grading.checkpoint` in `configs/config.yaml` to a path relative to the repo root, for example `models/grading_fusion_weighted.pth`.
2. Restart `python run_website.py`. The registry reads the path at startup.
3. Confirm `GET /api/models/status`: grading status should be `loaded (grading_fusion_weighted.pth)`.
4. Re-run `python scripts/tools/run_locked_evaluation.py` if the About page should show metrics for the new file. That script records whichever checkpoint the registry loaded.

`--overwrite-main` on the trainer copies the best weighted weights onto `models/grading_fusion.pth`. Use that only when you intend to replace the default file. The safer switch is the YAML path above.

`paths.models_dir` changes where `quality_model.pth` and the U-Nets are found. The grading file follows `grading.checkpoint`, which may be an absolute path or a repo-relative path.

## ONNX flag

`grading.use_onnx` defaults to **false**. Live grading then uses PyTorch only. `grade_image` calls `ModelRegistry.run_grading_onnx` first; with the flag false that method returns `None` and the PyTorch forward runs.

If you set `use_onnx: true` and restart:

- With `onnx_prefer_int8: true` (the default), the registry tries `models/grading_fusion_int8.onnx`, then `models/grading_fusion.onnx`.
- The session is created with `CPUExecutionProvider` even when the PyTorch model sits on CUDA.
- Missing `onnxruntime`, a missing file, a bad session, or a runtime error falls back to the PyTorch checkpoint and logs a warning. Status `grading_onnx_runtime` records the outcome.
- Both ONNX files in this tree were exported from the fusion grader. They are not a separate clinical model. INT8 weights are an approximation of the FP32 net.

An offline parity check already stored in `outputs/onnx_parity.json` compared PyTorch `grading_fusion.pth` with `grading_fusion_int8.onnx` on 32 images: 31/32 argmax agreement (0.96875) and a max absolute logit difference of about 1.03. The script `scripts/tools/check_onnx_parity.py` does not flip `use_onnx` in YAML; it builds a temporary registry. Treat that file as an export check, not as permission to enable ONNX for screening without repeating the comparison.

## Security notes

- Default bind is `127.0.0.1`. Docker sets `RETINASCAN_HOST=0.0.0.0` inside the container and publishes port 8000.
- With no API key and `require_api_key: false`, every route on that host is open. Set `RETINASCAN_API_KEY` before any shared or PHI use. The server does not read `.env` by itself; export the variable in the process environment.
- PHI encryption covers `patient_name` and `clinical_notes` in the SQLite columns and inside `result_json`. `patient_id`, age, gender, grade, and decision stay queryable. When encryption is active, history search matches `patient_id` and `screening_id` only.
- Startup calls `warn_if_plaintext_storage()` once if the key is missing or `encrypt_phi` is false.
- A wrong Fernet key cannot decrypt existing ciphertext (`decrypt_field` returns `None` on `InvalidToken`).
- The audit log (`outputs/audit/screenings.jsonl`) stores screening id, patient id, timestamp, grade, decision, optional client IP, `p_referable`, laterality, encounter id, model version, quality/OOD summary fields, and `event_type` (`screen` or `delete`). It rejects unknown extra fields. Patient name and clinical notes are never stored.
- Artifact and report paths reject `..` and separators in the screening id and filename.
- Rate limiting is in-memory. Multiple workers do not share one counter.
- Temp uploads are deleted after a successful or failed screen when `uploads.cleanup_temp_after_screen` is true. Stale files and orphan artifact folders:

```bash
python scripts/tools/cleanup_outputs.py --dry-run
python scripts/tools/cleanup_outputs.py --days 7
python scripts/tools/cleanup_outputs.py --prune-orphans
```

- Do not put real patient images in `samples/` or commit PHI databases.

## Extending the product

Add behavior on the live path:

1. **Pipeline stage.** Implement it under `src/` and call it from `run_screening` so the API, PDF, and CLI demo stay aligned. Return JSON-serializable fields; large arrays are stripped before SQLite.
2. **New checkpoint.** Register it in `ModelRegistry._load_all` with an explicit filename under `paths.models_dir`, and surface a status string. Keep heuristic fallbacks when the file is absent so `/api/health` still starts.
3. **HTTP route.** Add it in `backend/main.py`. Use `Depends(_require_api_key)` for anything that reads screenings or PHI. Keep static mounts at the bottom of the module.
4. **UI.** Add a view section in `frontend/index.html` and wire it in `frontend/js/app.js` (`setView`). Use inline error banners (`showError`), not `alert`. The SPA talks to the API with `fetch` and the stored `X-API-Key`.
5. **Config.** Read new knobs through `src/core/runtime_config.py` and cover them with a test next to `tests/test_runtime_config_wiring.py`. Keys left only in YAML are not applied.
6. **Tests.** `tests/conftest.py` patches `get_registry` before importing `backend.main`. Endpoint tests should follow that pattern so they do not load every U-Net.

Training code should keep excluding `outputs/locked_holdout.csv` so evaluation IDs stay out of the fit.

## What is legacy

Do not start these for new work. They remain in the tree for reference.

| Item | Status |
|------|--------|
| `backend/app.py` | Module docstring marks it deprecated. Older FastAPI app with open CORS (`allow_origins=["*"]`) and no API-key or PHI path. Supported import is `backend.main:app`. |
| `app/demo_ui.py` | Streamlit demo. `app/DEPRECATED.md` points back to `python run_website.py`. `streamlit` is still in `requirements.txt` because that file and older demos import it. |
| `frontend/LEGACY.md` | Documents unused files: `screening.html`, `clinical.css`, `screening.js`, `dashboard.js`, `history.js`, `report.js`, `samples.js`. They are not mounted by `backend/main.py`. New UI goes in `index.html` and `js/app.js`. |
| `export_models.py` at the repo root | Older export script. The maintained tool is `scripts/tools/export_models.py`. |
| `backups/audit_20261111/` | Snapshot of older modules. Not on the import path. |

`scripts/README.md` states the same rule: library code in `src/`, runnable entry points in `scripts/`, website via `run_website.py`.
