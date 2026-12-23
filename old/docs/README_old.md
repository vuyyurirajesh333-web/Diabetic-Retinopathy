# RetinaScan AI — Diabetic Retinopathy Screening Website

Professional **FastAPI backend + clinical website frontend** for AI-assisted diabetic retinopathy screening.

> **Not a medical device.** Outputs support screening workflows only and are **not** clinically validated diagnoses.

The older Streamlit UI (`app/demo_ui.py`) is **deprecated**. Use the website below.

## Features (current website)

- **Five-class DR grading** with temperature-scaled probabilities, **P(referable)** (sum of P(grade ≥ 2)), and rule-based triage (`configs/config.yaml` → `triage.use_referable_probability`, default **true**).
- **Quality gate**, lesion/vessel/disc segmentation (U-Nets or honest heuristics), **Grad-CAM**, Mahalanobis OOD, domain shift, and optional **energy score** on logits.
- **Laterality** (OD / OS / unknown) and optional **encounter ID** on screening forms; stored in SQLite and audit rows.
- **History**: search, open results, PDF, **Export CSV** (`GET /api/screenings.csv`, no patient name or notes), **delete** record + artifacts (`DELETE /api/screenings/{id}`).
- **Audit log** UI and `GET /api/audit` (append-only JSONL; no PHI names/notes).
- **Monitoring** UI and `GET /api/drift` — local grade/decision PSI on the last 50 vs previous 50 screenings (research metric, not clinical surveillance).
- **Batch screening** API: `POST /api/batches` (up to 32 images, sequential background thread) + `GET /api/batches/{job_id}`; jobs in `data/db/batches.db`.
- **Security hardening**: optional `X-API-Key`, rate limit on screen, constant-time key compare, **non-loopback bind requires a key** (401 until `RETINASCAN_API_KEY` is set), CSP and related response headers, PDF/artifact path confinement, **inference lock** on singleton models.
- **Locked APTOS hold-out** metrics in `outputs/external_metrics.json` (Wilson 95% CIs on stored confusion counts; ECE null — no per-image probs in artifact). About page shows point estimates via `GET /api/evaluation`.
- **Grading options (off by default):** `grading.tta: none` (optional `hflip`) and `grading.ensemble: false` — no measured hold-out delta unless you re-run evaluation after enabling.

## Quick start

```bash
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

# Launch website (API + frontend)
python run_website.py
```

Open **http://127.0.0.1:8000**

### Docker (CPU demo)

```bash
docker compose up --build
```

Mounts `models/`, `data/db`, `outputs/`, and `samples/`. The default image runs **PyTorch on CPU** unless you add a GPU runtime and CUDA wheels yourself.

## Test samples

Use the bundled fundus images in `samples/`:

| Folder | Contents |
|--------|----------|
| `samples/grade_0` … `grade_4` | Example fundus images by DR grade |
| `samples/invalid` | Blank / noise / tiny / non-image for negative tests |

DR screening here uses **still fundus photographs**, not video. See `samples/README.md`.

In the website, open **Test Samples** or pick samples inside **New Screening**.

## Architecture

```
frontend/          Clinical website (HTML/CSS/JS)
backend/main.py    FastAPI API + static hosting
src/               Runtime ML library (pipeline, models, reports, DB)
scripts/train/     Training + calibration entry points
scripts/data/      Dataset prep utilities
scripts/tools/     Export / quantize / OOD stats
scripts/demos/     CLI demos for individual stages
samples/           Test fundus images
outputs/           Generated PDFs and screening artifacts
```

### Main API routes

| Method | Path | Auth | Notes |
|--------|------|------|--------|
| GET | `/api/health`, `/api/ready`, `/api/models/status`, `/api/evaluation`, `/api/grades`, `/api/samples` | Open | Health, readiness, locked metrics, grade list, sample library |
| POST | `/api/screen` | Key* + rate limit | Multipart; `laterality`, `encounter_id`, patient fields |
| GET | `/api/screenings`, `/api/history`, `/api/stats` | Key* | History and dashboard counts |
| GET | `/api/screenings.csv` | Key* | Non-PHI CSV export |
| GET | `/api/audit` | Key* | Audit JSONL feed |
| GET | `/api/drift` | Key* | Local PSI drift metric |
| GET/DELETE | `/api/screenings/{id}` | Key* | Detail; delete row + artifacts |
| GET | `/api/screenings/{id}/report`, `/api/artifacts/{id}/{file}` | Key* | PDF and overlay JPEGs |
| POST | `/api/batches` | Key* | Multi-image job (≤32) |
| GET | `/api/batches/{job_id}` | Key* | Batch job status |

\*Key required when `RETINASCAN_API_KEY` is set, `security.require_api_key` is true, or the server is bound to a **non-loopback** host (`app.host` not `127.0.0.1` / `localhost`).

## Models

Place checkpoints under `models/` (`grading_fusion.pth`, lesion/vessel/disc U-Nets, `ood_stats.npz`, etc.).

Recompute OOD stats after model changes:

```bash
python scripts/tools/compute_ood_stats.py
```

### Training (class-weighted fusion)

Locked split parameters live in `configs/splits.yaml` (15% stratified hold-out, seed 42 → `outputs/locked_holdout.csv`).

```bash
# Refresh hold-out manifest (optional; file usually already committed)
python scripts/data/create_validation_set.py

# Full training (GPU recommended)
python scripts/train/train_grading_fusion_weighted.py --class-weights auto

# Smoke on CPU / laptop
python scripts/train/train_grading_fusion_weighted.py --class-weights auto --max-epochs 1 --max-samples 64

# Optional soft ordinal blend (0 = weighted CE only)
python scripts/train/train_grading_fusion_weighted.py --class-weights auto --ordinal-penalty 0.2
```

Best checkpoint: `models/grading_fusion_weighted.pth` (quadratic κ on validation). Use `--overwrite-main` only if you intend to replace `models/grading_fusion.pth`.

Baseline unweighted trainer (different val split): `scripts/train/train_grading_fusion.py`.

See `scripts/README.md` for the full script map.

## Tests

```bash
python -m pytest tests/ -q
python scripts/tools/smoke_screen.py
```

**79** engineering tests (2026-11-16): API hardening, referable probability triage, TTA/ensemble flags, batch jobs, CSV/audit/drift/delete, inference lock, runtime config wiring, and more. They mock weights in API tests and do **not** replace clinical validation.

## Locked evaluation (real labels)

```bash
python scripts/tools/run_locked_evaluation.py
```

Writes `outputs/external_metrics.json` from a fixed APTOS stratified hold-out.

**Default model** (`grading_fusion.pth`, n=550): accuracy **79.3%**, κ **0.850**, referable sens/spec **0.879 / 0.942**.  
**Weighted experimental** (`grading_fusion_weighted.pth`): accuracy **80.4%**, κ **0.866**, referable sens/spec **0.848 / 0.960** — opt-in via `grading.checkpoint` in `configs/config.yaml`.

Internal hold-out only — not FDA-comparable. See `docs/EVALUATION_SNAPSHOT.md` and `docs/COMPLETION_STATUS.md`.

View in the website **About** page or `GET /api/evaluation`.

## Documentation

| Document | Audience |
|----------|----------|
| [`QUICK_START.md`](QUICK_START.md) | Get running in minutes |
| [`END_USER_GUIDE.md`](END_USER_GUIDE.md) | Non-technical operators (includes **best input** guidance) |
| [`INSTALLATION_AND_SETUP_GUIDE.md`](INSTALLATION_AND_SETUP_GUIDE.md) | Install from scratch |
| [`DEVELOPER_GUIDE.md`](DEVELOPER_GUIDE.md) | Architecture, APIs, maintenance |
| [`PROJECT_DOCUMENTATION_AND_USER_MANUAL.md`](PROJECT_DOCUMENTATION_AND_USER_MANUAL.md) | Full handover manual (all parts) |
| [`docs/COMPLETION_STATUS.md`](docs/COMPLETION_STATUS.md) | Tier 1–3 matrix completion statuses |
| [`docs/ENGINEERING_CYCLE_REPORT.md`](docs/ENGINEERING_CYCLE_REPORT.md) | This engineering cycle: shipped vs deferred |
| [`docs/DEVELOPMENT_OPPORTUNITY_MATRIX.md`](docs/DEVELOPMENT_OPPORTUNITY_MATRIX.md) | Prioritized improvement matrix |
| [`docs/screenshots/`](docs/screenshots/) | Live UI screenshots |
| Competitive analysis | [`PROJECT_COMPETITIVE_ANALYSIS_AND_INNOVATION_REPORT.md`](PROJECT_COMPETITIVE_ANALYSIS_AND_INNOVATION_REPORT.md) |

PDF for the main manual:

```bash
python scripts/tools/md_report_to_pdf.py PROJECT_DOCUMENTATION_AND_USER_MANUAL.md PROJECT_DOCUMENTATION_AND_USER_MANUAL.pdf
```

- Runtime config: `configs/config.yaml` (`triage.*`, `grading.tta`, `grading.ensemble`, optional `grading.use_onnx: true`)
- Env template: `.env.example`
- Optional API key for screening APIs: `RETINASCAN_API_KEY`

## Security note

Default **loopback** demo has no required auth unless `RETINASCAN_API_KEY` is set. Binding to a LAN address without a key still serves pages but **protected APIs return 401**. Responses include CSP, `X-Frame-Options: DENY`, and `X-Content-Type-Options: nosniff`. Do not store real patient PHI without access control and encryption.

**PHI at rest (optional):** Set `RETINASCAN_PHI_KEY` (generate with `python scripts/tools/generate_phi_key.py`) to Fernet-encrypt `patient_name` and `clinical_notes` in SQLite. `patient_id` stays plaintext for search. Without the key, those fields remain plaintext and the API logs a one-time startup warning.

**Rate limiting:** `POST /api/screen` is limited to `security.rate_limit_per_5min` requests per client IP per 5 minutes (default 30, in-memory — suitable for single-process demo).

**Retention:** Remove stale temp uploads (and optional orphan artifact folders) with:

```bash
python scripts/tools/cleanup_outputs.py --dry-run
python scripts/tools/cleanup_outputs.py --days 7
python scripts/tools/cleanup_outputs.py --prune-orphans
```
