# RetinaScan AI — Quick start (Windows, Git Bash)

Research screening site only. **Not a medical device.** Outputs are not a diagnosis.

Run these commands from the project root (`dr-screening`). The program does **not** read a `.env` file by itself. Set variables in the shell before you start it, or leave them unset and use the defaults.

## 1. Activate the virtual environment

```bash
source .venv/Scripts/activate
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

## 3. Start the website

```bash
python run_website.py
```

Then open **http://127.0.0.1:8000**.

Bind address comes from `RETINASCAN_HOST` and `RETINASCAN_PORT` when those are set. Otherwise it uses `app.host` and `app.port` in `configs/config.yaml` (`127.0.0.1` and `8000`).

Stop the server with **Ctrl+C** in that terminal.

## 4. Try a sample

In the browser: **New Screening** or **Test Samples**. The sidebar also has **Audit** (screening/delete events) and **Monitoring** (local drift PSI — research only).

On disk, a known smoke image is:

`samples/grade_0/no_dr_001.png`

Other still fundus images are under `samples/grade_0` … `samples/grade_4`. `samples/invalid/` holds blank, noise, and tiny files for rejection checks. This pipeline uses images, not video.

## 5. Tests and one-image smoke check

With the same venv active, from the project root:

```bash
python -m pytest tests/ -q
python scripts/tools/smoke_screen.py
```

`smoke_screen.py` runs `samples/grade_0/no_dr_001.png` through the pipeline and prints grade, grade name, and triage decision. It uses patient id `SMOKE-001`.

```bash
python scripts/tools/smoke_screen.py --sample samples/grade_2/moderate_npdr_001.png
python scripts/tools/smoke_screen.py --via-client
```

`--via-client` posts the file to `/api/screen` through a test client instead of calling the pipeline directly. The website does not need to be running for that.

## Environment variables

Template (not loaded automatically): `.env.example`. Export what you need, then start `python run_website.py`.

| Variable | Role |
| --- | --- |
| `RETINASCAN_HOST` | Bind host. Overrides `configs/config.yaml` `app.host`. Default `127.0.0.1`. |
| `RETINASCAN_PORT` | Bind port. Overrides `app.port`. Default `8000`. |
| `RETINASCAN_API_KEY` | If this is set, if `security.require_api_key` is true in `configs/config.yaml`, or if the server binds to a **non-loopback** host, protected routes require header `X-API-Key` equal to this value. That includes screening, history, stats, CSV export, audit, drift, batch jobs, delete, PDF download, and artifact images. Paste the same value on the website **About** page. With loopback bind, default config, and this variable unset, the local demo does not require a key. |
| `RETINASCAN_PHI_KEY` | Optional Fernet key. When it is valid and `security.encrypt_phi` is true (the default), `patient_name` and `clinical_notes` are encrypted in SQLite. `patient_id` stays plain text so search still works. Generate a key with `python scripts/tools/generate_phi_key.py`. Without a valid key, those fields are stored as plain text. |

Example:

```bash
export RETINASCAN_HOST=127.0.0.1
export RETINASCAN_PORT=8000
export RETINASCAN_API_KEY='your-key'
python run_website.py
```

Screening uploads are also rate-limited (default **30 per client IP per 5 minutes**, `security.rate_limit_per_5min` in `configs/config.yaml`).

**New screening fields (optional):** **Laterality** — OD (right), OS (left), or Unknown (default). **Encounter ID** — free text for grouping bilateral visits. Sent as form fields on `POST /api/screen`.
