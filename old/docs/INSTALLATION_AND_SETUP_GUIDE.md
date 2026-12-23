# RetinaScan AI — Installation and Setup

This guide matches the repository as it runs today: `python run_website.py` serves the FastAPI app in `backend/main.py` and the single-page site in `frontend/`.

RetinaScan AI is a research screening workflow. It is not a medical device and its outputs are not a diagnosis.

## Prerequisites

| Requirement | Why |
|-------------|-----|
| Python 3.10 or newer | The app, tests, and Docker image (`python:3.11-slim-bookworm`) target this range. |
| Git | Clone the repository, or open an existing checkout. |
| pip | Installs `requirements.txt` into a virtual environment. |
| Disk space for checkpoints | `models/` holds the fusion grader and U-Nets (hundreds of megabytes). |
| Optional NVIDIA GPU + CUDA 12.1 | `requirements.txt` pins `torch==2.5.1+cu121` and `torchvision==0.20.1+cu121`. CPU inference works when CUDA is unavailable; the process uses `cuda` only if `torch.cuda.is_available()` is true. |

Also useful: a modern browser for `http://127.0.0.1:8000`, and Docker Desktop if you use the compose stack.

## Get the project

Clone, or open the folder you already have:

```bash
git clone <repository-url> dr-screening
cd dr-screening
```

The project root is the directory that contains `run_website.py`, `requirements.txt`, `backend/`, `frontend/`, `src/`, and `configs/`.

## Virtual environment

Create the environment once from the project root. The folder name used in this repo is `.venv`.

### Windows Git Bash

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
```

`source .venv/Scripts/activate` is the Git Bash form. `source .venv/bin/activate` is the Linux/macOS layout and will not find the Windows venv.

### Windows Command Prompt (cmd)

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

If `python` is the Microsoft Store stub or an older interpreter, use the py launcher:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

PowerShell uses `.venv\Scripts\Activate.ps1`. If execution policy blocks it, use Git Bash or cmd for the steps in this guide.

Confirm the interpreter inside the venv:

```bash
python --version
```

Expect `3.10` or newer.

## Install Python packages

`requirements.txt` is a pinned lockfile (FastAPI, uvicorn, OpenCV, segmentation-models-pytorch, reportlab, pytest, cryptography, and the CUDA 12.1 PyTorch wheels).

The `+cu121` builds are published on the PyTorch wheel index, not as normal PyPI filenames. A plain `pip install -r requirements.txt` against PyPI alone fails to find `torch==2.5.1+cu121`.

### NVIDIA machine (CUDA 12.1)

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

### CPU-only machine

The lockfile names CUDA wheels. Point pip at the CPU index for those two packages, then install the rest without letting pip replace them with the CUDA pin:

```bash
pip install torch==2.5.1+cpu torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

If the second command tries to replace torch with `+cu121` and fails, install the non-torch lines from a copy of `requirements.txt` that omits the `torch` and `torchvision` lines, and keep the CPU wheels you already installed. Inference still runs; `ModelRegistry` selects CPU when CUDA is not available.

Check the install:

```bash
python -c "import torch, fastapi, cv2, yaml; print(torch.__version__, torch.cuda.is_available())"
```

## Checkpoints in `models/`

Place weights under `models/` (or mount that folder in Docker). A current checkout of this project already contains:

| File | Role |
|------|------|
| `grading_fusion.pth` | Default grader. `configs/config.yaml` sets `grading.checkpoint` to this file. `/api/ready` is true when this checkpoint loads. |
| `grading_fusion_weighted.pth` | Optional grader. Switch by editing `grading.checkpoint`. Higher locked-holdout accuracy and quadratic kappa, slightly lower referable sensitivity. |
| `vessel_unet.pth` | Vessel segmentation (U-Net, ResNet34 encoder). |
| `optic_disc_unet.pth` | Optic disc U-Net. |
| `ma_unet.pth`, `he_unet.pth`, `ex_unet.pth` | Microaneurysm, hemorrhage, and exudate U-Nets. |
| `quality_model.pth` | Quality score head (ResNet18, 1 output). |
| `fovea_regression.pth` | Loaded by the registry. The live screening pipeline in `src/core/pipeline.py` does not call it. |
| `ood_stats.npz` | Out-of-distribution reference. Missing file marks OOD as unavailable. |
| `temperature.txt` | Softmax temperature. Missing file uses `1.0`. |
| `grading_fusion.onnx`, `grading_fusion_int8.onnx` | Used only when `grading.use_onnx` is true. Default is false. |

`nv_unet.pth` is optional and is **not** in the current `models/` folder. Neovascularization then uses the documented `heuristic_v1` estimate in `src/core/nv_estimation.py`.

Quick check from Git Bash or cmd (after `cd` to the project root):

```bash
python -c "from pathlib import Path; need=['grading_fusion.pth','vessel_unet.pth','optic_disc_unet.pth','ma_unet.pth','he_unet.pth','ex_unet.pth'];
missing=[n for n in need if not (Path('models')/n).is_file()];
print('ok' if not missing else 'missing: '+', '.join(missing))"
```

Screening can still start if a U-Net is missing: that stage falls back to a heuristic and the model status string becomes `missing: <filename>`. A missing grading checkpoint means `/api/ready` returns `"ready": false` and grading is unavailable.

## Optional environment variables

`.env.example` is a template. The application does not load a `.env` file (there is no `python-dotenv` usage). Export variables in the same shell that starts the server.

```bash
# Git Bash — after copying values into .env
set -a
source .env
set +a
```

```bat
REM cmd — set them directly (cmd does not source .env)
set RETINASCAN_HOST=127.0.0.1
set RETINASCAN_PORT=8000
set RETINASCAN_API_KEY=
set RETINASCAN_PHI_KEY=
```

| Variable | Effect when set |
|----------|-----------------|
| `RETINASCAN_HOST` | Bind address. Overrides `app.host` in `configs/config.yaml`. Default `127.0.0.1`. |
| `RETINASCAN_PORT` | Port. Overrides `app.port`. Default `8000`. |
| `RETINASCAN_API_KEY` | If non-empty, protected routes require header `X-API-Key` with the same value. Empty on **loopback** means the local demo does not require a key (unless `security.require_api_key` is true in YAML). Binding to `0.0.0.0` or another non-loopback address **always** requires a key for protected routes, even when this variable is unset. |
| `RETINASCAN_PHI_KEY` | Fernet key. With `security.encrypt_phi: true` (the default), `patient_name` and `clinical_notes` are encrypted in SQLite. `patient_id` stays plaintext so history search still works. |

Generate a PHI key inside the venv:

```bash
python scripts/tools/generate_phi_key.py
```

Paste the printed `RETINASCAN_PHI_KEY=...` into the environment before starting the server. Losing the key means those ciphertext fields cannot be decrypted. Without a key, startup logs a one-time warning and stores the two fields in plaintext.

The website can remember an API key in browser `localStorage` (`retinascan_api_key`) and send it as `X-API-Key`. That storage is for the local browser only.

## First run

From the project root, with the venv active:

```bash
python run_website.py
```

`run_website.py` starts uvicorn on `backend.main:app` with `reload=False`. Open:

**http://127.0.0.1:8000**

The sidebar has Dashboard, New Screening, History, **Audit**, **Monitoring**, Test Samples, and About. Sample fundus photos live under `samples/grade_0` through `samples/grade_4`. `samples/invalid` holds files used for negative checks.

SQLite path: `paths.db_path` in `configs/config.yaml` (default `data/db/screenings.db`) is read by `backend/main.py`. Batch jobs use `data/db/batches.db`.

Confirm the process:

- `GET http://127.0.0.1:8000/api/health` returns `"status": "ok"` and a `models` map.
- `GET http://127.0.0.1:8000/api/ready` returns `"ready": true` when `grading_fusion.pth` (or whichever file `grading.checkpoint` names) loaded.

The first import creates `outputs/uploads`, `outputs/reports`, `outputs/screenings`, and `data/db/screenings.db` if they are missing.

Stop the server with Ctrl+C.

Optional one-image smoke test (separate from the website process):

```bash
python scripts/tools/smoke_screen.py
python -m pytest tests/ -q
```

## Docker Compose alternative

`docker-compose.yml` builds `Dockerfile` and publishes port 8000. It sets `RETINASCAN_HOST=0.0.0.0` and `RETINASCAN_PORT=8000`, and mounts `models/`, `data/db`, `outputs/`, and `samples/` from the host so checkpoints and the SQLite file survive container recreation.

```bash
docker compose up --build
```

Then open http://127.0.0.1:8000.

The compose file is a CPU-oriented demo. It does not request a GPU. `Dockerfile` runs `pip install -r requirements.txt` with no PyTorch extra index, so the `+cu121` pins can fail the image build the same way a bare pip install fails on PyPI. For a CPU image, adjust the torch install to the CPU wheel index before relying on this stack. Inside the container, inference stays on CPU unless you add an NVIDIA runtime and CUDA-enabled PyTorch yourself.

## Common install failures

**`No matching distribution found for torch==2.5.1+cu121`.**  
The pin is a CUDA 12.1 wheel. Add `--extra-index-url https://download.pytorch.org/whl/cu121`, or install the `+cpu` wheels on a machine without that CUDA build.

**`python` is not 3.10+.**  
Recreate `.venv` with `py -3.11 -m venv .venv` (cmd) or the full path to the interpreter you want.

**Activate does nothing / `source .venv/bin/activate` fails on Windows.**  
Git Bash uses `source .venv/Scripts/activate`. cmd uses `.venv\Scripts\activate.bat`.

**`import cv2` fails with a DLL error.**  
Install the Microsoft Visual C++ Redistributable used by `opencv-python`, then retry inside the venv.

**Port 8000 already in use.**  
Set `RETINASCAN_PORT` to a free port (and open that URL). The variable overrides `app.port`.

**Browser loads, `/api/ready` is false.**  
`models/grading_fusion.pth` is missing, unreadable, or `grading.checkpoint` points at another missing file. The status string is on `/api/health` under `models.grading`.

**API key errors (`401`) on screening or history.**  
A non-empty `RETINASCAN_API_KEY` in the server process turns on auth. The browser key (About page) must match, sent as `X-API-Key`. An empty variable leaves the local demo open. Setting the variable only in a `.env` file has no effect until that shell exports it.

**`429` on upload.**  
`POST /api/screen` allows `security.rate_limit_per_5min` requests per client IP per 5 minutes (default 30). The limiter is in-memory and resets when the process restarts.

**PHI still plaintext.**  
`RETINASCAN_PHI_KEY` was unset or invalid in the server process, or `security.encrypt_phi` is false. Restart after exporting a valid Fernet key.

**Docker build stops on torch.**  
See the CUDA pin note above. The compose file does not change `requirements.txt`.
