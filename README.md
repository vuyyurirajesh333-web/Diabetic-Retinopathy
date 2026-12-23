# RetinaScan: diabetic retinopathy screening

A student research project. You give it a photo of the back of the eye. It checks the photo,
gives a grade from 0 to 4, marks what it can see, and suggests a next step.

**It is not a medical device. Do not use it to diagnose or treat anyone.**

On test photos like its training photos it found 91.5% of eyes needing a specialist. On photos from other
hospitals (Messidor-2, France) it found only 37.9%. Do not rely on a "routine" result.

## Start the website

In PowerShell, inside this folder:

```powershell
.venv\Scripts\python.exe run_website.py
```

Then open http://127.0.0.1:8000. To stop it, press Ctrl+C in PowerShell.

## Install on another computer

You need Python 3.11. The `models` and `samples` folders must be copied too, because the trained models and the
dataset photos are not on GitHub.

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Check that everything works

```powershell
.venv\Scripts\python.exe -m pytest tests tests_models -q
```

```powershell
.venv\Scripts\python.exe scripts\demo.py all
```

## Where things are

| Folder | Contents |
|---|---|
| `frontend/`, `backend/` | The website and its server |
| `src/core/` | Photo cropping, grading, lesion marks, and the full pipeline |
| `src/triage/rules.py` | The rules that choose the next step |
| `models/` | Trained models. Each one is a `.pth` file and a `.json` file |
| `models/old/` | The first version's models, no longer used |
| `scripts/` | Training, testing and tools ([list](scripts/README.md)) |
| `notebooks/` | Training a bigger model in Google Colab |
| `outputs/evaluation/` | Measured test results |
| `docs/RETRAINING_AND_DATA.md` | Data you can add, and how to retrain |
| `old/` | Replaced code and guides, kept for reference |
| `Project_Report/` | The full Word report, audit and clinical review |

## Settings

Everything is in `configs/config.yaml`. Restart the website after a change.

- **Encrypt names and notes:** make a key with `scripts\tools\generate_phi_key.py` and set it as `RETINASCAN_PHI_KEY`.
- **Ask for an access key:** set `RETINASCAN_API_KEY`. This is required if other computers can reach the website.
