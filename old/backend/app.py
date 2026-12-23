"""
================================================================================
*** DEPRECATED — DO NOT USE FOR NEW RUNS OR DEPLOYMENTS ***
================================================================================

This module (``backend.app``) is LEGACY. It is kept only for historical
reference and comparison. The supported entrypoint is:

  python run_website.py   →  uvicorn ``backend.main:app``

Use ``backend/main.py`` instead. Do not import or run this file unless you
know you need the old behavior.
================================================================================

RetinaScan AI — FastAPI backend for the clinical screening website (LEGACY).
"""
from __future__ import annotations

import os

# Quarantine the legacy app so importing this module cannot stand up a second,
# less-hardened FastAPI (open CORS, no API key). Opt in only for historical diffs.
if os.environ.get("RETINASCAN_ALLOW_LEGACY_APP") != "1":
    raise RuntimeError(
        "backend.app is quarantined and must not be imported. "
        "Use backend.main:app (python run_website.py). "
        "Set RETINASCAN_ALLOW_LEGACY_APP=1 only to inspect this legacy module."
    )

import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.serializers import serialize_screening
from src.core.constants import DISCLAIMER, GRADE_NAMES, MODEL_VERSION
from src.core.image_utils import decode_image_bytes, validate_upload
from src.core.model_registry import get_registry
from src.core.pipeline import run_screening
from src.db.screening_db import ScreeningDB
from src.report.pdf_report import generate_pdf_report

UPLOAD_DIR = ROOT / "outputs" / "uploads"
REPORT_DIR = ROOT / "outputs" / "reports"
SAMPLES_DIR = ROOT / "samples"
FRONTEND_DIR = ROOT / "frontend"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="RetinaScan AI",
    description="Diabetic retinopathy screening API — research / clinical workflow support",
    version=MODEL_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = ScreeningDB()


def _save_upload(filename: str, data: bytes) -> Path:
    safe = Path(filename).name
    suffix = Path(safe).suffix.lower() or ".jpg"
    fd, path = tempfile.mkstemp(prefix="rs_", suffix=suffix, dir=str(UPLOAD_DIR))
    os.close(fd)
    Path(path).write_bytes(data)
    return Path(path)


@app.on_event("startup")
def _startup():
    # Warm model registry once at boot
    get_registry()


@app.get("/api/health")
def health():
    reg = get_registry()
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "device": str(reg.device),
        "models": reg.summary(),
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/grades")
def grades():
    return {"grades": GRADE_NAMES}


@app.get("/api/stats")
def stats():
    return db.stats()


@app.get("/api/history")
def history(limit: int = 50, search: Optional[str] = None):
    rows = db.list_screenings(limit=min(limit, 200), search=search)
    return {"items": rows, "count": len(rows)}


@app.get("/api/screenings/{screening_id}")
def get_screening(screening_id: str):
    record = db.get_screening(screening_id)
    if not record:
        raise HTTPException(status_code=404, detail="Screening not found")
    # Prefer stored summary JSON; images are not rehydrated from DB
    result = record.get("result") or {}
    return {
        "screening_id": record["screening_id"],
        "created_at": record["created_at"],
        "patient_id": record["patient_id"],
        "patient_name": record["patient_name"],
        "age": record["age"],
        "gender": record["gender"],
        "grade": record["grade"],
        "grade_name": record["grade_name"],
        "confidence": record["confidence"],
        "decision": record["decision"],
        "quality": record["quality"],
        "report_path": record["report_path"],
        "result": result,
        "has_pdf": bool(record.get("report_path") and Path(record["report_path"]).exists()),
    }


@app.get("/api/screenings/{screening_id}/pdf")
def download_pdf(screening_id: str):
    record = db.get_screening(screening_id)
    if not record:
        raise HTTPException(status_code=404, detail="Screening not found")
    path = record.get("report_path")
    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail="PDF report not found on disk")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"{screening_id}.pdf",
    )


@app.get("/api/samples")
def list_samples():
    """List bundled test fundus images for QA."""
    items = []
    if not SAMPLES_DIR.exists():
        return {"items": [], "note": "samples/ folder not found"}
    for path in sorted(SAMPLES_DIR.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        rel = path.relative_to(SAMPLES_DIR).as_posix()
        items.append(
            {
                "id": rel,
                "name": path.name,
                "category": path.parent.name,
                "url": f"/samples/{rel}",
            }
        )
    return {
        "items": items,
        "count": len(items),
        "note": "These are still fundus photographs for testing uploads. The pipeline expects images, not video.",
    }


@app.post("/api/screen")
async def screen(
    file: UploadFile = File(...),
    patient_id: str = Form(...),
    patient_name: Optional[str] = Form(None),
    age: Optional[int] = Form(None),
    gender: Optional[str] = Form(None),
    screening_date: Optional[str] = Form(None),
    clinical_notes: Optional[str] = Form(None),
):
    data = await file.read()
    ok, msg = validate_upload(file.filename or "upload.jpg", data)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    if not patient_id or not patient_id.strip():
        raise HTTPException(status_code=400, detail="Patient ID is required.")

    path = None
    try:
        path = _save_upload(file.filename or "upload.jpg", data)
        img = decode_image_bytes(data)
        patient = {
            "patient_id": patient_id.strip(),
            "patient_name": (patient_name or "").strip() or None,
            "age": age,
            "gender": (gender or "").strip() or None,
            "screening_date": screening_date,
            "clinical_notes": (clinical_notes or "").strip() or None,
        }
        result = run_screening(
            image_path=str(path),
            img_bgr=img,
            patient=patient,
            include_gradcam=True,
            include_mc_dropout=False,
        )
        pdf_path = generate_pdf_report(result)
        result["report_path"] = pdf_path
        db.save_screening(result, image_path=str(path), report_path=pdf_path)
        payload = serialize_screening(result, include_images=True)
        payload["report_url"] = f"/api/screenings/{result['screening_id']}/pdf"
        payload["report_page"] = f"/report.html?id={result['screening_id']}"
        return payload
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Screening failed: {e}") from e


@app.post("/api/screen/sample")
async def screen_sample(
    sample_id: str = Form(...),
    patient_id: str = Form("SAMPLE-TEST"),
    patient_name: Optional[str] = Form("Sample Patient"),
    age: Optional[int] = Form(55),
    gender: Optional[str] = Form(None),
    clinical_notes: Optional[str] = Form("Loaded from samples/ test set"),
):
    """Run screening on a bundled sample image (for QA without upload)."""
    sample_path = (SAMPLES_DIR / sample_id).resolve()
    if not str(sample_path).startswith(str(SAMPLES_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid sample path")
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    data = sample_path.read_bytes()
    ok, msg = validate_upload(sample_path.name, data)
    if not ok:
        # still allow invalid_tests through for rejection testing if decode works partially
        if "invalid_tests" not in sample_id:
            raise HTTPException(status_code=400, detail=msg)
    try:
        img = cv2.imread(str(sample_path))
        if img is None:
            raise HTTPException(status_code=400, detail="Could not read sample image")
        # Save a working copy under uploads
        path = _save_upload(sample_path.name, data if data else sample_path.read_bytes())
        cv2.imwrite(str(path), img)
        patient = {
            "patient_id": patient_id,
            "patient_name": patient_name,
            "age": age,
            "gender": gender,
            "screening_date": None,
            "clinical_notes": clinical_notes,
        }
        result = run_screening(
            image_path=str(path),
            img_bgr=img,
            patient=patient,
            include_gradcam=True,
        )
        pdf_path = generate_pdf_report(result)
        result["report_path"] = pdf_path
        db.save_screening(result, image_path=str(path), report_path=pdf_path)
        payload = serialize_screening(result, include_images=True)
        payload["report_url"] = f"/api/screenings/{result['screening_id']}/pdf"
        payload["sample_id"] = sample_id
        return payload
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Sample screening failed: {e}") from e


# Static mounts
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")


@app.get("/")
def index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>RetinaScan AI</h1><p>Frontend missing.</p>")
    return FileResponse(index_path)


@app.get("/{page_name}.html")
def html_page(page_name: str):
    path = FRONTEND_DIR / f"{page_name}.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Page not found")
    return FileResponse(path)
