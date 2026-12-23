"""Sequential batch screening routes.

Images in one job are screened one after another on a background thread.
A process-wide lock keeps jobs themselves from overlapping.
"""
from __future__ import annotations

import threading
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile

from src.core.image_utils import decode_image_bytes, validate_upload
from src.db.batch_jobs import BatchJobStore

_BATCH_LOCK = threading.Lock()
_MAX_FILES = 32
Thread = threading.Thread


def run_screening(**kwargs):
    """Call the existing screening pipeline. Tests may monkeypatch this."""
    from src.core.pipeline import run_screening as pipeline_run_screening

    return pipeline_run_screening(**kwargs)


def _live_run_screening(**kwargs):
    return run_screening(**kwargs)


def _normalize_laterality(value: Optional[str]) -> Optional[str]:
    if value is None or str(value).strip() == "":
        return None
    token = str(value).strip()
    upper = token.upper()
    if upper in {"OD", "OS"}:
        return upper
    if token.lower() == "unknown":
        return "unknown"
    raise HTTPException(
        status_code=400,
        detail="laterality must be one of: OD, OS, unknown.",
    )


def _clean_prefix(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) > 64 or any(ch in text for ch in "/\\"):
        raise HTTPException(status_code=400, detail="Invalid patient_id_prefix.")
    return text


def _safe_filename(raw: Optional[str], index: int) -> str:
    name = Path(str(raw or "")).name.strip()
    if not name or name in {".", ".."}:
        return f"image_{index + 1}.jpg"
    return name[:200]


def _patient_id(prefix: Optional[str], index: int) -> str:
    number = f"{index + 1:03d}"
    if prefix:
        return f"{prefix}-{number}"
    return f"batch-{number}"


def process_batch_job(
    *,
    job_id: str,
    store: BatchJobStore,
    screening_db,
    prepared: List[Dict[str, Any]],
    run_screening_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> None:
    """Screen each saved image in order and update item rows."""
    runner = run_screening_fn or run_screening
    with _BATCH_LOCK:
        store.set_job_status(job_id, "running")
        for item in prepared:
            path = Path(item["path"])
            store.set_item_status(item["item_id"], "running")
            try:
                image = decode_image_bytes(path.read_bytes())
                result = runner(
                    image_path=str(path),
                    img_bgr=image,
                    patient={
                        "patient_id": item["patient_id"],
                        "laterality": item.get("laterality"),
                        "screening_date": item.get("screening_date") or date.today().isoformat(),
                    },
                    include_gradcam=True,
                    include_mc_dropout=False,
                )
                screening_id = result.get("screening_id")
                if not screening_id:
                    raise RuntimeError("run_screening returned no screening_id.")
                try:
                    from src.core.artifacts import save_screening_artifacts

                    save_screening_artifacts(result)
                except Exception:
                    pass
                pdf_path = None
                try:
                    from src.report.pdf_report import generate_pdf_report

                    pdf_path = generate_pdf_report(result)
                    result["report_path"] = pdf_path
                except Exception:
                    pdf_path = None
                screening_db.save_screening(result, image_path=str(path), report_path=pdf_path)
                if pdf_path and hasattr(screening_db, "update_report_path"):
                    screening_db.update_report_path(str(screening_id), pdf_path)
                try:
                    from src.db.audit_log import append_screening_audit

                    grading = result.get("grading") or {}
                    summary = result.get("summary") or {}
                    patient = result.get("patient") or {}
                    append_screening_audit(
                        screening_id=str(screening_id),
                        patient_id=str(item["patient_id"]),
                        grade=summary.get("grade") if summary.get("grade") is not None else grading.get("grade"),
                        decision=str(result.get("decision") or summary.get("decision") or ""),
                        model_version=summary.get("model_version") or result.get("model_version"),
                        quality_label=(result.get("quality") or {}).get("label"),
                        ood_level=(result.get("ood") or {}).get("level"),
                        p_referable=grading.get("p_referable"),
                        laterality=patient.get("laterality") or item.get("laterality"),
                        encounter_id=patient.get("encounter_id"),
                        event_type="batch_screen",
                        timestamp_utc=result.get("timestamp_utc"),
                    )
                except Exception:
                    pass
                store.finish_item(
                    item["item_id"],
                    status="done",
                    screening_id=str(screening_id),
                )
            except Exception as exc:
                store.finish_item(
                    item["item_id"],
                    status="failed",
                    error=str(exc)[:500],
                )
            finally:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


def register_batch_routes(
    app: FastAPI,
    screening_db,
    *,
    require_api_key,
    upload_dir: Path,
    max_bytes: int,
    allowed_extensions=None,
    min_resolution: int = 64,
    batch_db_path: Optional[Path] = None,
) -> None:
    """Attach POST /api/batches and GET /api/batches/{job_id}."""
    app.state.batch_screening_db = screening_db
    app.state.batch_store = BatchJobStore(batch_db_path)
    app.state.batch_upload_dir = Path(upload_dir)
    app.state.batch_max_bytes = int(max_bytes)
    app.state.batch_allowed_extensions = allowed_extensions
    app.state.batch_min_resolution = int(min_resolution)
    app.state.batch_run_screening = _live_run_screening

    @app.post("/api/batches", dependencies=[Depends(require_api_key)])
    async def create_batch(
        request: Request,
        files: List[UploadFile] = File(...),
        patient_id_prefix: Optional[str] = Form(None),
        laterality: Optional[str] = Form(None),
    ):
        if not files:
            raise HTTPException(status_code=400, detail="At least one image is required.")
        if len(files) > _MAX_FILES:
            raise HTTPException(
                status_code=400,
                detail=f"Batch limit is {_MAX_FILES} images.",
            )
        prefix = _clean_prefix(patient_id_prefix)
        laterality_value = _normalize_laterality(laterality)
        upload_dir_path = Path(request.app.state.batch_upload_dir)
        upload_dir_path.mkdir(parents=True, exist_ok=True)
        limit = int(request.app.state.batch_max_bytes)
        written: List[Path] = []
        specs: List[Dict[str, Any]] = []
        try:
            for index, upload in enumerate(files):
                filename = _safe_filename(upload.filename, index)
                data = await upload.read()
                ok, message = validate_upload(
                    filename,
                    data,
                    max_bytes=limit,
                    allowed_extensions=request.app.state.batch_allowed_extensions,
                    min_resolution=int(request.app.state.batch_min_resolution),
                )
                if not ok:
                    raise HTTPException(status_code=400, detail=message)
                suffix = Path(filename).suffix.lower() or ".jpg"
                destination = upload_dir_path / f"batch_{uuid4().hex}{suffix}"
                destination.write_bytes(data)
                written.append(destination)
                specs.append(
                    {
                        "filename": filename,
                        "patient_id": _patient_id(prefix, index),
                        "laterality": laterality_value,
                        "path": str(destination),
                        "screening_date": date.today().isoformat(),
                    }
                )
            store: BatchJobStore = request.app.state.batch_store
            job = store.create_job(specs)
            prepared = []
            for spec, item in zip(specs, job["items"]):
                prepared.append(
                    {
                        "item_id": item["id"],
                        "path": spec["path"],
                        "patient_id": spec["patient_id"],
                        "laterality": spec["laterality"],
                        "screening_date": spec["screening_date"],
                    }
                )
            worker = Thread(
                target=process_batch_job,
                kwargs={
                    "job_id": job["id"],
                    "store": store,
                    "screening_db": request.app.state.batch_screening_db,
                    "prepared": prepared,
                    "run_screening_fn": request.app.state.batch_run_screening,
                },
                daemon=True,
            )
            worker.start()
            return {
                "job": job,
                "processing": "sequential",
                "note": "Images are screened one at a time on a background thread.",
            }
        except Exception:
            for path in written:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    @app.get("/api/batches/{job_id}", dependencies=[Depends(require_api_key)])
    def get_batch(request: Request, job_id: str):
        if not job_id or any(ch in job_id for ch in "/\\") or ".." in job_id:
            raise HTTPException(status_code=400, detail="Invalid batch job id.")
        job = request.app.state.batch_store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Batch job not found.")
        return job
