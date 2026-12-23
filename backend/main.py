"""
RetinaScan AI — FastAPI backend for the clinical screening website.

``run_website.py`` starts uvicorn with ``backend.main:app``.

Protected routes require ``X-API-Key`` when ``security.require_api_key`` is set,
when the API key environment variable is present, or when ``app.host`` is not
a loopback address. A public bind with no key does not abort startup: lifespan
logs a critical warning and those routes return 401.
"""
from __future__ import annotations

import csv
import hmac
import io
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import threading
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from time import monotonic
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import yaml
from fastapi import Depends, FastAPI, File, Form, HTTPException, Header, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_DEFAULT_CORS: List[str] = ["http://127.0.0.1:8000", "http://localhost:8000"]


def _load_config() -> Dict[str, Any]:
    """Load configs/config.yaml when present; fall back to in-code defaults."""
    defaults: Dict[str, Any] = {
        "app": {"cors_origins": list(_DEFAULT_CORS)},
        "uploads": {"max_bytes": 20 * 1024 * 1024, "cleanup_temp_after_screen": True},
        "security": {
            "require_api_key": False,
            "api_key_env": "RETINASCAN_API_KEY",
            "encrypt_phi": True,
            "rate_limit_per_5min": 30,
        },
    }
    path = ROOT / "configs" / "config.yaml"
    if not path.is_file() or path.stat().st_size == 0:
        return defaults
    try:
        with path.open(encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if not isinstance(loaded, dict):
            return defaults
    except (OSError, yaml.YAMLError):
        return defaults

    merged = dict(defaults)
    for key, value in loaded.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


CONFIG = _load_config()

from src.core.artifacts import save_screening_artifacts
from src.core.constants import DISCLAIMER, GRADE_NAMES, LESION_COLOURS
from src.core.image_utils import decode_image_bytes, validate_upload
from src.core.model_registry import configure_registry, get_registry
from src.core.runtime_config import uploads_runtime_options
from src.core.pipeline import run_screening
from src.db.audit_log import append_screening_audit, read_audit_events
from src.db.screening_db import SCREENING_CSV_COLUMNS, ScreeningDB, _strip_arrays, extract_p_referable
from src.privacy.phi_crypto import warn_if_plaintext_storage
from src.report.pdf_report import generate_pdf_report

UPLOAD_DIR = ROOT / "outputs" / "uploads"
REPORT_DIR = ROOT / "outputs" / "reports"
ARTIFACT_DIR = ROOT / "outputs" / "screenings"
SAMPLES_DIR = ROOT / "samples"
FRONTEND_DIR = ROOT / "frontend"

for d in (UPLOAD_DIR, REPORT_DIR, ARTIFACT_DIR):
    d.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DRIFT_LABEL = "local sample drift research metric"
_DRIFT_MIN_TOTAL = 30
# Everything is served from this computer. Nothing is loaded from other websites.
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'; "
    "object-src 'none'"
)


def _ensure_safe_screening_id(screening_id: str) -> None:
    if (
        not screening_id
        or ".." in screening_id
        or "/" in screening_id
        or "\\" in screening_id
    ):
        raise HTTPException(status_code=400, detail="Invalid screening id.")


def _resolve_under_artifacts(screening_id: str, *parts: str) -> Path:
    """Resolve a screening artifact path and reject anything outside ARTIFACT_DIR."""
    _ensure_safe_screening_id(screening_id)
    root = ARTIFACT_DIR.resolve()
    path = root.joinpath(screening_id, *parts).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    return path


class _SlidingWindowRateLimiter:
    """In-memory per-IP limiter for single-process demo deployments."""

    def __init__(self, max_requests: int, window_seconds: float = 300.0) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = monotonic()
        with self._lock:
            dq = self._hits[key]
            cutoff = now - self.window_seconds
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(now)
            return True


_rate_limit_per_5min = int((CONFIG.get("security") or {}).get("rate_limit_per_5min") or 30)
_screen_rate_limiter = _SlidingWindowRateLimiter(_rate_limit_per_5min, window_seconds=300.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    warn_if_plaintext_storage()
    # Public bind + missing API key: log and keep serving. Protected routes 401.
    _warn_if_public_bind_without_api_key()
    configure_registry(CONFIG)
    get_registry()
    yield


app = FastAPI(
    title="RetinaScan AI",
    description="Diabetic retinopathy screening API — research / clinical workflow support only.",
    version="2.0",
    lifespan=lifespan,
)

_cors_origins = CONFIG.get("app", {}).get("cors_origins") or _DEFAULT_CORS
if isinstance(_cors_origins, str):
    _cors_origins = [_cors_origins]

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = _CONTENT_SECURITY_POLICY
    return response


def _database_path() -> Path:
    configured = (CONFIG.get("paths") or {}).get("db_path") or "data/db/screenings.db"
    path = Path(str(configured))
    if path.is_absolute():
        return path
    return ROOT / path


db = ScreeningDB(_database_path())


def _api_key_env_name() -> str:
    return str((CONFIG.get("security") or {}).get("api_key_env") or "RETINASCAN_API_KEY")


def _bind_host() -> str:
    """Bind host from CONFIG app.host (not the request client)."""
    raw = (CONFIG.get("app") or {}).get("host", "127.0.0.1")
    host = str(raw or "127.0.0.1").strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host


def _is_loopback_bind() -> bool:
    return _bind_host() in _LOOPBACK_HOSTS


def _api_key_required() -> bool:
    """True when config or env asks for a key, or the process is not loopback-bound.

    On a non-loopback host this returns True even if ``require_api_key`` is false.
    If no key is configured, protected routes still return 401; startup continues.
    """
    sec = CONFIG.get("security") or {}
    if sec.get("require_api_key"):
        return True
    if os.environ.get(_api_key_env_name()):
        return True
    if not _is_loopback_bind():
        return True
    return False


def _expected_api_key() -> Optional[str]:
    return os.environ.get(_api_key_env_name())


def _warn_if_public_bind_without_api_key() -> None:
    if _is_loopback_bind() or _expected_api_key():
        return
    logger.critical(
        "RetinaScan is bound to non-loopback host %s but %s is unset. "
        "Startup continues; protected routes return 401 until an API key is configured.",
        _bind_host(),
        _api_key_env_name(),
    )


def _keys_match(provided: Optional[str], expected: str) -> bool:
    if not provided:
        return False
    try:
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
    except (TypeError, ValueError):
        return False


async def _require_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")) -> None:
    if not _api_key_required():
        return
    expected = _expected_api_key()
    if not expected:
        if not _is_loopback_bind():
            logger.error(
                "Rejecting request: API key is required on non-loopback host %s "
                "but %s is unset.",
                _bind_host(),
                _api_key_env_name(),
            )
        raise HTTPException(status_code=401, detail="Invalid or missing API key (X-API-Key).")
    if not _keys_match(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key (X-API-Key).")


async def _rate_limit_screen(request: Request) -> None:
    client = request.client
    client_ip = (client.host if client else None) or "unknown"
    if not _screen_rate_limiter.allow(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for screening uploads. Try again in a few minutes.",
        )


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        if obj.size <= 64:
            return obj.tolist()
        return f"<ndarray {list(obj.shape)}>"
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (bytes, bytearray)):
        return None
    return obj


def _public_result(result: Dict[str, Any]) -> Dict[str, Any]:
    payload = _strip_arrays(result)
    payload["artifact_paths"] = result.get("artifact_paths") or {}
    payload["report_url"] = f"/api/screenings/{result['screening_id']}/report"
    grading = payload.get("grading") or {}
    probs = grading.get("probabilities")
    if probs is not None and hasattr(probs, "tolist"):
        grading["probabilities"] = probs.tolist()
    elif isinstance(probs, (list, tuple)):
        grading["probabilities"] = [float(x) for x in probs]
    payload["grading"] = grading
    payload["disclaimer"] = result.get("disclaimer") or DISCLAIMER
    return _json_safe(payload)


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


def _normalize_encounter_id(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolve_report_download(report_path: str) -> Path:
    """Resolve a stored report path and reject anything outside REPORT_DIR."""
    root = REPORT_DIR.resolve()
    raw = Path(str(report_path))
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Report path is outside the reports directory.",
        )
    return candidate


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return format(value, ".6g")
    return str(value)


def _render_screening_csv(rows: List[Dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(SCREENING_CSV_COLUMNS),
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_cell(row.get(key)) for key in SCREENING_CSV_COLUMNS})
    return buffer.getvalue()


def _tally(rows: List[Dict[str, Any]], field: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        value = row.get(field)
        label = "null" if value is None else str(value)
        counts[label] = counts.get(label, 0) + 1
    return counts


def _population_stability_index(
    expected_counts: Dict[str, int],
    actual_counts: Dict[str, int],
) -> Optional[float]:
    """PSI of the recent grade histogram against the previous window."""
    keys = sorted(set(expected_counts) | set(actual_counts))
    if not keys:
        return None
    expected_total = sum(expected_counts.values())
    actual_total = sum(actual_counts.values())
    if expected_total <= 0 or actual_total <= 0:
        return None
    epsilon = 1e-4
    expected_denom = expected_total + epsilon * len(keys)
    actual_denom = actual_total + epsilon * len(keys)
    psi = 0.0
    for key in keys:
        expected = (expected_counts.get(key, 0) + epsilon) / expected_denom
        actual = (actual_counts.get(key, 0) + epsilon) / actual_denom
        psi += (actual - expected) * math.log(actual / expected)
    return round(psi, 6)


def _remove_screening_files(screening_id: str, report_path: Optional[str]) -> None:
    art_dir = _resolve_under_artifacts(screening_id)
    if art_dir.exists():
        if art_dir.is_dir() and not art_dir.is_symlink():
            shutil.rmtree(art_dir)
        else:
            art_dir.unlink()
    if not report_path:
        return
    try:
        pdf = _resolve_report_download(str(report_path))
    except HTTPException:
        logger.error(
            "Refusing to delete report outside %s for screening %s",
            REPORT_DIR,
            screening_id,
        )
        return
    if pdf.is_file():
        pdf.unlink()


def _grading_model_ready() -> tuple[bool, str]:
    summary = get_registry().summary()
    grading_status = str(summary.get("grading", "unknown"))
    is_ready = grading_status == "loaded" or grading_status.startswith("loaded")
    return is_ready, grading_status


@app.get("/api/health")
def health():
    reg = get_registry()
    return {
        "status": "ok",
        "model_version": reg.model_version,
        "device": str(reg.device),
        "models": reg.summary(),
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/ready")
def ready():
    is_ready, grading_status = _grading_model_ready()
    return {
        "ready": is_ready,
        "grading": grading_status,
        "models": get_registry().summary(),
    }


@app.get("/api/history", dependencies=[Depends(_require_api_key)])
def history_alias(limit: int = Query(50, ge=1, le=200), search: Optional[str] = None):
    """Alias used by some frontend helpers."""
    items = db.list_screenings(limit=limit, search=search)
    return {"items": items, "count": len(items)}


@app.get("/api/models/status")
def model_status():
    reg = get_registry()
    return {"device": str(reg.device), "components": reg.summary(), "model_version": reg.model_version}


@app.get("/api/stats", dependencies=[Depends(_require_api_key)])
def stats():
    return {**db.stats(), "reviews": db.review_stats()}


@app.get("/api/evaluation")
def evaluation_metrics():
    """Measured results, exactly as written by scripts/evaluate. Nothing is typed in by hand."""
    folder = ROOT / "outputs" / "evaluation"
    found: Dict[str, Any] = {}
    for name in ("test_metrics", "messidor_metrics", "old_metrics", "old_messidor_metrics", "lesions", "vessels", "landmarks", "quality", "heatmap",
                 "ablation", "edge"):
        path = folder / f"{name}.json"
        if path.is_file():
            try:
                found[name] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=500, detail=f"Could not read {path.name}: {exc}")
    grading = found.get("test_metrics")
    if grading:
        grading.get("workflow", {}).pop("missed_referable_ids", None)
    for other in found.values():
        if isinstance(other, dict):
            other.get("workflow", {}).pop("missed_referable_ids", None)
    current = get_registry().model_version
    return {
        "available": grading is not None,
        "note": "" if grading else "No test results yet. Run scripts/evaluate/run_all.py.",
        "matches_current_model": bool(grading) and grading.get("model_version") == current,
        "results": found,
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/grades")
def grades():
    return {
        "grades": [{"id": k, "name": v} for k, v in GRADE_NAMES.items()],
        "lesions": [{"id": k, "label": v["label"], "colour": v["hex"]} for k, v in LESION_COLOURS.items()],
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/samples")
def list_samples():
    items = []
    if not SAMPLES_DIR.exists():
        return {"samples": [], "note": "samples/ folder not found"}
    for path in sorted(SAMPLES_DIR.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        # Prefer clean grade_* and invalid folders; skip nested fundus duplicates if grade_* exists
        rel = path.relative_to(SAMPLES_DIR).as_posix()
        if rel.startswith("fundus/"):
            continue
        items.append(
            {
                "id": rel,
                "name": path.name,
                "folder": path.parent.relative_to(SAMPLES_DIR).as_posix(),
                "url": f"/samples/{rel}",
                "size_bytes": path.stat().st_size,
            }
        )
    return {
        "samples": items,
        "note": (
            "These are still fundus photographs for testing. "
            "Diabetic retinopathy screening in this system uses images, not video."
        ),
    }


@app.post("/api/screen", dependencies=[Depends(_require_api_key), Depends(_rate_limit_screen)])
async def screen(
    request: Request,
    file: UploadFile = File(...),
    patient_id: str = Form(...),
    patient_name: Optional[str] = Form(None),
    age: Optional[str] = Form(None),
    gender: Optional[str] = Form(None),
    screening_date: Optional[str] = Form(None),
    clinical_notes: Optional[str] = Form(None),
    laterality: Optional[str] = Form(None),
    encounter_id: Optional[str] = Form(None),
):
    if not patient_id or not str(patient_id).strip():
        raise HTTPException(status_code=400, detail="Patient ID is required.")
    laterality_value = _normalize_laterality(laterality)
    encounter_value = _normalize_encounter_id(encounter_id)

    max_bytes = int((CONFIG.get("uploads") or {}).get("max_bytes") or (20 * 1024 * 1024))
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds {max_bytes} byte limit.",
                )
        except ValueError:
            pass

    data = await file.read()
    upload_opts = uploads_runtime_options(CONFIG)
    ok, msg = validate_upload(
        file.filename or "upload.jpg",
        data,
        max_bytes=max_bytes,
        allowed_extensions=upload_opts["allowed_extensions"],
        min_resolution=upload_opts["min_resolution"],
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)

    try:
        img = decode_image_bytes(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {e}")

    suffix = Path(file.filename or "upload.jpg").suffix.lower() or ".jpg"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=str(UPLOAD_DIR))
    image_path = tmp.name
    cleanup_temp = bool((CONFIG.get("uploads") or {}).get("cleanup_temp_after_screen", True))

    try:
        tmp.write(data)
        tmp.close()

        age_val = None
        if age not in (None, ""):
            try:
                age_val = int(age)
            except ValueError:
                raise HTTPException(status_code=400, detail="Age must be an integer.")

        patient = {
            "patient_id": str(patient_id).strip(),
            "patient_name": (patient_name or "").strip() or None,
            "age": age_val,
            "gender": (gender or "").strip() or None,
            "screening_date": screening_date or date.today().isoformat(),
            "clinical_notes": (clinical_notes or "").strip() or None,
            "laterality": laterality_value,
            "encounter_id": encounter_value,
        }

        try:
            result = run_screening(
                image_path=image_path,
                img_bgr=img,
                patient=patient,
                include_gradcam=True,
                include_mc_dropout=False,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Screening pipeline failed: {e}")

        save_screening_artifacts(result)
        pdf_path = None
        try:
            pdf_path = generate_pdf_report(result)
        except Exception:
            logger.exception(
                "PDF generation failed for screening %s; saving result without a report",
                result.get("screening_id"),
            )
            pdf_path = None
        result["report_path"] = pdf_path
        db.save_screening(result, image_path=image_path, report_path=pdf_path)
        if pdf_path:
            db.update_report_path(result["screening_id"], pdf_path)
        summary = result.get("summary") or {}
        grading = result.get("grading") or {}
        quality = result.get("quality") or {}
        ood = result.get("ood") or {}
        checkpoint = (CONFIG.get("grading") or {}).get("grader_package")
        client_ip = request.client.host if request.client else None
        append_screening_audit(
            screening_id=result["screening_id"],
            patient_id=patient["patient_id"],
            grade=summary.get("grade") if summary.get("grade") is not None else grading.get("grade"),
            decision=str(result.get("decision") or summary.get("decision") or ""),
            client_ip=client_ip,
            timestamp_utc=result.get("timestamp_utc") or summary.get("timestamp_utc"),
            model_version=summary.get("model_version") or result.get("model_version"),
            checkpoint=str(checkpoint) if checkpoint else None,
            quality_label=summary.get("quality_label") or quality.get("label"),
            ood_level=summary.get("ood") if summary.get("ood") is not None else ood.get("level"),
            p_referable=extract_p_referable(result),
            laterality=patient.get("laterality"),
            encounter_id=patient.get("encounter_id"),
            event_type="screen",
        )
        return _public_result(result)
    finally:
        if cleanup_temp:
            try:
                Path(image_path).unlink(missing_ok=True)
            except OSError:
                pass


@app.get("/api/screenings.csv", dependencies=[Depends(_require_api_key)])
def export_screenings_csv():
    """Screening table export. Omits patient_name and clinical_notes."""
    body = _render_screening_csv(db.export_csv_rows())
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="screenings.csv"'},
    )


@app.get("/api/audit", dependencies=[Depends(_require_api_key)])
def audit_events(limit: int = Query(200, ge=1, le=1000)):
    events = read_audit_events(limit=limit)
    return {"events": events, "count": len(events), "limit": limit}


@app.get("/api/drift", dependencies=[Depends(_require_api_key)])
def drift_metrics():
    """Local sample drift research metric: last 50 outcomes vs the previous 50."""
    sample = db.outcome_sample(window=50)
    total = int(sample["total"])
    if total < _DRIFT_MIN_TOTAL:
        return {
            "available": False,
            "label": _DRIFT_LABEL,
            "total": total,
            "minimum_total": _DRIFT_MIN_TOTAL,
            "reason": "Fewer than 30 local screenings; drift comparison is not shown.",
            "recent": None,
            "previous": None,
            "psi_grade": None,
        }
    recent = sample["recent"]
    previous = sample["previous"]
    recent_grades = _tally(recent, "grade")
    previous_grades = _tally(previous, "grade")
    psi = None
    if recent and previous:
        psi = _population_stability_index(previous_grades, recent_grades)
    return {
        "available": True,
        "label": _DRIFT_LABEL,
        "note": (
            "Compares decisions and grades in the most recent 50 local screenings "
            "with the previous 50. This is a research metric on the local sample, "
            "not a clinical monitoring system."
        ),
        "total": total,
        "window": 50,
        "recent": {
            "count": len(recent),
            "by_grade": recent_grades,
            "by_decision": _tally(recent, "decision"),
        },
        "previous": {
            "count": len(previous),
            "by_grade": previous_grades,
            "by_decision": _tally(previous, "decision"),
        },
        "psi_grade": psi,
    }


@app.get("/api/screenings", dependencies=[Depends(_require_api_key)])
def list_screenings(limit: int = Query(50, ge=1, le=200), search: Optional[str] = None):
    return {"screenings": db.list_screenings(limit=limit, search=search)}


@app.get("/api/screenings/{screening_id}", dependencies=[Depends(_require_api_key)])
def get_screening(screening_id: str):
    art_dir = _resolve_under_artifacts(screening_id)
    record = db.get_screening(screening_id)
    if not record:
        raise HTTPException(status_code=404, detail="Screening not found.")
    result = record.get("result") or {}
    artifacts = {}
    if art_dir.exists():
        for p in art_dir.glob("*.jpg"):
            artifacts[p.stem] = f"/api/artifacts/{screening_id}/{p.name}"
    result["artifact_paths"] = artifacts
    result["report_url"] = f"/api/screenings/{screening_id}/report"
    return {
        "screening_id": screening_id,
        "created_at": record.get("created_at"),
        "patient_id": record.get("patient_id"),
        "patient_name": record.get("patient_name"),
        "report_path": record.get("report_path"),
        "result": _json_safe(result),
        "review": db.get_review(screening_id),
    }


@app.post("/api/screenings/{screening_id}/review", dependencies=[Depends(_require_api_key)])
def review_screening(
    screening_id: str,
    outcome: str = Form(...),
    grade: Optional[int] = Form(None, ge=0, le=4),
    reviewer: Optional[str] = Form(None, max_length=120),
    comment: Optional[str] = Form(None, max_length=2000),
):
    """A person checks the result: agree, change the grade, or say the photo cannot be graded."""
    _ensure_safe_screening_id(screening_id)
    record = db.get_screening(screening_id)
    if not record:
        raise HTTPException(status_code=404, detail="Screening not found.")
    if outcome not in {"agree", "change", "ungradable"}:
        raise HTTPException(status_code=400, detail="outcome must be agree, change or ungradable.")
    model_grade = record.get("grade")
    if outcome == "agree":
        if model_grade is None:
            raise HTTPException(status_code=400, detail="The model gave no grade, so there is nothing to agree with.")
        grade = model_grade
    elif outcome == "change" and grade is None:
        raise HTTPException(status_code=400, detail="Choose the correct grade.")
    elif outcome == "ungradable":
        grade = None
    review = db.save_review(screening_id, outcome, model_grade, grade, reviewer, comment)
    append_screening_audit(
        screening_id=screening_id, patient_id=str(record.get("patient_id") or ""), grade=grade,
        decision=f"review: {outcome}", model_version=record.get("model_version"), event_type="review",
    )
    return review


@app.delete("/api/screenings/{screening_id}", dependencies=[Depends(_require_api_key)])
def delete_screening_record(screening_id: str):
    _ensure_safe_screening_id(screening_id)
    record = db.get_screening(screening_id)
    if not record:
        raise HTTPException(status_code=404, detail="Screening not found.")
    _remove_screening_files(screening_id, record.get("report_path"))
    if not db.delete_screening(screening_id):
        raise HTTPException(status_code=404, detail="Screening not found.")
    try:
        append_screening_audit(
            screening_id=screening_id,
            patient_id=str(record.get("patient_id") or ""),
            grade=record.get("grade"),
            decision=str(record.get("decision") or ""),
            model_version=record.get("model_version"),
            laterality=record.get("laterality"),
            encounter_id=record.get("encounter_id"),
            p_referable=record.get("p_referable"),
            event_type="delete",
        )
    except Exception:
        logger.exception("Failed to write delete audit for screening %s", screening_id)
    return {"deleted": True, "screening_id": screening_id}


@app.get("/api/screenings/{screening_id}/report", dependencies=[Depends(_require_api_key)])
def download_report(screening_id: str):
    _ensure_safe_screening_id(screening_id)
    record = db.get_screening(screening_id)
    if not record:
        raise HTTPException(status_code=404, detail="Screening not found.")
    report_path = record.get("report_path")
    if not report_path:
        raise HTTPException(status_code=404, detail="PDF report not available on disk.")
    path = _resolve_report_download(str(report_path))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="PDF report not available on disk.")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"{screening_id}.pdf",
    )


@app.get("/api/artifacts/{screening_id}/{filename}", dependencies=[Depends(_require_api_key)])
def get_artifact(screening_id: str, filename: str):
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    path = _resolve_under_artifacts(screening_id, filename)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


# Sequential batch screening. Routes stay in batch_routes so this module only registers them.
from backend.batch_routes import register_batch_routes

_upload_opts = uploads_runtime_options(CONFIG)
register_batch_routes(
    app,
    db,
    require_api_key=_require_api_key,
    upload_dir=UPLOAD_DIR,
    max_bytes=int(_upload_opts["max_bytes"]),
    allowed_extensions=_upload_opts["allowed_extensions"],
    min_resolution=int(_upload_opts["min_resolution"]),
    batch_db_path=ROOT / "data" / "db" / "batches.db",
)


# Static assets (after API routes)
app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
if (FRONTEND_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
