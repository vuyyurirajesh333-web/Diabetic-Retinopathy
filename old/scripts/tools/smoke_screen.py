"""
Run one sample fundus image through screening for local smoke verification.

Examples:
  .venv/Scripts/python.exe scripts/tools/smoke_screen.py
  .venv/Scripts/python.exe scripts/tools/smoke_screen.py --via-client
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_SAMPLE = ROOT / "samples" / "grade_0" / "no_dr_001.png"
PATIENT_ID = "SMOKE-001"


def _run_pipeline(sample: Path) -> None:
    from src.core.pipeline import run_screening

    result = run_screening(
        image_path=str(sample),
        patient={"patient_id": PATIENT_ID, "patient_name": "Smoke Test"},
        include_gradcam=False,
        include_mc_dropout=False,
    )
    grading = result.get("grading") or {}
    print(f"grade: {grading.get('grade')}")
    print(f"grade_name: {grading.get('grade_name')}")
    print(f"decision: {result.get('decision')}")


def _run_test_client(sample: Path) -> None:
    from fastapi.testclient import TestClient

    from backend.main import app

    with sample.open("rb") as fh:
        data = fh.read()
    with TestClient(app) as client:
        response = client.post(
            "/api/screen",
            data={"patient_id": PATIENT_ID},
            files={"file": (sample.name, data, "image/png")},
        )
    if response.status_code != 200:
        print(f"HTTP {response.status_code}: {response.text}", file=sys.stderr)
        sys.exit(1)
    body = response.json()
    grading = body.get("grading") or {}
    print(f"grade: {grading.get('grade')}")
    print(f"grade_name: {grading.get('grade_name')}")
    print(f"decision: {body.get('decision')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test one fundus screening.")
    parser.add_argument(
        "--sample",
        type=Path,
        default=DEFAULT_SAMPLE,
        help="Path to a sample fundus image (default: grade_0/no_dr_001.png)",
    )
    parser.add_argument(
        "--via-client",
        action="store_true",
        help="POST /api/screen via FastAPI TestClient instead of calling the pipeline directly",
    )
    args = parser.parse_args()
    sample = args.sample if args.sample.is_absolute() else ROOT / args.sample
    if not sample.is_file():
        print(f"Sample not found: {sample}", file=sys.stderr)
        sys.exit(1)

    if args.via_client:
        _run_test_client(sample)
    else:
        _run_pipeline(sample)


if __name__ == "__main__":
    main()