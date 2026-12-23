"""Edge/cloud routing helpers without fabricated grade outputs."""
import time
from typing import Optional

from src.core.pipeline import run_screening


def check_internet(timeout: float = 1.0) -> bool:
    import socket

    try:
        socket.create_connection(("1.1.1.1", 53), timeout=timeout)
        return True
    except OSError:
        return False


def run_edge_inference(image_path: str) -> dict:
    t0 = time.time()
    result = run_screening(image_path=image_path, include_gradcam=False)
    elapsed = time.time() - t0
    return {
        "mode": "edge_local",
        "latency_s": elapsed,
        "grade": result["grading"].get("grade"),
        "decision": result.get("decision"),
        "note": "Local pipeline inference (not a simulated random grade).",
    }


def run_cloud_inference(image_path: str) -> dict:
    # No remote endpoint configured — fall back to local with explicit note
    out = run_edge_inference(image_path)
    out["mode"] = "cloud_unavailable_fallback_local"
    out["note"] = "No cloud endpoint configured; executed locally."
    return out
