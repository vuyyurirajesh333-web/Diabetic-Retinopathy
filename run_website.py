"""
Launch RetinaScan AI clinical website (FastAPI + frontend).

Usage:
  python run_website.py
Then open: http://127.0.0.1:8000

Host and port: ``RETINASCAN_HOST`` / ``RETINASCAN_PORT``, else ``configs/config.yaml`` ``app.host`` / ``app.port``.
"""
from __future__ import annotations

import os
from pathlib import Path

import sys

import uvicorn
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _resolve_bind() -> tuple[str, int]:
    host = os.environ.get("RETINASCAN_HOST")
    port_raw = os.environ.get("RETINASCAN_PORT")

    if host is None or port_raw is None:
        cfg_path = ROOT / "configs" / "config.yaml"
        if cfg_path.is_file():
            try:
                with cfg_path.open(encoding="utf-8") as fh:
                    loaded = yaml.safe_load(fh) or {}
                app_cfg = loaded.get("app") or {}
                if host is None:
                    host = app_cfg.get("host")
                if port_raw is None:
                    port_raw = app_cfg.get("port")
            except (OSError, yaml.YAMLError):
                pass

    return str(host or "127.0.0.1"), int(port_raw or 8000)


if __name__ == "__main__":
    bind_host, bind_port = _resolve_bind()
    uvicorn.run(
        "backend.main:app",
        host=bind_host,
        port=bind_port,
        reload=False,
        log_level="info",
    )