"""Follow-up hardening: upload limits, MC temperature, auth reads, history count."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

from src.core.image_utils import validate_upload


def test_validate_upload_reports_actual_byte_limit():
    ok, msg = validate_upload("photo.jpg", b"x" * 80, max_bytes=40)
    assert not ok
    assert "40 bytes" in msg
    assert "20 MB" not in msg


def test_validate_upload_reports_actual_mebibyte_limit():
    limit = 2 * 1024 * 1024
    ok, msg = validate_upload("photo.jpg", b"x" * (limit + 1), max_bytes=limit)
    assert not ok
    assert "2 MB" in msg
    assert "20 MB" not in msg


def test_uncertainty_mc_dropout_divides_logits_by_temperature(monkeypatch):
    from src.core import grading_ops

    seen = []

    class _Model(torch.nn.Module):
        def forward(self, image, clinical):
            return torch.tensor([[4.0, 2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    reg = MagicMock()
    reg.device = "cpu"
    reg.temperature = 4.0
    reg.get.return_value = _Model()
    monkeypatch.setattr(grading_ops, "get_registry", lambda: reg)
    monkeypatch.setattr(
        grading_ops,
        "preprocess_fundus_tensor",
        lambda _img: torch.zeros((1, 3, 8, 8)),
    )
    original = torch.softmax

    def _spy(logits, dim=-1):
        seen.append(logits.detach().cpu().numpy().copy())
        return original(logits, dim=dim)

    monkeypatch.setattr(grading_ops.torch, "softmax", _spy)
    result = grading_ops.uncertainty_mc_dropout(
        np.zeros((64, 64, 3), dtype=np.uint8),
        np.zeros((8,), dtype=np.float32),
        num_samples=1,
    )
    assert result["available"] is True
    assert result["temperature"] == 4.0
    assert seen
    np.testing.assert_allclose(seen[0], np.array([[1.0, 0.5, 0.0, 0.0, 0.0]]))


def _load_locked_eval():
    cwd = os.getcwd()
    path = Path(__file__).resolve().parents[1] / "scripts" / "tools" / "run_locked_evaluation.py"
    spec = importlib.util.spec_from_file_location("run_locked_evaluation_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    os.chdir(cwd)
    return module


def test_locked_evaluation_checkpoint_uses_registry_path():
    module = _load_locked_eval()

    class _Reg:
        grading_checkpoint = module.PROJECT_ROOT / "models" / "grading_fusion_weighted.pth"

    assert module._metadata_checkpoint(_Reg()) == "models/grading_fusion_weighted.pth"

    class _Missing:
        grading_checkpoint = None

    assert module._metadata_checkpoint(_Missing()) == "models/grading_fusion.pth"

    class _Outside:
        grading_checkpoint = Path("C:/outside/custom.pth")

    label = module._metadata_checkpoint(_Outside())
    assert label.endswith("custom.pth")
    assert not label.startswith("models/grading_fusion.pth")


def test_history_count_matches_returned_items(client, monkeypatch):
    import backend.main as main_mod

    monkeypatch.setattr(
        main_mod.db,
        "list_screenings",
        lambda limit=50, search=None: [{"screening_id": "a"}, {"screening_id": "b"}],
    )
    res = client.get("/api/history?limit=50")
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 2
    assert len(body["items"]) == 2


def test_history_count_is_zero_when_empty(client, monkeypatch):
    import backend.main as main_mod

    monkeypatch.setattr(main_mod.db, "list_screenings", lambda limit=50, search=None: [])
    res = client.get("/api/history?limit=200")
    assert res.status_code == 200
    assert res.json()["count"] == 0


def test_screening_reads_open_without_api_key(client, monkeypatch):
    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)
    assert client.get("/api/screenings").status_code == 200
    assert client.get("/api/screenings/missing-id").status_code == 404
    assert client.get("/api/screenings/missing-id/report").status_code == 404
    assert client.get("/api/artifacts/missing-id/fundus.jpg").status_code == 404


def test_screening_reads_require_api_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("RETINASCAN_API_KEY", "secret-key")
    protected = [
        "/api/screenings",
        "/api/screenings/missing-id",
        "/api/screenings/missing-id/report",
        "/api/artifacts/missing-id/fundus.jpg",
    ]
    for path in protected:
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-API-Key": "wrong"}).status_code == 401

    assert client.get("/api/screenings", headers={"X-API-Key": "secret-key"}).status_code == 200
    assert client.get("/api/screenings/missing-id", headers={"X-API-Key": "secret-key"}).status_code == 404
    assert (
        client.get("/api/screenings/missing-id/report", headers={"X-API-Key": "secret-key"}).status_code
        == 404
    )
    assert (
        client.get("/api/artifacts/missing-id/fundus.jpg", headers={"X-API-Key": "secret-key"}).status_code
        == 404
    )


def test_screen_rejects_content_length_over_max_before_accepting(client, monkeypatch):
    import backend.main as main_mod

    uploads = dict(main_mod.CONFIG.get("uploads") or {})
    uploads["max_bytes"] = 64
    monkeypatch.setitem(main_mod.CONFIG, "uploads", uploads)
    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)
    monkeypatch.setattr(main_mod._screen_rate_limiter, "allow", lambda _ip: True)

    res = client.post(
        "/api/screen",
        files={"file": ("x.png", b"x" * 200, "image/png")},
        data={"patient_id": "len-test"},
    )
    assert res.status_code == 413
    assert "64" in res.json()["detail"]


def test_screen_small_body_is_not_rejected_for_content_length(client, monkeypatch):
    import backend.main as main_mod

    monkeypatch.delenv("RETINASCAN_API_KEY", raising=False)
    monkeypatch.setattr(main_mod._screen_rate_limiter, "allow", lambda _ip: True)
    res = client.post(
        "/api/screen",
        files={"file": ("x.png", b"\x89PNG\r\n\x1a\nnot-really", "image/png")},
        data={"patient_id": "small-test"},
    )
    assert res.status_code != 413
    assert res.status_code != 401
