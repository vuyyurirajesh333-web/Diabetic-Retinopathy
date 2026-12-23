"""Shared pytest fixtures — mock model registry so API tests stay lightweight."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_mock_registry = MagicMock()
_mock_registry.device = "cpu"
_mock_registry.summary.return_value = {
    "grading": "missing: dr_grader",
}
_mock_registry.model_version = "test-model"

_registry_patcher = patch("src.core.model_registry.get_registry", return_value=_mock_registry)
_registry_patcher.start()

from backend.main import app  # noqa: E402


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc
