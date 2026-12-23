"""Tests for PHI crypto and screening rate limiting."""
from __future__ import annotations

import gc
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from backend.main import _SlidingWindowRateLimiter
from src.db.screening_db import ScreeningDB
from src.privacy.phi_crypto import (
    decrypt_field,
    encrypt_field,
    encryption_active,
    reset_phi_crypto_state,
)


@pytest.fixture
def phi_key(monkeypatch):
    key = Fernet.generate_key().decode("ascii")
    monkeypatch.setenv("RETINASCAN_PHI_KEY", key)
    reset_phi_crypto_state()
    yield key
    monkeypatch.delenv("RETINASCAN_PHI_KEY", raising=False)
    reset_phi_crypto_state()


def test_encrypt_decrypt_roundtrip(phi_key):
    assert encryption_active()
    plain = "Jane Doe"
    enc = encrypt_field(plain)
    assert enc != plain
    assert enc.startswith("$$phi$$")
    assert decrypt_field(enc) == plain


def test_plaintext_passthrough_without_key(monkeypatch):
    monkeypatch.delenv("RETINASCAN_PHI_KEY", raising=False)
    reset_phi_crypto_state()
    assert not encryption_active()
    value = "No encryption"
    assert encrypt_field(value) == value
    assert decrypt_field(value) == value


def test_screening_db_encrypts_at_rest(phi_key, tmp_path):
    db_path = tmp_path / "test.db"
    db = ScreeningDB(db_path=db_path)
    result = {
        "screening_id": "RS-TEST-PHI-1",
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "patient": {
            "patient_id": "PID-99",
            "patient_name": "Secret Patient",
            "clinical_notes": "Type 2 DM, 10 years",
        },
        "summary": {"grade": 0, "grade_name": "No DR"},
    }
    db.save_screening(result, result_for_storage={"patient": result["patient"], "summary": result["summary"]})

    import sqlite3

    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute(
            "SELECT patient_name, clinical_notes FROM screenings WHERE screening_id = ?",
            ("RS-TEST-PHI-1",),
        ).fetchone()
    assert row[0].startswith("$$phi$$")
    assert row[1].startswith("$$phi$$")

    loaded = db.get_screening("RS-TEST-PHI-1")
    assert loaded is not None
    assert loaded["patient_name"] == "Secret Patient"
    assert loaded["clinical_notes"] == "Type 2 DM, 10 years"
    assert loaded["result"]["patient"]["patient_name"] == "Secret Patient"
    del db
    gc.collect()


def test_sliding_window_rate_limiter_blocks_excess():
    limiter = _SlidingWindowRateLimiter(max_requests=3, window_seconds=60.0)
    for _ in range(3):
        assert limiter.allow("127.0.0.1")
    assert not limiter.allow("127.0.0.1")
    assert limiter.allow("127.0.0.2")


def test_rate_limit_dependency_returns_429(client, monkeypatch):
    import backend.main as main_mod

    monkeypatch.setattr(main_mod, "_screen_rate_limiter", _SlidingWindowRateLimiter(1, window_seconds=300.0))

    tiny_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
        b"\x01\x01\x01\x00\x18\xdd\x8d\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    files = {"file": ("x.png", tiny_png, "image/png")}
    data = {"patient_id": "rate-test"}

    r1 = client.post("/api/screen", files=files, data=data)
    r2 = client.post("/api/screen", files=files, data=data)
    # First may fail pipeline validation; second should still count for rate limit if first hit endpoint
    if r1.status_code != 429:
        assert r2.status_code == 429
    else:
        assert r2.status_code == 429