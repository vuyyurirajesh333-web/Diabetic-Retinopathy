"""Optional Fernet encryption for sensitive patient fields at rest."""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any, Dict, Optional

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger(__name__)

_ENV_KEY = "RETINASCAN_PHI_KEY"
_ENCRYPTED_PREFIX = "$$phi$$"
_warned_plaintext = False


def _encrypt_phi_enabled_in_config() -> bool:
    try:
        from src.core.runtime_config import load_config

        sec = load_config().get("security") or {}
        return bool(sec.get("encrypt_phi", True))
    except Exception:
        return True


@lru_cache(maxsize=1)
def _fernet() -> Optional[Fernet]:
    raw = (os.environ.get(_ENV_KEY) or "").strip()
    if not raw:
        return None
    try:
        return Fernet(raw.encode("ascii"))
    except (ValueError, TypeError) as e:
        logger.error("Invalid %s: %s — PHI encryption disabled.", _ENV_KEY, e)
        return None


def encryption_active() -> bool:
    """True when config allows encryption and a valid Fernet key is set."""
    if not _encrypt_phi_enabled_in_config():
        return False
    return _fernet() is not None


def warn_if_plaintext_storage() -> None:
    """Log once at startup when no PHI key is configured."""
    global _warned_plaintext
    if _warned_plaintext:
        return
    _warned_plaintext = True
    if encryption_active():
        logger.info("PHI encryption enabled for patient_name and clinical_notes.")
        return
    if not _encrypt_phi_enabled_in_config():
        logger.warning(
            "configs/config.yaml has security.encrypt_phi=false; "
            "patient_name and clinical_notes are stored in plaintext."
        )
        return
    logger.warning(
        "%s is not set — patient_name and clinical_notes are stored in plaintext. "
        "Generate a key: python scripts/tools/generate_phi_key.py",
        _ENV_KEY,
    )


def encrypt_field(value: Optional[str]) -> Optional[str]:
    if value is None or value == "":
        return value
    f = _fernet()
    if f is None or not _encrypt_phi_enabled_in_config():
        return value
    token = f.encrypt(value.encode("utf-8")).decode("ascii")
    return f"{_ENCRYPTED_PREFIX}{token}"


def decrypt_field(value: Optional[str]) -> Optional[str]:
    if value is None or value == "":
        return value
    if not value.startswith(_ENCRYPTED_PREFIX):
        return value
    f = _fernet()
    if f is None:
        logger.warning("Encrypted PHI in database but %s is not set; returning ciphertext.", _ENV_KEY)
        return value
    token = value[len(_ENCRYPTED_PREFIX) :].encode("ascii")
    try:
        return f.decrypt(token).decode("utf-8")
    except InvalidToken:
        logger.error("Could not decrypt PHI field (wrong key or corrupt data).")
        return None


def encrypt_patient_dict(patient: Dict[str, Any]) -> Dict[str, Any]:
    if not patient:
        return patient
    out = dict(patient)
    if "patient_name" in out:
        out["patient_name"] = encrypt_field(out.get("patient_name"))
    if "clinical_notes" in out:
        out["clinical_notes"] = encrypt_field(out.get("clinical_notes"))
    return out


def decrypt_patient_dict(patient: Dict[str, Any]) -> Dict[str, Any]:
    if not patient:
        return patient
    out = dict(patient)
    if "patient_name" in out:
        out["patient_name"] = decrypt_field(out.get("patient_name"))
    if "clinical_notes" in out:
        out["clinical_notes"] = decrypt_field(out.get("clinical_notes"))
    return out


def encrypt_result_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Encrypt nested patient fields inside a stripped result dict."""
    if not payload or not encryption_active():
        return payload
    out = dict(payload)
    if isinstance(out.get("patient"), dict):
        out["patient"] = encrypt_patient_dict(out["patient"])
    return out


def decrypt_result_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not payload:
        return payload
    out = dict(payload)
    if isinstance(out.get("patient"), dict):
        out["patient"] = decrypt_patient_dict(out["patient"])
    return out


def reset_phi_crypto_state() -> None:
    """Clear cached Fernet instance (for tests)."""
    _fernet.cache_clear()
    global _warned_plaintext
    _warned_plaintext = False