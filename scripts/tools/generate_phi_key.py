#!/usr/bin/env python3
"""Generate a Fernet key for RETINASCAN_PHI_KEY (PHI field encryption at rest)."""
from __future__ import annotations

from cryptography.fernet import Fernet


def main() -> None:
    key = Fernet.generate_key().decode("ascii")
    print("Add this to your environment or .env file:\n")
    print(f"RETINASCAN_PHI_KEY={key}\n")
    print("Notes:")
    print("  - Keep this key secret; loss of the key means encrypted PHI cannot be recovered.")
    print("  - With the key set, patient_name and clinical_notes are encrypted in SQLite.")
    print("  - patient_id stays plaintext for search.")
    print("  - Without the key, the local demo stores those fields in plaintext (one-time warning at startup).")
    print("  - configs/config.yaml: security.encrypt_phi: true enables encryption when the key is present.")


if __name__ == "__main__":
    main()