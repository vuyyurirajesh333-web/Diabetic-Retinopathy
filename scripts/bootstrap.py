"""Ensure the repository root is on sys.path when running scripts from subfolders."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def setup_project_root() -> Path:
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    # Training/data scripts use repo-relative paths like data/, models/, outputs/
    if Path.cwd().resolve() != ROOT:
        os.chdir(ROOT)
    return ROOT
