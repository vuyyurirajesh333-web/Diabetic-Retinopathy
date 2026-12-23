"""Shared image utilities for screening."""
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import AbstractSet, Optional, Tuple


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _format_byte_limit(max_bytes: int) -> str:
    """Human label derived from the configured limit (not a fixed 20 MB string)."""
    if max_bytes % (1024 * 1024) == 0:
        return f"{max_bytes // (1024 * 1024)} MB"
    if max_bytes >= 1024 and max_bytes % 1024 == 0:
        return f"{max_bytes // 1024} KB"
    return f"{max_bytes} bytes"


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {path}")
    return img


def resize_image(img: np.ndarray, max_width: int = 1000) -> np.ndarray:
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def resize_for_clinical(img_bgr: np.ndarray, max_width: int = 512) -> np.ndarray:
    """Match training clinical-feature extraction (aspect-preserving max width)."""
    return resize_image(img_bgr, max_width=max_width)


def validate_upload(
    filename: str,
    data: bytes,
    max_bytes: int = 20 * 1024 * 1024,
    allowed_extensions: Optional[AbstractSet[str]] = None,
    min_resolution: int = 64,
) -> Tuple[bool, str]:
    if not filename:
        return False, "No filename provided."
    ext = Path(filename).suffix.lower()
    allowed = allowed_extensions if allowed_extensions is not None else ALLOWED_EXTENSIONS
    if ext not in allowed:
        return False, f"Unsupported format '{ext}'. Use JPG, JPEG, or PNG."
    if not data:
        return False, "Empty file."
    if len(data) > max_bytes:
        return False, f"File exceeds {_format_byte_limit(max_bytes)} limit."
    # Magic-byte check
    if ext in {".jpg", ".jpeg"} and not (data[:3] == b"\xff\xd8\xff"):
        # Some valid JPEGs still; try decode later
        pass
    if ext == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False, "File extension is PNG but content is not a valid PNG."
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return False, "This file could not be opened as a picture. Choose a JPG or PNG photo."
    h, w = img.shape[:2]
    if h < min_resolution or w < min_resolution:
        return False, (
            f"Image resolution is too low for screening (minimum {min_resolution}×{min_resolution})."
        )
    return True, "OK"


def decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes.")
    return img


def assess_fundus_plausibility(img_bgr: np.ndarray) -> Tuple[bool, str, float]:
    """
    Heuristic gate for obviously non-fundus / unusable images.
    Returns (is_plausible, reason, soft_score_0_100).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    h, w = gray.shape

    if mean < 5:
        return False, "Image appears blank or nearly black.", 0.0
    if mean > 250:
        return False, "Image appears blank or overexposed.", 5.0
    if std < 5:
        return False, "Image has almost no contrast.", 10.0

    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = float(np.mean(edges > 0))
    # Dense edge fields are typical of noise / non-fundus textures
    if edge_ratio > 0.25 and std > 40:
        return False, "Image resembles noise rather than a fundus photograph.", 15.0

    # Fundus photos usually have a dark field border around the circular FOV
    border = max(8, min(h, w) // 25)
    border_mask = np.zeros_like(gray, dtype=bool)
    border_mask[:border, :] = True
    border_mask[-border:, :] = True
    border_mask[:, :border] = True
    border_mask[:, -border:] = True
    dark_border_ratio = float(np.mean(gray[border_mask] < 40))
    if dark_border_ratio < 0.08 and edge_ratio > 0.08:
        return False, "Image lacks typical fundus field-of-view characteristics.", 20.0

    aspect = max(h, w) / max(min(h, w), 1)
    if aspect > 4.0:
        return False, "Unusual image aspect ratio for fundus photography.", 20.0

    return True, "Image passes basic fundus plausibility checks.", min(100.0, 40.0 + std)