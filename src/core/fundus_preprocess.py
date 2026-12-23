"""One preprocessing step shared by training, evaluation and the website.

Every model in the project sees the same thing: the round retina is found, the
black border is cut away, the result is padded to a square and resized. Keeping
this in one place removes the usual cause of a train/inference mismatch.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class SquareCrop:
    """Where the square canvas sits in the source image (source pixels)."""

    x0: int
    y0: int
    side: int


def find_retina_crop(img_bgr: np.ndarray) -> SquareCrop:
    """Square around the visible retina. Falls back to the whole image."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bright = cv2.GaussianBlur(small.max(axis=2), (0, 0), 2)
    # Threshold relative to the picture so dim photographs still work.
    thr = max(10.0, 0.12 * float(np.percentile(bright, 95)))
    mask = (bright > thr).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, bw, bh = 0, 0, small.shape[1], small.shape[0]
    if count > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[best, cv2.CC_STAT_AREA] > 0.15 * mask.size:
            x, y, bw, bh = (int(v) for v in stats[best, :4])
    x, y, bw, bh = x / scale, y / scale, bw / scale, bh / scale
    side = int(round(max(bw, bh)))
    return SquareCrop(int(round(x + bw / 2 - side / 2)), int(round(y + bh / 2 - side / 2)), side)


def apply_crop(img: np.ndarray, crop: SquareCrop, size: int, nearest: bool = False) -> np.ndarray:
    """Cut the square (padding with zeros outside the image) and resize it."""
    h, w = img.shape[:2]
    x1, y1 = crop.x0 + crop.side, crop.y0 + crop.side
    pad = (max(0, -crop.y0), max(0, y1 - h), max(0, -crop.x0), max(0, x1 - w))
    if any(pad):
        img = cv2.copyMakeBorder(img, *pad, cv2.BORDER_CONSTANT, value=0)
    y0, x0 = crop.y0 + pad[0], crop.x0 + pad[2]
    out = img[y0 : y0 + crop.side, x0 : x0 + crop.side]
    if nearest:
        interp = cv2.INTER_NEAREST
    else:
        interp = cv2.INTER_AREA if crop.side > size else cv2.INTER_LINEAR
    return cv2.resize(out, (size, size), interpolation=interp)


def square_retina(img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, SquareCrop]:
    crop = find_retina_crop(img_bgr)
    return apply_crop(img_bgr, crop, size), crop


def retina_mask(square_bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of retina pixels on a square canvas."""
    bright = cv2.GaussianBlur(square_bgr.max(axis=2), (0, 0), 3)
    thr = max(10.0, 0.12 * float(np.percentile(bright, 95)))
    return bright > thr


def to_model_input(square_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 square -> normalised RGB float32 CHW."""
    rgb = square_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
