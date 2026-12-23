"""Shared training helpers."""
from __future__ import annotations

import copy
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(_):
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


class Ema:
    def __init__(self, model, decay=0.995):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for a, b in zip(self.model.state_dict().values(), model.state_dict().values()):
            if a.dtype.is_floating_point:
                a.lerp_(b, 1 - d)
            else:
                a.copy_(b)


def cosine(optimizer, total, warm):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))
    )


def random_affine(img, size, masks=(), rotate=180, scale=(0.85, 1.15), shift=0.05, flip=True, center=None):
    """Flip, rotate, zoom and shift an image and its masks. Returns the 2x3 matrix."""
    h, w = img.shape[:2]
    cx, cy = center if center is not None else (w / 2, h / 2)
    base = size / w if center is None else 1.0
    m = cv2.getRotationMatrix2D((cx, cy), random.uniform(-rotate, rotate), base * random.uniform(*scale))
    m[0, 2] += size / 2 - cx + random.uniform(-shift, shift) * size
    m[1, 2] += size / 2 - cy + random.uniform(-shift, shift) * size
    if flip and random.random() < 0.5:
        m = np.array([[-1, 0, size - 1], [0, 1, 0]], float) @ np.vstack([m, [0, 0, 1]])
    out = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR)
    outs = [cv2.warpAffine(k, m, (size, size), flags=cv2.INTER_LINEAR) for k in masks]
    return out, outs, m


def color_jitter(img, strength=0.2):
    """Colour, brightness, contrast and gamma as one lookup table per channel."""
    base = np.arange(256, dtype=np.float32)
    bright = random.uniform(1 - strength, 1 + strength)
    contrast = random.uniform(1 - strength, 1 + strength)
    gamma = random.uniform(0.85, 1.2)
    lut = np.empty((1, 256, 3), np.uint8)
    for c in range(3):
        v = base * bright * random.uniform(1 - strength / 2, 1 + strength / 2)
        v = (v - 70) * contrast + 70
        lut[0, :, c] = 255 * np.power(np.clip(v, 0, 255) / 255, gamma)
    out = cv2.LUT(img, lut)
    if random.random() < 0.15:
        out = cv2.GaussianBlur(out, (0, 0), random.uniform(0.4, 1.3))
    return out


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(img_bgr):
    """uint8 RGB tensor; normalise() finishes the job on the GPU."""
    return torch.from_numpy(img_bgr[:, :, ::-1].transpose(2, 0, 1).copy())


def normalise(batch):
    batch = batch.to(DEVICE, non_blocking=True).float() / 255
    return (batch - _MEAN.to(DEVICE)) / _STD.to(DEVICE)


def wait_for_power(minimum=25):
    """Pause between epochs while a laptop is unplugged and low on battery."""
    import time

    try:
        import psutil
    except ImportError:
        return
    while True:
        b = None if os.environ.get("DR_IGNORE_BATTERY") else psutil.sensors_battery()
        if b is None or b.power_plugged or b.percent >= minimum:
            return
        print(f"Paused: battery at {b.percent:.0f}%. Plug the laptop in to continue.", flush=True)
        time.sleep(60)
