"""Make realistic bad photographs from good ones, with a known severity."""
from __future__ import annotations

import random

import cv2
import numpy as np

KINDS = ("blur", "motion", "dark", "bright", "haze", "shadow", "cut")


def degrade(img, kind=None, strength=None):
    """strength 0..1. From about 0.5 up, small lesions can no longer be seen."""
    kind = kind or random.choice(KINDS)
    s = random.random() if strength is None else strength
    n = img.shape[0]
    x = img.astype(np.float32)
    yy, xx = np.mgrid[:n, :n].astype(np.float32) / n
    if kind == "blur":
        x = cv2.GaussianBlur(x, (0, 0), 0.3 + s * 0.016 * n)
    elif kind == "motion":
        k = max(3, int(s * 0.09 * n)) | 1
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, rot, (k, k))
        x = cv2.filter2D(x, -1, ker / max(ker.sum(), 1e-6))
    elif kind == "dark":
        x = x * (1 - 0.92 * s) + np.random.normal(0, 4 * s, x.shape)
    elif kind == "bright":
        x = x * (1 + 4.5 * s)
    elif kind == "haze":
        a = 0.9 * s
        retina = (img.max(2, keepdims=True) > 15).astype(np.float32)
        x = x * (1 - a) + retina * a * np.array([120, 150, 170], np.float32)
    elif kind == "shadow":
        t = random.uniform(0, 2 * np.pi)
        d = (xx - 0.5) * np.cos(t) + (yy - 0.5) * np.sin(t)
        edge = 0.5 - 1.0 * s
        x = x * (1 - 0.97 / (1 + np.exp(-(d - edge) * 25)))[..., None]
    elif kind == "cut":
        t = random.uniform(0, 2 * np.pi)
        d = (xx - 0.5) * np.cos(t) + (yy - 0.5) * np.sin(t)
        x[d > 0.5 - 1.0 * s] = 0
    return np.clip(x, 0, 255).astype(np.uint8), kind, s
