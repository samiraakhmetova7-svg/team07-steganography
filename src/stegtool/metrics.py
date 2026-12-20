"""Image-quality metrics used to show that embedding is imperceptible."""
from __future__ import annotations

import math

import numpy as np


def mse(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = mse(a, b)
    return math.inf if m == 0 else 10.0 * math.log10(255.0 ** 2 / m)


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def changed_fraction(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a != b))


def lsb_plane_image(arr: np.ndarray) -> np.ndarray:
    """Visual attack: show the LSB plane as black/white (Westfeld & Pfitzmann)."""
    return ((arr & 1) * 255).astype(np.uint8)


def diff_image(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Differences made visible: any changed sample becomes white."""
    return (a != b).astype(np.uint8) * 255
