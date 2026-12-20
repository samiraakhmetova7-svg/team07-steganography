"""Shared fixtures for the tests (deterministic, public-domain sample images)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from stegtool.crypto import KdfParams

# Two public-domain sample images (scikit-image's "coffee" and "camera", see docs/DATASET.md),
# stored as PNG so that the tests do not need scikit-image (it has no wheel for new Python versions).
DATA = Path(__file__).parent / "data"
_COFFEE = np.asarray(Image.open(DATA / "coffee.png").convert("RGB"))
_CAMERA = np.asarray(Image.open(DATA / "camera.png").convert("L"))

FAST = KdfParams.fast_for_tests()
PW = "unit-test-password"


def natural_rgb(size: int = 256, y: int = 40, x: int = 100) -> np.ndarray:
    return np.ascontiguousarray(_COFFEE[y:y + size, x:x + size])


def natural_gray(size: int = 256, y: int = 100, x: int = 100) -> np.ndarray:
    return np.ascontiguousarray(_CAMERA[y:y + size, x:x + size])


def natural_rgba(size: int = 128) -> np.ndarray:
    rgb = natural_rgb(size)
    alpha = np.full((size, size, 1), 255, dtype=np.uint8)
    return np.concatenate([rgb, alpha], axis=2)


def worok_style_embed(rgba: np.ndarray, payload: bytes) -> np.ndarray:
    """Test helper: LSB-embed random bytes into ALL four RGBA channels, 1 bit each.

    Mimics the *pattern* reported for the Worok campaign (one pixel carries one
    nibble in A,R,G,B).  The payload used in tests is random bytes, nothing else.
    """
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    flat = rgba.reshape(-1).copy()
    flat[: bits.size] = (flat[: bits.size] & 0xFE) | bits
    return flat.reshape(rgba.shape)
