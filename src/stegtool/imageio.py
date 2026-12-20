"""Safe image loading and saving (Pillow wrapper).

Security notes:
* the pixel count is checked BEFORE decoding (decompression-bomb guard);
* only 8-bit L / RGB / RGBA are used as they are; other modes are converted;
* output is always PNG (lossless) - JPEG would destroy the hidden bits;
* existing files are never overwritten unless the caller says so.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .errors import InvalidImageError, StegToolError

MAX_PIXELS = 12_000_000          # about 4000 x 3000
LOSSLESS_FORMATS = {"PNG", "BMP", "TIFF"}
SCAN_EXTENSIONS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}


@dataclass
class LoadedImage:
    array: np.ndarray                  # H x W or H x W x C, uint8
    fmt: str                           # original file format, e.g. "PNG"
    warnings: list[str] = field(default_factory=list)

    @property
    def channels(self) -> int:
        return 1 if self.array.ndim == 2 else self.array.shape[2]


def load_image(path: str | os.PathLike) -> LoadedImage:
    p = Path(path)
    if not p.is_file():
        raise InvalidImageError(f"File not found: {p.name}")
    warnings: list[str] = []
    try:
        with Image.open(p) as img:
            fmt = (img.format or "").upper()
            w, h = img.size
            if w * h > MAX_PIXELS:
                raise InvalidImageError(
                    f"Image too large ({w}x{h}); the limit is {MAX_PIXELS:,} pixels."
                )
            if w < 8 or h < 8:
                raise InvalidImageError("Image too small (minimum 8x8 pixels).")
            if fmt not in LOSSLESS_FORMATS:
                warnings.append(
                    f"{fmt or 'unknown'} is a lossy or unsupported cover format; "
                    "the result is saved as PNG. JPEG-derived covers are poor covers."
                )
            mode = img.mode
            if mode not in ("L", "RGB", "RGBA"):
                warnings.append(f"Mode {mode} converted to RGB.")
                img = img.convert("RGB")
            img.load()
            arr = np.array(img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"Cannot read image: {p.name}") from exc
    return LoadedImage(arr, fmt, warnings)


def save_png(array: np.ndarray, path: str | os.PathLike, overwrite: bool = False) -> None:
    p = Path(path)
    if p.exists() and not overwrite:
        raise StegToolError(f"Refusing to overwrite existing file: {p.name} (use --force).")
    if array.dtype != np.uint8:
        raise StegToolError("Internal error: array must be uint8.")
    mode = {2: "L", 3: "RGB" if array.shape[-1] == 3 else "RGBA"}[array.ndim]
    Image.fromarray(array, mode=mode).save(p, format="PNG")  # lossless, no optimize
