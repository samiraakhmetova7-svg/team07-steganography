"""Cover-image corpus for the experiments (public / bundled data only).

Sources are the sample images that ship INSIDE the scikit-image wheel; every one
is released as public domain / CC0 (licence text read from the skimage.data
docstrings, see docs/DATASET.md).  Nothing is downloaded and no personal data
is used.

CALIBRATION / TEST list the sources of the first (abandoned) fixed split, which
gave an unrepresentative threshold.  The final evaluation pools all 13 sources and
uses leave-one-source-out (LOSO) calibration: the threshold for each held-out
source is chosen on the other 12, so crops of one photograph never leak between
calibration and test.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

warnings.filterwarnings("ignore")
import skimage.data as skd  # noqa: E402

CALIBRATION = ["astronaut", "camera", "coffee", "rocket", "brick", "retina", "cell"]
TEST = ["chelsea", "coins", "grass", "gravel", "immunohistochemistry", "hubble_deep_field"]
CROP = 256
CROPS_PER_SOURCE = 20
SEED = 20261220


@dataclass
class Cover:
    cid: str
    source: str
    array: np.ndarray

    @property
    def kind(self) -> str:
        return "gray" if self.array.ndim == 2 else "rgb"


def load_source(name: str) -> np.ndarray:
    img = getattr(skd, name)()
    if img.dtype != np.uint8:
        raise ValueError(f"{name}: expected uint8")
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    return np.ascontiguousarray(img)


def make_covers(sources: list[str], crops: int = CROPS_PER_SOURCE, size: int = CROP,
                seed: int = SEED) -> list[Cover]:
    rng = np.random.default_rng(seed)
    out: list[Cover] = []
    for name in sources:
        img = load_source(name)
        h, w = img.shape[:2]
        for i in range(crops):
            y = int(rng.integers(0, h - size + 1))
            x = int(rng.integers(0, w - size + 1))
            out.append(Cover(f"{name}-{i:02d}", name, np.ascontiguousarray(img[y:y + size, x:x + size])))
    return out
