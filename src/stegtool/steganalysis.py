"""Steganalysis: detect LSB-replacement embedding.

Two classic statistical attacks are implemented from scratch:

1. Chi-square attack on Pairs of Values (Westfeld & Pfitzmann, 1999).
   LSB replacement with random bits makes the counts of the two values of each
   pair (2k, 2k+1) converge to equal. The test compares the observed count of
   the even value with the mean of the pair; a HIGH p-value means "looks like
   the pairs were equalised", i.e. possible embedding.
   * global     : the whole image (good for near-full embedding);
   * progressive: growing prefixes of the sample stream (good for SEQUENTIAL
                  embedding of any size larger than the first window).

2. RS analysis (Fridrich, Goljan & Du, 2001).
   Compares how a flipping function changes the smoothness of small pixel
   groups; solves a quadratic for the estimated message length p (fraction of
   samples carrying payload). Works for randomly scattered embedding too.

The thresholds in DEFAULT_THRESHOLDS were calibrated on the calibration split
of the experiment corpus (see results/ and report section 5.9).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
from scipy.stats import chi2

MIN_SAMPLES = 4096
MIN_EXPECTED = 5.0
FIRST_WINDOW = 32768   # smaller windows have no power: clean images look 'equalised' too


@dataclass(frozen=True)
class Thresholds:
    """Decision thresholds.

    rs_p  : flag when the (effective) RS message-length estimate is >= rs_p.
    chi_p : flag when the best prefix chi-square p-value is >= chi_p.  None (the
            default) means "report the chi-square result but do not use it for the
            verdict": leave-one-source-out tests showed that no chi_p keeps the
            false-positive rate below 5% on covers whose value pairs are already
            balanced (report section 5.9).
    """
    rs_p: float = 0.10
    chi_p: float | None = None


DEFAULT_THRESHOLDS = Thresholds()
RS_BLOWUP = -1.0


def rs_effective(p_hat: float) -> float:
    """Near-full embedding makes the RS quadratic ill-conditioned: the estimate
    explodes and usually changes sign.  Clean covers never get below about -0.6,
    so an estimate <= -1 is itself evidence of (almost) full embedding."""
    return -p_hat if p_hat <= RS_BLOWUP else p_hat


@dataclass
class ChiResult:
    stat: float
    df: int
    p_value: float
    z: float          # (stat - df) / sqrt(2 df): monotone, never underflows
    n: int            # number of samples used


def chi_square_pov(samples: np.ndarray) -> ChiResult:
    """Chi-square test on pairs of values for a 1-D uint8 sample stream."""
    h = np.bincount(samples, minlength=256).astype(np.float64)
    even, odd = h[0::2], h[1::2]
    expected = (even + odd) / 2.0
    use = expected >= MIN_EXPECTED
    k = int(use.sum())
    if k < 2:
        return ChiResult(float("nan"), 0, float("nan"), float("nan"), int(samples.size))
    stat = float((((even - expected) ** 2) / np.where(use, expected, 1.0))[use].sum())
    df = k - 1
    p = float(chi2.sf(stat, df))
    z = (stat - df) / np.sqrt(2.0 * df)
    return ChiResult(stat, df, p, float(z), int(samples.size))


def chi_step_score(prog: list["ChiResult"]) -> float:
    """Largest DROP of the chi-square p-value between two prefix windows.

    A message embedded sequentially equalises the pairs only in the prefix that
    carries data, so p is high for short windows and falls for longer ones
    (Westfeld & Pfitzmann).  A clean image whose pairs are already balanced has a
    flat p curve and scores about zero, which removes most false positives of the
    plain 'p is high' rule.
    """
    ps = [r.p_value for r in prog if not np.isnan(r.p_value)]
    best = 0.0
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            best = max(best, ps[i] - ps[j])
    return float(best)


def _informative(arr: np.ndarray) -> np.ndarray:
    """Pool channels that carry information (skip e.g. a constant alpha plane)."""
    if arr.ndim == 2:
        return arr.reshape(-1)
    keep = [c for c in range(arr.shape[2]) if np.unique(arr[..., c]).size > 8]
    if not keep:
        keep = list(range(arr.shape[2]))
    return np.ascontiguousarray(arr[..., keep]).reshape(-1)


def window_sizes(n: int) -> list[int]:
    """Prefix lengths 32768, 65536, ... plus the full stream."""
    sizes, w = [], FIRST_WINDOW
    while w < n:
        sizes.append(w)
        w *= 2
    sizes.append(n)
    return sizes


def chi_square_progressive(flat: np.ndarray, sizes: list[int] | None = None) -> list[ChiResult]:
    sizes = sizes or window_sizes(flat.size)
    return [chi_square_pov(flat[:n]) for n in sizes]


# ----------------------------------------------------------------------------
# RS analysis
# ----------------------------------------------------------------------------
_MASK = np.array([0, 1, 1, 0])


def _flip(x: np.ndarray, kind: int) -> np.ndarray:
    if kind == 1:                                   # F1: 0<->1, 2<->3, ...
        return x ^ 1
    return np.clip(((x + 1) ^ 1) - 1, 0, 255)       # F-1: -1<->0, 1<->2, ...


def _smooth(g: np.ndarray) -> np.ndarray:
    return np.abs(np.diff(g, axis=1)).sum(axis=1)


def _rs_counts(groups: np.ndarray) -> tuple[float, float, float, float]:
    base = _smooth(groups)
    out = []
    for sign in (1, -1):
        m = _MASK * sign
        f = groups.copy()
        f[:, m == 1] = _flip(groups[:, m == 1], 1)
        f[:, m == -1] = _flip(groups[:, m == -1], -1)
        s = _smooth(f)
        out += [np.count_nonzero(s > base) / len(base), np.count_nonzero(s < base) / len(base)]
    return out[0], out[1], out[2], out[3]   # R_M, S_M, R_-M, S_-M


def rs_plane(plane: np.ndarray) -> float:
    """Estimated message length p (fraction of samples) for one 2-D uint8 plane."""
    h, w = plane.shape
    n = len(_MASK)
    w2 = (w // n) * n
    groups = plane[:, :w2].astype(np.int16).reshape(-1, n)
    flipped = (groups ^ 1)
    rm, sm, rn, sn = _rs_counts(groups)
    rm1, sm1, rn1, sn1 = _rs_counts(flipped)
    d0, d1 = rm - sm, rm1 - sm1
    dn0, dn1 = rn - sn, rn1 - sn1
    a = 2.0 * (d1 + d0)
    b = dn0 - dn1 - d1 - 3.0 * d0
    c = d0 - dn0
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return 0.0
        x = -c / b
    else:
        disc = b * b - 4.0 * a * c
        if disc < 0:
            x = -b / (2.0 * a)
        else:
            r1 = (-b + np.sqrt(disc)) / (2.0 * a)
            r2 = (-b - np.sqrt(disc)) / (2.0 * a)
            x = r1 if abs(r1) < abs(r2) else r2
    if abs(x - 0.5) < 1e-12:
        return 0.0
    return float(x / (x - 0.5))


def rs_analysis(arr: np.ndarray) -> tuple[float, list[float]]:
    planes = [arr] if arr.ndim == 2 else [arr[..., c] for c in range(arr.shape[2])]
    ps = [rs_plane(pl) for pl in planes if np.unique(pl).size > 8]
    if not ps:
        return 0.0, []
    return float(np.mean(ps)), ps


def alpha_lsb_signature(arr: np.ndarray) -> float:
    """Share of alpha samples that deviate from the dominant value by only the LSB.

    A fully opaque (or constant) alpha plane that suddenly contains the two values
    {2k, 2k+1} is a strong sign of LSB embedding into the alpha channel (a pattern
    reported in the Worok campaign).  Returns the minority share (0 if no signature).
    """
    if arr.ndim != 3 or arr.shape[2] != 4:
        return 0.0
    vals, counts = np.unique(arr[..., 3], return_counts=True)
    if len(vals) == 2 and (vals[0] ^ 1) == vals[1] and vals[0] % 2 == 0:
        return float(counts.min() / counts.sum())
    return 0.0


ALPHA_MIN_SHARE = 0.01


# ----------------------------------------------------------------------------
# Combined verdict
# ----------------------------------------------------------------------------
@dataclass
class Analysis:
    n_samples: int
    chi_global: ChiResult | None
    chi_progressive: list[ChiResult] = field(default_factory=list)
    chi_best_p: float = float("nan")
    chi_best_window: int = 0
    rs_p_hat: float = 0.0
    rs_effective: float = 0.0
    rs_per_channel: list[float] = field(default_factory=list)
    flag_chi: bool = False
    flag_rs: bool = False
    alpha_share: float = 0.0
    flag_alpha: bool = False
    verdict: str = "clean"
    note: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def analyze(arr: np.ndarray, thresholds: Thresholds = DEFAULT_THRESHOLDS) -> Analysis:
    flat = _informative(arr)
    if flat.size < MIN_SAMPLES:
        return Analysis(int(flat.size), None, verdict="insufficient data",
                        note=f"fewer than {MIN_SAMPLES} samples")
    prog = chi_square_progressive(flat)
    valid = [r for r in prog if not np.isnan(r.p_value)]
    best = max(valid, key=lambda r: r.p_value) if valid else None
    rs_hat, per = rs_analysis(arr)
    res = Analysis(
        n_samples=int(flat.size),
        chi_global=prog[-1],
        chi_progressive=prog,
        chi_best_p=best.p_value if best else float("nan"),
        chi_best_window=best.n if best else 0,
        rs_p_hat=rs_hat,
        rs_per_channel=per,
    )
    res.rs_effective = rs_effective(rs_hat)
    res.flag_chi = bool(best and thresholds.chi_p is not None and best.p_value >= thresholds.chi_p)
    res.flag_rs = res.rs_effective >= thresholds.rs_p
    res.alpha_share = alpha_lsb_signature(arr)
    res.flag_alpha = res.alpha_share >= ALPHA_MIN_SHARE
    hits = [name for name, f in (("chi-square", res.flag_chi), ("RS", res.flag_rs),
                                 ("alpha-LSB", res.flag_alpha)) if f]
    if hits:
        res.verdict = "suspicious (" + " + ".join(hits) + ")"
    return res
