"""LSB embedding and extraction (the steganography half of the tool).

Frame stored in the image (1 bit per colour sample, LSB replacement):

    [ header: 37 bytes, always at samples 0..295 ] [ ciphertext + tag ]

* sequential mode: the ciphertext follows the header in reading order;
* scatter mode   : the ciphertext bits go to key-selected positions
                   (a permutation of all remaining samples driven by AES-CTR).

Because the ciphertext of AES-GCM is indistinguishable from random bits, the
embedded bits are random: this is the worst case for the cover (and the
standard model used in steganalysis papers).
"""
from __future__ import annotations

import numpy as np

from . import crypto
from .crypto import HEADER_LEN, TAG_LEN, Header, KdfParams
from .errors import CapacityError, ExtractionError, StegToolError

SEQUENTIAL = "sequential"
SCATTER = "scatter"
MODES = (SEQUENTIAL, SCATTER)
HEADER_BITS = HEADER_LEN * 8


def used_channels(arr: np.ndarray) -> int:
    """RGBA covers keep their alpha channel untouched."""
    if arr.ndim == 2:
        return 1
    return min(arr.shape[2], 3)


def _flat(arr: np.ndarray) -> np.ndarray:
    n = used_channels(arr)
    view = arr if arr.ndim == 2 else arr[..., :n]
    return np.ascontiguousarray(view).reshape(-1).copy()


def _merge(arr: np.ndarray, flat: np.ndarray) -> np.ndarray:
    out = arr.copy()
    n = used_channels(arr)
    if arr.ndim == 2:
        out[:] = flat.reshape(arr.shape)
    else:
        out[..., :n] = flat.reshape(arr.shape[0], arr.shape[1], n)
    return out


def capacity_bytes(arr: np.ndarray) -> int:
    """Maximum plaintext size in bytes (header and 16-byte tag already deducted)."""
    n_samples = arr.shape[0] * arr.shape[1] * used_channels(arr)
    return max(0, (n_samples - HEADER_BITS) // 8 - TAG_LEN)


def _to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def _to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits).tobytes()


def keyed_permutation(n: int, key: bytes) -> np.ndarray:
    """Pseudo-random permutation of range(n) derived from `key`.

    Random 64-bit sort keys come from the AES-256-CTR keystream; argsort with a
    stable algorithm makes the result fully deterministic on every platform
    (unlike numpy's Generator, whose streams may change between versions).
    """
    raw = crypto.keystream(key, 8 * n)
    sort_keys = np.frombuffer(raw, dtype="<u8")
    return np.argsort(sort_keys, kind="stable")


def _body_positions(n_samples: int, n_bits: int, scatter: bool, key: bytes) -> np.ndarray:
    avail = n_samples - HEADER_BITS
    if n_bits > avail:
        raise CapacityError("Message does not fit into the image.")
    if not scatter:
        return np.arange(HEADER_BITS, HEADER_BITS + n_bits)
    return keyed_permutation(avail, key)[:n_bits] + HEADER_BITS


def embed(
    cover: np.ndarray,
    message: bytes,
    password: str,
    *,
    mode: str = SEQUENTIAL,
    kdf: KdfParams | None = None,
) -> np.ndarray:
    """Return a stego image (new array); the cover is not modified."""
    if mode not in MODES:
        raise StegToolError(f"Unknown mode: {mode!r}")
    if cover.dtype != np.uint8 or cover.ndim not in (2, 3):
        raise StegToolError("Cover must be an 8-bit grayscale or colour image.")
    if len(message) == 0:
        raise StegToolError("The message is empty.")
    cap = capacity_bytes(cover)
    if len(message) > cap:
        raise CapacityError(
            f"Message is {len(message)} bytes but this image holds at most {cap} bytes "
            f"in {mode} mode."
        )
    scatter = mode == SCATTER
    kdf = kdf or crypto.DEFAULT_KDF
    header = crypto.new_header(len(message), scatter, kdf)
    keys = crypto.derive_keys(password, header.salt, kdf)
    ciphertext = crypto.encrypt(message, keys, header)

    flat = _flat(cover)
    pos = _body_positions(flat.size, len(ciphertext) * 8, scatter, keys.scatter)
    head_bits = _to_bits(header.pack())
    body_bits = _to_bits(ciphertext)
    flat[:HEADER_BITS] = (flat[:HEADER_BITS] & 0xFE) | head_bits
    flat[pos] = (flat[pos] & 0xFE) | body_bits
    return _merge(cover, flat)


def extract(stego: np.ndarray, password: str) -> bytes:
    """Recover the message or raise ExtractionError (generic message)."""
    if stego.dtype != np.uint8 or stego.ndim not in (2, 3):
        raise ExtractionError("unsupported array")
    flat = _flat(stego)
    if flat.size <= HEADER_BITS:
        raise ExtractionError("image too small")
    header_raw = _to_bytes(flat[:HEADER_BITS] & 1)
    header = Header.unpack(header_raw)               # validates untrusted fields
    n_bits = header.ct_len * 8
    if n_bits > flat.size - HEADER_BITS:
        raise ExtractionError("length exceeds image")
    keys = crypto.derive_keys(password, header.salt, header.kdf)
    pos = _body_positions(flat.size, n_bits, header.scatter, keys.scatter)
    ciphertext = _to_bytes(flat[pos] & 1)
    return crypto.decrypt(ciphertext, keys, header)
