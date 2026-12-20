"""stegtool - LSB steganography with authenticated encryption, plus a steganalysis detector.

Defensive / educational project (Foundations of Cybersecurity, topic 7).
Use it only on images you own or are authorised to analyse.
"""
from .crypto import KdfParams
from .errors import CapacityError, ExtractionError, InvalidImageError, StegToolError
from .lsb import SCATTER, SEQUENTIAL, capacity_bytes, embed, extract
from .steganalysis import DEFAULT_THRESHOLDS, Thresholds, analyze

__version__ = "1.0.0"

__all__ = [
    "KdfParams", "StegToolError", "CapacityError", "ExtractionError", "InvalidImageError",
    "SEQUENTIAL", "SCATTER", "capacity_bytes", "embed", "extract",
    "analyze", "Thresholds", "DEFAULT_THRESHOLDS", "__version__",
]
