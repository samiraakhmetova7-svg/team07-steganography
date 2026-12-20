"""Cryptographic layer of stegtool.

Design (see report, section 5.7):

    password --Argon2id(salt)--> master key --HKDF-SHA256--> enc_key | scatter_key
    plaintext --AES-256-GCM(enc_key, nonce, AAD=header)--> ciphertext || tag

* Argon2id (RFC 9106) makes password guessing expensive (memory-hard).
* AES-256-GCM (NIST SP 800-38D) gives confidentiality AND integrity: a wrong
  password or a modified image makes decryption fail with an authentication error.
* The 37-byte header (version, flags, KDF cost, salt, nonce, length) is passed as
  AAD, so changing any header field is also detected.
* A fresh random 16-byte salt per message gives a fresh key per message, so the
  random 96-bit nonce can never be reused with the same key.
* enc_key and scatter_key come from one HKDF call with different output
  positions (key separation): the key that selects pixel positions is never the
  key that encrypts the data.

References: RFC 9106, NIST SP 800-38D, OWASP Password Storage Cheat Sheet.
"""
from __future__ import annotations

import os
import struct
import unicodedata
from dataclasses import dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .errors import ExtractionError, StegToolError

FORMAT_VERSION = 1
SALT_LEN = 16
NONCE_LEN = 12
TAG_LEN = 16
FLAG_SCATTER = 0x01
KNOWN_FLAGS = FLAG_SCATTER

# version, flags, t, log2(memory KiB), lanes, salt, nonce, ciphertext length
_HEADER = struct.Struct(">BBBBB16s12sI")
HEADER_LEN = _HEADER.size  # 37 bytes
MAX_CIPHERTEXT_LEN = 64 * 1024 * 1024


@dataclass(frozen=True)
class KdfParams:
    """Argon2id cost parameters (stored in the header so they can change)."""

    t: int = 3          # iterations
    m_log2: int = 16    # memory = 2**m_log2 KiB  (16 -> 64 MiB)
    p: int = 4          # lanes

    @property
    def memory_kib(self) -> int:
        return 1 << self.m_log2

    def validate(self) -> None:
        """Bound every value: a crafted image must not make us allocate GiBs."""
        if not 1 <= self.t <= 10:
            raise ExtractionError("kdf t out of range")
        if not 3 <= self.m_log2 <= 18:  # 8 KiB .. 256 MiB
            raise ExtractionError("kdf memory out of range")
        if not 1 <= self.p <= 16:
            raise ExtractionError("kdf lanes out of range")
        if self.memory_kib < 8 * self.p:
            raise ExtractionError("kdf memory below 8*lanes")

    @staticmethod
    def fast_for_tests() -> "KdfParams":
        """1 MiB, 1 pass: only for unit tests and large experiments."""
        return KdfParams(t=1, m_log2=10, p=1)


DEFAULT_KDF = KdfParams()


@dataclass(frozen=True)
class Header:
    version: int
    flags: int
    kdf: KdfParams
    salt: bytes
    nonce: bytes
    ct_len: int  # ciphertext length including the 16-byte tag

    @property
    def scatter(self) -> bool:
        return bool(self.flags & FLAG_SCATTER)

    def pack(self) -> bytes:
        return _HEADER.pack(
            self.version, self.flags, self.kdf.t, self.kdf.m_log2, self.kdf.p,
            self.salt, self.nonce, self.ct_len,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "Header":
        """Parse and validate an UNTRUSTED header read from an image."""
        if len(raw) != HEADER_LEN:
            raise ExtractionError("short header")
        version, flags, t, m_log2, p, salt, nonce, ct_len = _HEADER.unpack(raw)
        if version != FORMAT_VERSION:
            raise ExtractionError("unknown version")
        if flags & ~KNOWN_FLAGS:
            raise ExtractionError("unknown flags")
        kdf = KdfParams(t=t, m_log2=m_log2, p=p)
        kdf.validate()
        if not TAG_LEN <= ct_len <= MAX_CIPHERTEXT_LEN:
            raise ExtractionError("bad length")
        return cls(version, flags, kdf, salt, nonce, ct_len)


@dataclass(frozen=True)
class Keys:
    enc: bytes      # 32 bytes, AES-256-GCM key
    scatter: bytes  # 32 bytes, drives the keyed pixel permutation


def normalize_password(password: str) -> bytes:
    """NFKC-normalise (NIST SP 800-63B) so one password works on every OS."""
    if not isinstance(password, str) or password == "":
        raise StegToolError("The password must be a non-empty string.")
    return unicodedata.normalize("NFKC", password).encode("utf-8")


def derive_keys(password: str, salt: bytes, kdf: KdfParams) -> Keys:
    kdf.validate()
    master = Argon2id(
        salt=salt, length=32, iterations=kdf.t, lanes=kdf.p, memory_cost=kdf.memory_kib,
    ).derive(normalize_password(password))
    okm = HKDF(
        algorithm=hashes.SHA256(), length=64, salt=None, info=b"stegtool/v1/subkeys",
    ).derive(master)
    return Keys(enc=okm[:32], scatter=okm[32:])


def new_header(plaintext_len: int, scatter: bool, kdf: KdfParams) -> Header:
    return Header(
        version=FORMAT_VERSION,
        flags=FLAG_SCATTER if scatter else 0,
        kdf=kdf,
        salt=os.urandom(SALT_LEN),
        nonce=os.urandom(NONCE_LEN),
        ct_len=plaintext_len + TAG_LEN,
    )


def encrypt(plaintext: bytes, keys: Keys, header: Header) -> bytes:
    return AESGCM(keys.enc).encrypt(header.nonce, plaintext, header.pack())


def decrypt(ciphertext: bytes, keys: Keys, header: Header) -> bytes:
    try:
        return AESGCM(keys.enc).decrypt(header.nonce, ciphertext, header.pack())
    except InvalidTag:
        raise ExtractionError("authentication failed") from None


def keystream(key: bytes, n_bytes: int) -> bytes:
    """Deterministic AES-256-CTR keystream (used for the keyed permutation)."""
    enc = Cipher(algorithms.AES(key), modes.CTR(bytes(16))).encryptor()
    return enc.update(bytes(n_bytes))
