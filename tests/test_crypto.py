import numpy as np
import pytest

from stegtool import crypto
from stegtool.errors import ExtractionError, StegToolError

FAST = crypto.KdfParams.fast_for_tests()


def test_header_roundtrip():
    h = crypto.new_header(100, True, FAST)
    h2 = crypto.Header.unpack(h.pack())
    assert h2 == h and h2.scatter and h2.ct_len == 116
    assert len(h.pack()) == crypto.HEADER_LEN == 37


@pytest.mark.parametrize("kw", [dict(t=0), dict(t=11), dict(m_log2=2), dict(m_log2=19), dict(p=0), dict(p=17)])
def test_kdf_bounds_rejected(kw):
    base = dict(t=1, m_log2=10, p=1)
    base.update(kw)
    with pytest.raises(ExtractionError):
        crypto.KdfParams(**base).validate()


def test_kdf_memory_below_8_lanes():
    with pytest.raises(ExtractionError):
        crypto.KdfParams(t=1, m_log2=5, p=8).validate()   # 32 KiB < 8*8


def test_unpack_rejects_bad_version_flags_length():
    raw = bytearray(crypto.new_header(10, False, FAST).pack())
    for idx, val in ((0, 9), (1, 0x80)):
        bad = bytearray(raw)
        bad[idx] = val
        with pytest.raises(ExtractionError):
            crypto.Header.unpack(bytes(bad))
    with pytest.raises(ExtractionError):
        crypto.Header.unpack(bytes(raw[:-1]))


def test_keys_are_deterministic_and_separated():
    salt = bytes(range(16))
    a, b = crypto.derive_keys("pw", salt, FAST), crypto.derive_keys("pw", salt, FAST)
    assert a == b and a.enc != a.scatter and len(a.enc) == len(a.scatter) == 32
    assert crypto.derive_keys("pw2", salt, FAST) != a
    assert crypto.derive_keys("pw", bytes(16), FAST) != a


def test_encrypt_decrypt_and_aad_binding():
    h = crypto.new_header(5, False, FAST)
    k = crypto.derive_keys("pw", h.salt, FAST)
    ct = crypto.encrypt(b"hello", k, h)
    assert crypto.decrypt(ct, k, h) == b"hello"
    other = crypto.Header(h.version, h.flags ^ 1, h.kdf, h.salt, h.nonce, h.ct_len)
    with pytest.raises(ExtractionError):                  # header is authenticated (AAD)
        crypto.decrypt(ct, k, other)


def test_normalize_password():
    assert crypto.normalize_password("\uff50\uff57") == b"pw"
    for bad in ("", None, 5):
        with pytest.raises(StegToolError):
            crypto.normalize_password(bad)


def test_keystream_is_deterministic():
    assert crypto.keystream(bytes(32), 64) == crypto.keystream(bytes(32), 64)
    assert crypto.keystream(bytes(32), 64) != crypto.keystream(bytes([1] * 32), 64)
