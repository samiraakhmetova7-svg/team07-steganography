import numpy as np
import pytest

import stegtool as st
from stegtool import lsb
from helpers import FAST, PW, natural_gray, natural_rgb


def test_keyed_permutation_is_a_permutation_and_deterministic():
    key = bytes(range(32))
    p = lsb.keyed_permutation(5000, key)
    assert sorted(p.tolist()) == list(range(5000))
    assert np.array_equal(p, lsb.keyed_permutation(5000, key))
    assert not np.array_equal(p, lsb.keyed_permutation(5000, bytes(32)))


def test_scatter_positions_differ_per_message():
    c = natural_rgb()
    a = st.embed(c, b"same", PW, mode="scatter", kdf=FAST)
    b = st.embed(c, b"same", PW, mode="scatter", kdf=FAST)
    assert not np.array_equal(a != c, b != c)


def test_embedded_bits_look_random():
    c = natural_rgb()
    s = st.embed(c, bytes(range(256)) * 90, PW, mode="sequential", kdf=FAST)
    bits = (lsb._flat(s) & 1)[:8 * 20000]
    assert 0.48 < bits.mean() < 0.52


def test_gray_and_rgb_capacity():
    assert st.capacity_bytes(natural_gray()) == (65536 - 296) // 8 - 16
    assert st.capacity_bytes(natural_rgb()) == (196608 - 296) // 8 - 16


def test_bad_inputs():
    c = natural_rgb()
    with pytest.raises(st.StegToolError):
        st.embed(c.astype(np.uint16), b"x", PW, kdf=FAST)
    with pytest.raises(st.StegToolError):
        st.embed(c, b"x", PW, mode="diagonal", kdf=FAST)
    with pytest.raises(st.ExtractionError):
        st.extract(c[:2, :2], PW)
    with pytest.raises(st.ExtractionError):
        st.extract(c.astype(np.float32), PW)


def test_extract_wrong_dtype_and_tiny():
    with pytest.raises(st.ExtractionError):
        st.extract(np.zeros((4, 4), dtype=np.uint8), PW)


def test_extraction_error_is_generic():
    try:
        st.extract(natural_rgb(), PW)
    except st.ExtractionError as e:
        assert str(e) == st.ExtractionError.GENERIC and e.detail
