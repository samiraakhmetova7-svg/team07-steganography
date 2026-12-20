"""Runs every case of the 64-case matrix as an individual pytest test."""
import pytest

from matrix_cases import build_cases

CASES = build_cases()


@pytest.mark.parametrize("cid,desc,inp,exp,fn", CASES, ids=[c[0] for c in CASES])
def test_matrix_case(cid, desc, inp, exp, fn):
    ok, actual = fn()
    assert ok, f"{cid} {desc}: expected {exp!r}, got {actual!r}"
