import numpy as np

from stegtool import steganalysis as sa
from helpers import natural_gray, natural_rgb


def test_chi_square_equalised_vs_skewed():
    rng = np.random.default_rng(0)
    equal = rng.integers(0, 256, 200000).astype(np.uint8)          # pairs balanced -> high p
    r = sa.chi_square_pov(equal)
    assert r.p_value > 0.001 and abs(r.z) < 6
    skew = (rng.integers(0, 128, 200000) * 2).astype(np.uint8)     # only even values -> huge statistic
    assert sa.chi_square_pov(skew).p_value < 1e-6


def test_chi_square_degenerate():
    r = sa.chi_square_pov(np.zeros(10000, dtype=np.uint8))
    assert np.isnan(r.p_value)


def test_window_sizes():
    assert sa.window_sizes(100000) == [32768, 65536, 100000]
    assert sa.window_sizes(1000) == [1000]


def test_rs_clean_vs_full_embedding():
    c = natural_gray()
    clean, _ = sa.rs_analysis(c)
    rng = np.random.default_rng(1)
    noisy = (c & 0xFE) | rng.integers(0, 2, c.shape, dtype=np.uint8)
    full, _ = sa.rs_analysis(noisy)
    assert abs(clean) < 0.1 and abs(full) > 0.5


def test_rs_effective_blowup():
    assert sa.rs_effective(-3.2) == 3.2 and sa.rs_effective(-0.3) == -0.3 and sa.rs_effective(0.4) == 0.4


def test_chi_step_score_detects_drop():
    mk = lambda p: sa.ChiResult(1.0, 1, p, 0.0, 10)
    assert sa.chi_step_score([mk(0.99), mk(0.9), mk(0.01)]) > 0.9
    assert sa.chi_step_score([mk(0.0), mk(0.0)]) == 0.0


def test_alpha_signature():
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    assert sa.alpha_lsb_signature(rgba) == 0.0
    rgba[:10, :, 3] = 254
    assert sa.alpha_lsb_signature(rgba) > 0.1
    assert sa.alpha_lsb_signature(natural_rgb()) == 0.0


def test_thresholds_default_and_chi_optional():
    assert sa.DEFAULT_THRESHOLDS.chi_p is None
    a = sa.analyze(natural_rgb(), sa.Thresholds(rs_p=10.0, chi_p=0.0))
    assert a.flag_chi and not a.flag_rs and "chi-square" in a.verdict
    assert a.to_dict()["verdict"] == a.verdict
