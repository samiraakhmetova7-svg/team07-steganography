"""The 64-case test matrix (report section 5.9 / appendix B).

Each case is (id, description, input, expected, function).  The function returns
(passed: bool, actual: str).  scripts/run_test_matrix.py writes the table to CSV;
tests/test_matrix.py runs every case under pytest.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

import stegtool as st
from stegtool import cli, crypto, imageio, lsb, metrics, report
from stegtool import steganalysis as sa

from helpers import FAST, PW, natural_gray, natural_rgb, natural_rgba, worok_style_embed

ROOT = Path(__file__).resolve().parents[1]
MSG = b"Meet at the library at 18:00."


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return True, e
    except Exception as e:  # wrong exception type
        return False, e
    return False, None


def _emb(arr, msg=MSG, mode="sequential", pw=PW):
    return st.embed(arr, msg, pw, mode=mode, kdf=FAST)


def _rt(arr, msg, mode):
    s = _emb(arr, msg, mode)
    got = st.extract(s, PW)
    return got == msg, f"recovered {len(got)} bytes, identical={got == msg}"


def _png_roundtrip(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    return np.array(Image.open(buf))


def _fails(arr, pw=PW):
    ok, e = _raises(st.ExtractionError, st.extract, arr, pw)
    return ok, ("ExtractionError" if ok else f"unexpected: {e!r}")


def _flip_bit(stego, idx):
    flat = lsb._flat(stego)
    flat[idx] ^= 1
    return lsb._merge(stego, flat)


def _body_positions(stego, pw=PW):
    flat = lsb._flat(stego)
    h = crypto.Header.unpack(lsb._to_bytes(flat[:lsb.HEADER_BITS] & 1))
    k = crypto.derive_keys(pw, h.salt, h.kdf)
    return lsb._body_positions(flat.size, h.ct_len * 8, h.scatter, k.scatter)


def _craft_header(arr, **over):
    """Write a hand-made (hostile) header into an image."""
    base = dict(version=1, flags=0, t=1, m_log2=10, p=1, salt=bytes(16), nonce=bytes(12), ct_len=64)
    base.update(over)
    raw = crypto._HEADER.pack(base["version"], base["flags"], base["t"], base["m_log2"], base["p"],
                              base["salt"], base["nonce"], base["ct_len"])
    flat = lsb._flat(arr)
    flat[:lsb.HEADER_BITS] = (flat[:lsb.HEADER_BITS] & 0xFE) | lsb._to_bits(raw)
    return lsb._merge(arr, flat)


def build_cases():
    rgb, gray, rgba = natural_rgb(), natural_gray(), natural_rgba()
    cases = []

    def add(cid, desc, inp, exp, fn):
        cases.append((cid, desc, inp, exp, fn))

    # ------------------------------------------------------------------ functional
    add("F01", "Round trip, RGB, sequential", "256x256 RGB, 29-byte text", "identical message", lambda: _rt(rgb, MSG, "sequential"))
    add("F02", "Round trip, RGB, scatter", "256x256 RGB, 29-byte text", "identical message", lambda: _rt(rgb, MSG, "scatter"))
    add("F03", "Round trip, grayscale, sequential", "256x256 L, 29-byte text", "identical message", lambda: _rt(gray, MSG, "sequential"))
    add("F04", "Round trip, grayscale, scatter", "256x256 L, 29-byte text", "identical message", lambda: _rt(gray, MSG, "scatter"))
    uni = "Привет, мир! 你好 \U0001F512".encode("utf-8")
    add("F05", "Unicode message", "Cyrillic, CJK and emoji text", "identical message", lambda: _rt(rgb, uni, "scatter"))
    blob = np.random.default_rng(1).bytes(1000)
    add("F06", "Binary payload", "1,000 random bytes", "identical bytes", lambda: _rt(rgb, blob, "sequential"))
    cap = lsb.capacity_bytes(rgb)
    capmsg = np.random.default_rng(2).bytes(cap)
    add("F07", "Message exactly at capacity", f"{cap} bytes into 256x256 RGB", "identical bytes", lambda: _rt(rgb, capmsg, "scatter"))
    add("F08", "One-byte message", "b'A'", "identical byte", lambda: _rt(rgb, b"A", "sequential"))

    def f09():
        s = _emb(rgba)
        same = np.array_equal(s[..., 3], rgba[..., 3]) and st.extract(s, PW) == MSG
        return same, f"alpha unchanged and message recovered: {same}"
    add("F09", "RGBA cover keeps its alpha channel", "128x128 RGBA", "alpha plane identical, message recovered", f09)

    def f10():
        ok, e = _raises(st.CapacityError, _emb, rgb, capmsg + b"x")
        return ok, type(e).__name__
    add("F10", "Message 1 byte over capacity", f"{cap + 1} bytes", "CapacityError", f10)

    def f11():
        ok, e = _raises(st.StegToolError, _emb, rgb, b"")
        return ok, type(e).__name__
    add("F11", "Empty message", "b''", "StegToolError", f11)

    def f12():
        before = rgb.copy()
        _emb(rgb)
        return np.array_equal(before, rgb), "cover array unchanged"
    add("F12", "embed() does not modify the cover array", "RGB cover", "cover identical afterwards", f12)

    def f13():
        d = metrics.max_abs_diff(rgb, _emb(rgb, capmsg))
        return d <= 1, f"max |difference| = {d}"
    add("F13", "Per-sample change is at most 1", "full-capacity embedding", "max difference <= 1", f13)

    def f14():
        s = _png_roundtrip(_emb(rgb, mode="scatter"))
        return st.extract(s, PW) == MSG, "message recovered after PNG save/load"
    add("F14", "Survives a lossless PNG save and reload", "scatter stego in memory buffer", "message recovered", f14)

    def f15():
        a, b = _emb(rgb), _emb(rgb)
        return not np.array_equal(a, b), "two stego images differ"
    add("F15", "Same input twice gives different stego images", "same message and password", "images differ (random salt/nonce)", f15)

    add("F16", "Capacity formula", "256x256 RGB", "24523 bytes", lambda: (lsb.capacity_bytes(rgb) == 24523, f"{lsb.capacity_bytes(rgb)} bytes"))

    def f17():
        h = crypto.new_header(10, False, crypto.DEFAULT_KDF)
        ok = (h.kdf.t, h.kdf.m_log2, h.kdf.p) == (3, 16, 4)
        return ok, f"t={h.kdf.t}, memory=2^{h.kdf.m_log2} KiB, lanes={h.kdf.p}"
    add("F17", "Default Argon2id cost", "default KdfParams", "t=3, 64 MiB, 4 lanes", f17)

    def f18():
        s = st.embed(rgb, MSG, "pass\uff57ord", kdf=FAST)          # fullwidth W
        return st.extract(s, "password") == MSG, "NFKC-equivalent password accepted"
    add("F18", "Unicode-normalised password (NFKC)", "fullwidth vs ASCII letter", "message recovered", f18)

    def f19():
        s = _emb(rgb, mode="sequential")
        idx = np.flatnonzero((s != rgb).reshape(-1))
        return idx.max() < 8 * 90, f"last changed sample index = {idx.max()}"
    add("F19", "Sequential mode keeps changes at the start", "29-byte message", "changes confined to first ~90 bytes of samples", f19)

    def f20():
        s = _emb(rgb, mode="scatter")
        idx = np.flatnonzero((s != rgb).reshape(-1))
        return idx.max() > rgb.size * 0.75, f"last changed sample index = {idx.max()} of {rgb.size}"
    add("F20", "Scatter mode spreads changes over the image", "29-byte message", "changes reach the last quarter", f20)

    # ------------------------------------------------------------------ security
    add("S01", "Wrong password, sequential", "password + 'x'", "ExtractionError", lambda: _fails(_emb(rgb), PW + "x"))
    add("S02", "Wrong password, scatter", "password + 'x'", "ExtractionError", lambda: _fails(_emb(rgb, mode="scatter"), PW + "x"))
    add("S03", "Password differs by one character", "'unit-test-passworD'", "ExtractionError", lambda: _fails(_emb(rgb), "unit-test-passworD"))
    add("S04", "Extraction from a clean cover", "image without message", "ExtractionError", lambda: _fails(rgb))

    def s05():
        msgs = []
        for arr, pw in ((rgb, PW), (_emb(rgb), "wrong")):
            try:
                st.extract(arr, pw)
            except st.ExtractionError as e:
                msgs.append(str(e))
        return len(msgs) == 2 and msgs[0] == msgs[1], "identical message for 'no data' and 'wrong password'"
    add("S05", "Error text does not reveal whether data exists", "clean cover vs wrong password", "identical error text", s05)

    def s06():
        s = _emb(rgb)
        return _fails(_flip_bit(s, int(_body_positions(s)[5])))
    add("S06", "Flip one message bit, sequential", "1 LSB flipped in ciphertext", "ExtractionError (GCM tag)", s06)

    def s07():
        s = _emb(rgb, mode="scatter")
        return _fails(_flip_bit(s, int(_body_positions(s)[5])))
    add("S07", "Flip one message bit, scatter", "1 LSB flipped in ciphertext", "ExtractionError (GCM tag)", s07)

    for cid, label, bit in (("S08", "version byte", 3), ("S09", "salt", 8 * 6 + 5), ("S10", "length field", 8 * 34 + 7)):
        def f(bit=bit):
            return _fails(_flip_bit(_emb(rgb), bit))
        add(cid, f"Flip one header bit ({label})", f"header bit {bit}", "ExtractionError", f)

    def s11():
        t0 = time.perf_counter()
        r = _fails(_craft_header(rgb, m_log2=30))
        dt = time.perf_counter() - t0
        return r[0] and dt < 1.0, f"rejected in {dt * 1000:.0f} ms, no huge allocation"
    add("S11", "Hostile header asks for 2^30 KiB of KDF memory", "crafted image", "rejected before Argon2id runs", s11)
    add("S12", "Hostile header claims a 4 GiB ciphertext", "crafted image", "ExtractionError", lambda: _fails(_craft_header(rgb, ct_len=0xFFFFFFF0)))

    def s13():
        s = _emb(rgb)
        flat = lsb._flat(s)
        pos = _body_positions(s)
        flat[pos[-64:]] = flat[pos[-64:]] & 0xFE
        return _fails(lsb._merge(s, flat))
    add("S13", "Last 64 ciphertext bits zeroed", "damaged tail", "ExtractionError", s13)

    def s14():
        buf = io.BytesIO()
        Image.fromarray(_emb(rgb)).save(buf, format="JPEG", quality=95)
        buf.seek(0)
        return _fails(np.array(Image.open(buf).convert("RGB")))
    add("S14", "JPEG recompression (quality 95) of the stego image", "lossy copy", "ExtractionError (LSBs destroyed)", s14)

    def s15():
        s = Image.fromarray(_emb(rgb)).resize((250, 250))
        return _fails(np.array(s))
    add("S15", "Resize the stego image", "256 -> 250 px", "ExtractionError", s15)
    add("S16", "Convert the stego image to grayscale", "RGB -> L", "ExtractionError", lambda: _fails(np.array(Image.fromarray(_emb(rgb)).convert("L"))))
    add("S17", "Lossless re-save of the stego image", "PNG -> PNG", "message recovered", lambda: (st.extract(_png_roundtrip(_emb(rgb)), PW) == MSG, "recovered"))

    def s18():
        s = _emb(rgb, mode="sequential")[:200]      # drop bottom 56 rows
        return st.extract(s, PW) == MSG, "message intact (bits live in the first rows)"
    add("S18", "Crop bottom rows, sequential (documented behaviour)", "256 -> 200 rows", "message still recovered", s18)
    add("S19", "Crop 56 bottom rows (22%), scatter", "256 -> 200 rows", "ExtractionError (permutation changes)", lambda: _fails(_emb(rgb, mode="scatter")[:200]))

    def s20():
        ok, e = _raises(st.StegToolError, st.embed, rgb, MSG, "", kdf=FAST)
        return ok, type(e).__name__
    add("S20", "Empty password on embed", "''", "StegToolError", s20)

    def _cli(args, env=None):
        old = dict(os.environ)
        os.environ.update(env or {})
        try:
            code = cli.main(args)
        finally:
            os.environ.clear()
            os.environ.update(old)
        return code

    def s21():
        with tempfile.TemporaryDirectory() as td:
            c, o = Path(td, "c.png"), Path(td, "o.png")
            Image.fromarray(rgb).save(c)
            o.write_bytes(b"precious")
            code = _cli(["embed", "-i", str(c), "-o", str(o), "-m", "x", "--password-env", "STEG_PW"], {"STEG_PW": PW})
            return code == 1 and o.read_bytes() == b"precious", f"exit code {code}, file untouched"
    add("S21", "CLI refuses to overwrite an existing output", "embed -o existing.png", "exit 1, file unchanged", s21)

    def s22():
        try:
            cli.build_parser().parse_args(["embed", "-i", "a", "-o", "b", "-m", "x", "--password", "secret"])
        except SystemExit as e:
            return e.code == 2, "argparse rejects --password (exit 2)"
        return False, "accepted"
    add("S22", "No --password option exists (avoids shell history leak)", "--password secret", "usage error", s22)

    def s23():
        with tempfile.TemporaryDirectory() as td:
            c = Path(td, "c.png")
            Image.fromarray(rgb).save(c)
            code = _cli(["embed", "-i", str(c), "-o", str(c), "-m", "x", "--password-env", "STEG_PW", "--force"], {"STEG_PW": PW})
            return code == 1, f"exit code {code}"
    add("S23", "Output path equal to the input path", "-i c.png -o c.png --force", "exit 1 (cover protected)", s23)

    def s24():
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "bomb.png")
            Image.new("1", (5000, 5000)).save(p)
            ok, e = _raises(st.InvalidImageError, imageio.load_image, p)
            return ok, f"{type(e).__name__}: {e}"
    add("S24", "Oversized image (25 megapixels)", "PNG that is tiny on disk", "InvalidImageError before decoding", s24)

    def s25():
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "fake.png")
            p.write_text("not an image")
            ok, e = _raises(st.InvalidImageError, imageio.load_image, p)
            return ok, type(e).__name__
    add("S25", "Text file named .png", "plain text", "InvalidImageError", s25)

    def s26():
        out = cli._printable("ok\x1b[31mred\x07")
        return "\x1b" not in out and "\x07" not in out, repr(out)
    add("S26", "Terminal escape codes stripped from extracted text", "ESC[31m and BEL", "control characters replaced", s26)

    def s27():
        a = sa.analyze(rgb)
        row = report.row_from_analysis("<script>alert(1)</script>.png", rgb.shape, a)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "r.html")
            report.write_report(p, [row], sa.DEFAULT_THRESHOLDS)
            txt = p.read_text()
        return "<script>alert" not in txt and "&lt;script&gt;" in txt, "name HTML-escaped"
    add("S27", "HTML report escapes a hostile file name", "<script> in name", "no raw <script> in report", s27)

    def s28():
        a = sa.analyze(rgb)
        row = report.row_from_analysis("=HYPERLINK(1).png", rgb.shape, a)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "r.csv")
            report.write_report(p, [row], sa.DEFAULT_THRESHOLDS)
            first = p.read_text().splitlines()[1]
        return first.startswith("'="), "leading '=' neutralised"
    add("S28", "CSV report neutralises formula injection", "file name starts with '='", "cell starts with an apostrophe", s28)

    # ------------------------------------------------------------------ detection
    def d(arr):
        return sa.analyze(arr)

    add("D01", "Clean natural photo is not flagged", "coffee crop 256x256 RGB", "verdict clean", lambda: (d(rgb).verdict == "clean", d(rgb).verdict))
    n50 = int(lsb.capacity_bytes(rgb) * 0.5)
    rnd = np.random.default_rng(8)
    add("D02", "Sequential embedding at ~50% is flagged", "12 KiB message", "suspicious", lambda: (d(st.embed(rgb, rnd.bytes(n50), PW, mode="sequential", kdf=FAST)).verdict.startswith("suspicious"), d(st.embed(rgb, rnd.bytes(n50), PW, mode="sequential", kdf=FAST)).verdict))
    add("D03", "Scatter embedding at ~50% is flagged", "12 KiB message", "suspicious", lambda: (d(st.embed(rgb, rnd.bytes(n50), PW, mode="scatter", kdf=FAST)).verdict.startswith("suspicious"), d(st.embed(rgb, rnd.bytes(n50), PW, mode="scatter", kdf=FAST)).verdict))
    add("D04", "Full-capacity embedding is flagged", "24,523-byte message", "suspicious", lambda: (d(st.embed(rgb, rnd.bytes(cap), PW, mode="sequential", kdf=FAST)).verdict.startswith("suspicious"), "flagged"))

    def d05():
        s = st.embed(rgb, rnd.bytes(int(cap * 0.2)), PW, mode="scatter", kdf=FAST)
        a = d(s)
        return a.flag_rs, f"RS estimate {a.rs_p_hat:.3f}"
    add("D05", "Scatter embedding at ~20% is flagged by RS", "4.9 KB message", "RS flag", d05)

    def d06():
        s = st.embed(rgb, rnd.bytes(int(cap * 0.3)), PW, mode="scatter", kdf=FAST)
        a = d(s)
        return abs(a.rs_p_hat - 0.3) < 0.1, f"estimate {a.rs_p_hat:.3f} vs true 0.30"
    add("D06", "RS length estimate is close to the true rate", "true rate 0.30", "|error| < 0.10", d06)
    add("D07", "Chi-square p is small for a clean photo (global)", "coffee crop", "p < 0.05", lambda: (d(rgb).chi_global.p_value < 0.05, f"p={d(rgb).chi_global.p_value:.3g}"))
    add("D08", "Tiny image is reported as insufficient data", "32x32 RGB", "insufficient data", lambda: (d(rgb[:32, :32]).verdict == "insufficient data", d(rgb[:32, :32]).verdict))

    def d09():
        base = natural_rgba()
        s = worok_style_embed(base, rnd.bytes(base.size // 8 // 2))
        a = d(s)
        return a.flag_alpha, f"alpha minority share {a.alpha_share:.3f}"
    add("D09", "LSB data in the alpha plane (4-channel pattern) is flagged", "128x128 RGBA, half filled", "alpha-LSB flag", d09)
    add("D10", "Constant alpha plane is not flagged", "128x128 RGBA, alpha=255", "no alpha flag", lambda: (not d(natural_rgba()).flag_alpha, "no flag"))

    def d11():
        with tempfile.TemporaryDirectory() as td:
            c, s = Path(td, "c.png"), Path(td, "s.png")
            Image.fromarray(rgb).save(c)
            Image.fromarray(st.embed(rgb, rnd.bytes(n50), PW, mode="sequential", kdf=FAST)).save(s)
            return (_cli(["detect", str(c), "--fail-on-detect"]) == 0 and _cli(["detect", str(s), "--fail-on-detect"]) == 3), "exit 0 on clean, 3 on stego"
    add("D11", "detect --fail-on-detect exit codes", "one clean, one stego PNG", "0 for clean, 3 for stego", d11)

    def d12():
        with tempfile.TemporaryDirectory() as td:
            c = Path(td, "c.png")
            Image.fromarray(rgb).save(c)
            r = Path(td, "r.json")
            _cli(["detect", str(c), "--report", str(r)])
            data = json.loads(r.read_text())
            return data["results"][0]["verdict"] == "clean" and "thresholds" in data, "valid JSON with verdict"
    add("D12", "JSON report is valid", "detect --report r.json", "parsable, contains verdict", d12)

    def d13():
        with tempfile.TemporaryDirectory() as td:
            j = Path(td, "c.jpg")
            Image.fromarray(rgb).save(j, quality=90)
            img = imageio.load_image(j)
            return bool(img.warnings) and img.fmt == "JPEG", img.warnings[0][:60]
    add("D13", "JPEG input produces a lossy-format warning", "c.jpg", "warning shown", d13)

    def d14():
        s1 = st.embed(rgb, rnd.bytes(n50), PW, mode="scatter", kdf=FAST)
        s2 = st.embed(rgb, rnd.bytes(n50), PW, mode="scatter", kdf=FAST)
        a, b = d(s1), d(s2)
        return a.rs_p_hat > 0.3 and b.rs_p_hat > 0.3, f"{a.rs_p_hat:.2f}, {b.rs_p_hat:.2f}"
    add("D14", "RS estimate is stable across two random payloads", "two 50% scatter embeddings", "both > 0.3", d14)

    # ------------------------------------------------------------------ performance
    def p01():
        big = np.array(Image.fromarray(natural_rgb(256)).resize((1024, 1024), Image.BICUBIC))
        t0 = time.perf_counter()
        s = st.embed(big, rnd.bytes(1024), PW, mode="scatter")        # default Argon2id (64 MiB)
        t_emb = time.perf_counter() - t0
        t0 = time.perf_counter()
        ok = st.extract(s, PW) is not None
        t_ext = time.perf_counter() - t0
        return ok and t_emb < 5 and t_ext < 5, f"embed {t_emb:.2f} s, extract {t_ext:.2f} s (1 MP, scatter, default KDF)"
    add("P01", "Embed + extract 1 KiB in 1 MP RGB, default Argon2id", "1024x1024 RGB, scatter", "each < 5 s", p01)

    def p02():
        big = np.array(Image.fromarray(natural_rgb(256)).resize((1024, 1024), Image.BICUBIC))
        t0 = time.perf_counter()
        d(big)
        dt = time.perf_counter() - t0
        return dt < 5, f"{dt:.2f} s"
    add("P02", "Detect on 1 MP RGB", "1024x1024 RGB", "< 5 s", p02)
    return cases
