import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stegtool import cli, imageio
from helpers import PW, natural_gray, natural_rgb

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("STEG_PW", PW)
    cover = tmp_path / "cover.png"
    Image.fromarray(natural_rgb()).save(cover)
    return tmp_path, cover


def run(*args):
    return cli.main(list(args))


def test_embed_extract_cli_roundtrip(env, capsys):
    tmp, cover = env
    stego = tmp / "s.png"
    assert run("embed", "-i", str(cover), "-o", str(stego), "-m", "héllo", "--mode", "scatter", "--password-env", "STEG_PW") == 0
    assert "PSNR" in capsys.readouterr().out
    assert run("extract", "-i", str(stego), "--password-env", "STEG_PW") == 0
    assert "héllo" in capsys.readouterr().out
    out = tmp / "out.bin"
    assert run("extract", "-i", str(stego), "-o", str(out), "--password-env", "STEG_PW") == 0
    assert out.read_bytes() == "héllo".encode()
    assert run("extract", "-i", str(stego), "-o", str(out), "--password-env", "STEG_PW") == 1    # no overwrite


def test_embed_from_file_and_capacity_error(env, capsys):
    tmp, cover = env
    big = tmp / "big.bin"
    big.write_bytes(os.urandom(200_000))
    assert run("embed", "-i", str(cover), "-o", str(tmp / "s.png"), "-f", str(big), "--password-env", "STEG_PW") == 1
    assert "holds at most" in capsys.readouterr().err
    small = tmp / "small.txt"
    small.write_text("abc")
    assert run("embed", "-i", str(cover), "-o", str(tmp / "s.png"), "-f", str(small), "--password-env", "STEG_PW") == 0


def test_password_file_and_missing_env(env, capsys, monkeypatch):
    tmp, cover = env
    pf = tmp / "pw.txt"
    pf.write_text(PW + "\n")
    assert run("embed", "-i", str(cover), "-o", str(tmp / "s.png"), "-m", "x", "--password-file", str(pf)) == 0
    monkeypatch.delenv("STEG_PW")
    assert run("extract", "-i", str(tmp / "s.png"), "--password-env", "STEG_PW") == 1
    empty = tmp / "e.txt"
    empty.write_text("\n")
    assert run("extract", "-i", str(tmp / "s.png"), "--password-file", str(empty)) == 1


def test_wrong_password_exit_code(env, capsys, monkeypatch):
    tmp, cover = env
    run("embed", "-i", str(cover), "-o", str(tmp / "s.png"), "-m", "x", "--password-env", "STEG_PW")
    monkeypatch.setenv("STEG_PW", "nope")
    assert run("extract", "-i", str(tmp / "s.png"), "--password-env", "STEG_PW") == 1
    assert "Extraction failed" in capsys.readouterr().err


def test_capacity_compare_lsbplane(env, capsys):
    tmp, cover = env
    assert run("capacity", "-i", str(cover)) == 0
    run("embed", "-i", str(cover), "-o", str(tmp / "s.png"), "-m", "x" * 5000, "--password-env", "STEG_PW")
    capsys.readouterr()
    assert run("compare", str(cover), str(tmp / "s.png"), "--diff-image", str(tmp / "d.png")) == 0
    assert "PSNR" in capsys.readouterr().out and (tmp / "d.png").exists()
    assert run("lsb-plane", "-i", str(cover), "-o", str(tmp / "p.png")) == 0
    Image.fromarray(natural_gray(100)).save(tmp / "g.png")
    assert run("compare", str(cover), str(tmp / "g.png")) == 1             # different shape


def test_detect_folder_and_reports(env, capsys):
    tmp, cover = env
    d = tmp / "scan"
    d.mkdir()
    for name in ("a.png", "b.png"):
        Image.fromarray(natural_rgb()).save(d / name)
    (d / "notes.txt").write_text("ignored")
    (d / "broken.png").write_text("not an image")
    for ext in ("html", "csv", "json"):
        assert run("detect", str(d), "--report", str(tmp / f"r.{ext}")) == 0
    out = capsys.readouterr().out
    assert "skipped" in out and "2 file(s) analysed" in out
    assert json.loads((tmp / "r.json").read_text())["thresholds"]["rs_p"] == 0.1
    assert run("detect", str(d), "--report", str(tmp / "r.txt")) == 1       # bad extension
    assert run("detect", str(tmp / "nonexistent")) == 1
    assert run("detect", str(tmp / "scan"), "--report", str(tmp / "r.json")) == 1   # no overwrite
    assert run("detect", str(tmp / "scan"), "--report", str(tmp / "r.json"), "--force") == 0


def test_python_dash_m_entrypoint():
    r = subprocess.run([sys.executable, "-m", "stegtool", "--version"], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0 and "stegtool 1.0.0" in r.stdout


def test_imageio_modes(tmp_path):
    p = tmp_path / "pal.png"
    Image.fromarray(natural_gray(64)).convert("P").save(p)
    img = imageio.load_image(p)
    assert img.array.ndim == 3 and any("converted" in w for w in img.warnings)
    tiny = tmp_path / "t.png"
    Image.new("RGB", (4, 4)).save(tiny)
    with pytest.raises(imageio.InvalidImageError):
        imageio.load_image(tiny)
    with pytest.raises(imageio.InvalidImageError):
        imageio.load_image(tmp_path / "missing.png")
