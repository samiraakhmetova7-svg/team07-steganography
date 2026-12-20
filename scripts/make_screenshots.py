"""Runs real stegtool commands on the sample data and renders the transcripts as PNG.

The pictures are renderings of genuine program output (no text is typed by hand);
replace them with real terminal screenshots from your own machine if you prefer.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample_data"
OUT = ROOT / "results" / "figures"
FONT = ImageFont.truetype(fm.findfont("DejaVu Sans Mono"), 17)
BOLD = ImageFont.truetype(fm.findfont("DejaVu Sans Mono:bold"), 17)


def run(cmd: str, cwd: Path) -> str:
    args = shlex.split(cmd)
    assert args[0] == "stegtool"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "stegtool", *args[1:]], cwd=cwd, env=env, capture_output=True, text=True)
    return (r.stdout + r.stderr).rstrip("\n")


def render(blocks: list[tuple[str, str]], path: Path, width_chars: int = 96) -> None:
    lines: list[tuple[str, str]] = []
    import textwrap
    for cmd, out in blocks:
        parts = textwrap.wrap("$ " + cmd, width_chars - 2, subsequent_indent="    ", break_long_words=False)
        for i, part in enumerate(parts):
            lines.append(("cmd" if i == 0 else "cont", part + (" \\" if i < len(parts) - 1 else "")))
        for ln in out.splitlines():
            for sub in (textwrap.wrap(ln, width_chars, subsequent_indent="  ") or [""]):
                lines.append(("out", sub))
        lines.append(("out", ""))
    lh, pad = 25, 16
    w = int(FONT.getlength("M") * width_chars) + 2 * pad
    h = lh * len(lines) + 2 * pad + 28
    img = Image.new("RGB", (w, h), "#f7f7f7")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 28], fill="#e4e4e4")
    for i, c in enumerate(("#ec6a5e", "#f4bf4f", "#61c554")):
        d.ellipse([12 + i * 20, 8, 24 + i * 20, 20], fill=c)
    d.text((w / 2 - 60, 6), "terminal - stegtool", fill="#666666", font=FONT)
    y = 28 + pad
    for kind, text in lines:
        if kind == "cmd":
            d.text((pad, y), "$", fill="#257de0", font=BOLD)
            d.text((pad + FONT.getlength("$ "), y), text[2:], fill="#191919", font=BOLD)
        elif kind == "cont":
            d.text((pad, y), text, fill="#191919", font=BOLD)
        else:
            d.text((pad, y), text, fill="#333333", font=FONT)
        y += lh
    img.save(path)
    print("wrote", path.name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp())
    for f in ("cover.png", "demo_password.txt", "wrong_password.txt", "big_message.txt", "message.txt"):
        shutil.copy(SAMPLE / f, work / f)
    b1 = []
    for cmd in ["stegtool capacity -i cover.png",
                'stegtool embed -i cover.png -o stego.png -m "Meet at the library at 18:00." --mode scatter --password-file demo_password.txt',
                "stegtool extract -i stego.png --password-file demo_password.txt",
                "stegtool extract -i stego.png --password-file wrong_password.txt"]:
        b1.append((cmd, run(cmd, work)))
    render(b1, OUT / "shot1_embed_extract.png")
    b2 = []
    for cmd in ["stegtool embed -i cover.png -o stego_half.png -f big_message.txt --mode scatter --password-file demo_password.txt",
                "stegtool compare cover.png stego_half.png --diff-image diff.png",
                "stegtool detect cover.png stego_half.png --report report.html"]:
        b2.append((cmd, run(cmd, work)))
    render(b2, OUT / "shot2_detect.png")
    shutil.copy(work / "report.html", SAMPLE / "detect_report_example.html")
    shutil.copy(work / "stego_half.png", SAMPLE / "stego_scatter_half_full.png")
    shutil.copy(work / "stego.png", SAMPLE / "stego_short_message.png")
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
