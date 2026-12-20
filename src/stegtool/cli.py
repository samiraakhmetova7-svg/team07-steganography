"""Command-line interface: embed, extract, capacity, detect, compare, lsb-plane."""
from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

import numpy as np

from . import __version__, imageio, lsb, metrics
from .errors import ExtractionError, StegToolError
from .report import row_from_analysis, write_report
from .steganalysis import DEFAULT_THRESHOLDS, Thresholds, analyze

MAX_MESSAGE_BYTES = 16 * 1024 * 1024


# --------------------------------------------------------------------------- helpers
def _password(args: argparse.Namespace, confirm: bool) -> str:
    """Never take a password from argv (it would end up in shell history / ps)."""
    if getattr(args, "password_env", None):
        pw = os.environ.get(args.password_env)
        if not pw:
            raise StegToolError(f"Environment variable {args.password_env} is empty or unset.")
        return pw
    if getattr(args, "password_file", None):
        text = Path(args.password_file).read_text(encoding="utf-8")
        pw = text.rstrip("\r\n")
        if not pw:
            raise StegToolError("Password file is empty.")
        return pw
    if not sys.stdin.isatty():
        raise StegToolError("No terminal: use --password-env or --password-file.")
    pw = getpass.getpass("Password: ")
    if confirm and getpass.getpass("Repeat password: ") != pw:
        raise StegToolError("Passwords do not match.")
    if not pw:
        raise StegToolError("The password must not be empty.")
    return pw


def _read_message(args: argparse.Namespace) -> bytes:
    if args.message is not None:
        data = args.message.encode("utf-8")
    elif args.file == "-":
        data = sys.stdin.buffer.read(MAX_MESSAGE_BYTES + 1)
    else:
        p = Path(args.file)
        if not p.is_file():
            raise StegToolError(f"Message file not found: {p.name}")
        if p.stat().st_size > MAX_MESSAGE_BYTES:
            raise StegToolError("Message file is larger than 16 MiB.")
        data = p.read_bytes()
    if len(data) > MAX_MESSAGE_BYTES:
        raise StegToolError("Message is larger than 16 MiB.")
    return data


def _printable(text: str) -> str:
    """Strip terminal control characters from extracted text before printing."""
    return "".join(ch if (ch.isprintable() or ch in "\n\t") else "\ufffd" for ch in text)


def _collect(paths: list[str], recursive: bool) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            found += sorted(f for f in it if f.is_file() and f.suffix.lower() in imageio.SCAN_EXTENSIONS)
        elif p.is_file():
            found.append(p)
        else:
            raise StegToolError(f"Path not found: {p.name}")
    return found


# --------------------------------------------------------------------------- commands
def cmd_embed(a: argparse.Namespace) -> int:
    cover = imageio.load_image(a.input)
    for w in cover.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if Path(a.output).resolve() == Path(a.input).resolve():
        raise StegToolError("Output must differ from the input (the cover is never overwritten).")
    message = _read_message(a)
    pw = _password(a, confirm=True)
    stego = lsb.embed(cover.array, message, pw, mode=a.mode)
    imageio.save_png(stego, a.output, overwrite=a.force)
    cap = lsb.capacity_bytes(cover.array)
    print(f"Embedded {len(message)} bytes ({a.mode}) into {Path(a.output).name}")
    print(f"Capacity used: {100 * len(message) / cap:.1f}%   PSNR: {metrics.psnr(cover.array, stego):.2f} dB   "
          f"changed samples: {100 * metrics.changed_fraction(cover.array, stego):.2f}%")
    return 0


def cmd_extract(a: argparse.Namespace) -> int:
    img = imageio.load_image(a.input)
    pw = _password(a, confirm=False)
    data = lsb.extract(img.array, pw)
    if a.output:
        out = Path(a.output)
        if out.exists() and not a.force:
            raise StegToolError(f"Refusing to overwrite existing file: {out.name} (use --force).")
        out.write_bytes(data)
        print(f"Extracted {len(data)} bytes to {out.name}")
    else:
        print(_printable(data.decode("utf-8", errors="replace")))
    return 0


def cmd_capacity(a: argparse.Namespace) -> int:
    img = imageio.load_image(a.input)
    h, w = img.array.shape[:2]
    print(f"{Path(a.input).name}: {w}x{h}, {img.channels} channel(s), format {img.fmt}")
    print(f"Capacity: {lsb.capacity_bytes(img.array)} bytes of message (1 bit per colour sample)")
    return 0


def cmd_detect(a: argparse.Namespace) -> int:
    th = Thresholds(rs_p=a.rs_p, chi_p=a.chi_p)
    files = _collect(a.paths, a.recursive)
    if not files:
        raise StegToolError("No image files found.")
    rows, flagged = [], 0
    print(f"{'file':<34} {'chi p':>8} {'RS est.':>8}  verdict")
    for f in files:
        try:
            img = imageio.load_image(f)
        except StegToolError as exc:
            print(f"{f.name:<34} {'-':>8} {'-':>8}  skipped ({exc})")
            continue
        res = analyze(img.array, th)
        note = " [lossy format: unreliable]" if img.fmt not in imageio.LOSSLESS_FORMATS else ""
        rows.append(row_from_analysis(f.name, img.array.shape, res))
        flagged += res.verdict.startswith("suspicious")
        print(f"{f.name[:34]:<34} {res.chi_best_p:>8.3f} {res.rs_p_hat:>8.3f}  {res.verdict}{note}")
    print(f"\n{len(rows)} file(s) analysed, {flagged} flagged.")
    if a.report:
        write_report(a.report, rows, th, overwrite=a.force)
        print(f"Report written to {Path(a.report).name}")
    return 3 if (a.fail_on_detect and flagged) else 0


def cmd_compare(a: argparse.Namespace) -> int:
    c, s = imageio.load_image(a.cover).array, imageio.load_image(a.stego).array
    if c.shape != s.shape:
        raise StegToolError("Images have different dimensions.")
    print(f"PSNR: {metrics.psnr(c, s):.2f} dB   MSE: {metrics.mse(c, s):.4f}")
    print(f"Changed samples: {100 * metrics.changed_fraction(c, s):.3f}%   "
          f"Max difference: {metrics.max_abs_diff(c, s)}")
    if a.diff_image:
        imageio.save_png(metrics.diff_image(c, s), a.diff_image, overwrite=a.force)
        print(f"Difference map written to {Path(a.diff_image).name}")
    return 0


def cmd_lsb_plane(a: argparse.Namespace) -> int:
    img = imageio.load_image(a.input).array
    imageio.save_png(metrics.lsb_plane_image(img), a.output, overwrite=a.force)
    print(f"LSB plane written to {Path(a.output).name}")
    return 0


# --------------------------------------------------------------------------- parser
def _add_pw(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group()
    g.add_argument("--password-env", metavar="VAR", help="read the password from environment variable VAR")
    g.add_argument("--password-file", metavar="FILE", help="read the password from a file (first line)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="stegtool",
        allow_abbrev=False,
        description="LSB steganography with AES-256-GCM, plus an LSB steganalysis detector. "
                    "Use only on images you own or may analyse.",
    )
    ap.add_argument("--version", action="version", version=f"stegtool {__version__}")
    ap.add_argument("--debug", action="store_true", help="show full tracebacks")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed", allow_abbrev=False, help="encrypt a message and hide it in an image")
    e.add_argument("-i", "--input", required=True, help="cover image (PNG/BMP recommended)")
    e.add_argument("-o", "--output", required=True, help="stego image (always written as PNG)")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("-m", "--message", help="text to hide")
    g.add_argument("-f", "--file", help="file to hide ('-' = stdin)")
    e.add_argument("--mode", choices=lsb.MODES, default=lsb.SEQUENTIAL,
                   help="sequential (default) or scatter (key-selected positions)")
    _add_pw(e)
    e.add_argument("--force", action="store_true", help="overwrite the output if it exists")
    e.set_defaults(func=cmd_embed)

    x = sub.add_parser("extract", allow_abbrev=False, help="recover and decrypt a hidden message")
    x.add_argument("-i", "--input", required=True)
    x.add_argument("-o", "--output", help="write the bytes to a file instead of printing text")
    _add_pw(x)
    x.add_argument("--force", action="store_true")
    x.set_defaults(func=cmd_extract)

    c = sub.add_parser("capacity", allow_abbrev=False, help="show how many bytes an image can hold")
    c.add_argument("-i", "--input", required=True)
    c.set_defaults(func=cmd_capacity)

    d = sub.add_parser("detect", allow_abbrev=False, help="look for LSB embedding (chi-square + RS analysis)")
    d.add_argument("paths", nargs="+", help="image files and/or folders")
    d.add_argument("-r", "--recursive", action="store_true")
    d.add_argument("--rs-p", type=float, default=DEFAULT_THRESHOLDS.rs_p,
                   help=f"RS message-length threshold (default {DEFAULT_THRESHOLDS.rs_p}; lower = more sensitive)")
    d.add_argument("--chi-p", type=float, default=DEFAULT_THRESHOLDS.chi_p,
                   help="also flag when the chi-square p-value is above this value "
                        "(off by default: unreliable on covers with balanced value pairs)")
    d.add_argument("--report", metavar="FILE", help="write a .html, .json or .csv report")
    d.add_argument("--fail-on-detect", action="store_true", help="exit with code 3 if anything is flagged")
    d.add_argument("--force", action="store_true")
    d.set_defaults(func=cmd_detect)

    k = sub.add_parser("compare", allow_abbrev=False, help="before/after report for a cover and its stego image")
    k.add_argument("cover")
    k.add_argument("stego")
    k.add_argument("--diff-image", metavar="FILE", help="save a map of changed samples")
    k.add_argument("--force", action="store_true")
    k.set_defaults(func=cmd_compare)

    v = sub.add_parser("lsb-plane", allow_abbrev=False, help="save the least-significant-bit plane (visual attack)")
    v.add_argument("-i", "--input", required=True)
    v.add_argument("-o", "--output", required=True)
    v.add_argument("--force", action="store_true")
    v.set_defaults(func=cmd_lsb_plane)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ExtractionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except StegToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # last resort: no stack trace unless asked
        if args.debug:
            raise
        print(f"internal error ({type(exc).__name__}); re-run with --debug for details", file=sys.stderr)
        return 70


if __name__ == "__main__":
    sys.exit(main())
