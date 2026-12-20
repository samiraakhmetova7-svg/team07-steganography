"""Export of detector results as JSON, CSV or a self-contained HTML page.

The HTML page has no scripts and no external resources; a strict
Content-Security-Policy meta tag is added and every value is escaped, so a
malicious file NAME cannot inject markup into the report.
"""
from __future__ import annotations

import csv
import datetime as _dt
import html
import json
import math
from pathlib import Path

from .errors import StegToolError
from .steganalysis import Analysis, Thresholds

FIELDS = [
    "file", "width", "height", "channels", "n_samples", "chi_best_p", "chi_best_window",
    "chi_global_p", "chi_global_z", "rs_p_hat", "rs_est_bytes", "alpha_share", "verdict",
]


def row_from_analysis(name: str, shape: tuple[int, ...], a: Analysis) -> dict:
    h, w = shape[0], shape[1]
    ch = 1 if len(shape) == 2 else shape[2]
    g = a.chi_global
    return {
        "file": name, "width": w, "height": h, "channels": ch, "n_samples": a.n_samples,
        "chi_best_p": _r(a.chi_best_p), "chi_best_window": a.chi_best_window,
        "chi_global_p": _r(g.p_value) if g else float("nan"),
        "chi_global_z": _r(g.z, 2) if g else float("nan"),
        "rs_p_hat": _r(a.rs_p_hat), "rs_est_bytes": int(max(0.0, a.rs_p_hat) * a.n_samples / 8),
        "alpha_share": _r(a.alpha_share), "verdict": a.verdict,
        "_progressive": [(c.n, c.p_value) for c in a.chi_progressive],
    }


def _r(x: float, nd: int = 4) -> float:
    return x if (x is None or math.isnan(x)) else round(float(x), nd)


def _clean(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def write_report(path: str | Path, rows: list[dict], th: Thresholds, overwrite: bool = False) -> None:
    p = Path(path)
    if p.exists() and not overwrite:
        raise StegToolError(f"Refusing to overwrite existing file: {p.name} (use --force).")
    ext = p.suffix.lower()
    if ext == ".json":
        meta = {"generated": _now(), "thresholds": th.__dict__, "results": [_clean(r) for r in rows]}
        p.write_text(json.dumps(meta, indent=2, allow_nan=False, default=_nan), encoding="utf-8")
    elif ext == ".csv":
        with p.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            wr.writeheader()
            for r in rows:
                wr.writerow({k: _csv_safe(r.get(k)) for k in FIELDS})
    elif ext in (".html", ".htm"):
        p.write_text(_html(rows, th), encoding="utf-8")
    else:
        raise StegToolError("Report extension must be .html, .json or .csv")


def _nan(o):  # json fallback for NaN -> null
    return None


def _csv_safe(v):
    """Neutralise spreadsheet formula injection from hostile file names."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@"):
        return "'" + v
    return v


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _spark(points: list[tuple[int, float]], w: int = 160, h: int = 36) -> str:
    pts = [(n, p) for n, p in points if not math.isnan(p)]
    if len(pts) < 2:
        return ""
    xs = [math.log2(n) for n, _ in pts]
    lo, hi = min(xs), max(xs)
    span = (hi - lo) or 1.0
    coords = " ".join(
        f"{4 + (x - lo) / span * (w - 8):.1f},{h - 4 - min(max(p, 0.0), 1.0) * (h - 8):.1f}"
        for x, (_, p) in zip(xs, pts)
    )
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="chi-square p-value by window"><rect width="{w}" height="{h}" '
            f'fill="#fafafa" stroke="#ccc"/><polyline fill="none" stroke="#1a5fb4" '
            f'stroke-width="1.5" points="{coords}"/></svg>')


def _html(rows: list[dict], th: Thresholds) -> str:
    e = html.escape
    head = "".join(f"<th>{e(c)}</th>" for c in FIELDS) + "<th>chi-square p by window</th>"
    body = []
    for r in rows:
        bad = r["verdict"].startswith("suspicious")
        cls = ' class="bad"' if bad else ""
        cells = "".join(f"<td>{e(str(r.get(c, '')))}</td>" for c in FIELDS)
        body.append(f"<tr{cls}>{cells}<td>{_spark(r.get('_progressive', []))}</td></tr>")
    n_bad = sum(1 for r in rows if r["verdict"].startswith("suspicious"))
    chi_txt = "reported for information only" if th.chi_p is None else f"p &ge; {th.chi_p}"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>stegtool detection report</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}
table{{border-collapse:collapse;font-size:13px}}
th,td{{border:1px solid #ccc;padding:4px 8px;text-align:left}}
th{{background:#f0f0f0}} tr.bad td{{background:#fdeaea}}
</style></head><body>
<h1>stegtool detection report</h1>
<p>Generated {e(_now())}. Files analysed: {len(rows)}; flagged: {n_bad}.
Thresholds: RS estimated length &ge; {th.rs_p}; chi-square {chi_txt}.</p>
<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>
<p>A flag means <em>possible</em> LSB embedding; statistical tests can be wrong in both
directions (see the project report, section 5.9 for measured error rates).</p>
</body></html>"""
