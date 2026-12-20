"""Builds every figure of the report from results/*.csv (static PNGs, light surface).

Colours: categorical slots 1-3 of the validated reference palette (blue, orange, aqua);
text in neutral inks; hairline solid grid.  Series are identified by direct labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e4e4e4", "#ffffff"
PANEL, EDGE = "#f3f6fb", "#b9c6d8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False,
})
DPI = 220


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def label(ax, x, y, text, color, **kw):
    ax.text(x, y, text, color=color, fontsize=kw.pop("fontsize", 8), fontweight="bold", **kw)


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, fill=PANEL, edge=EDGE, fs=8, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=edge, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, color=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.1, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.add_patch(Rectangle((0.1, 7.0), 11.8, 0.85, fc="#e8eef7", ec=EDGE, lw=1))
    ax.text(6, 7.43, "Command-line interface: embed, extract, capacity, detect, compare, lsb-plane",
            ha="center", va="center", fontsize=7.8, fontweight="bold")
    # embedding path
    ax.text(11.9, 6.5, "Hiding path", fontsize=8.5, fontweight="bold", color=BLUE, ha="right")
    box(ax, 0.1, 4.9, 2.3, 1.3, "Image loader\n(size limit, mode,\nformat checks)")
    box(ax, 3.1, 4.9, 2.6, 1.3, "Crypto module\nArgon2id + HKDF\nAES-256-GCM")
    box(ax, 6.4, 4.9, 2.6, 1.3, "Embedding engine\nLSB replacement\nsequential / scatter")
    box(ax, 9.6, 4.9, 2.3, 1.3, "PNG writer\n(lossless, no\noverwrite)")
    for x0, x1 in ((2.4, 3.1), (5.7, 6.4), (9.0, 9.6)):
        arrow(ax, (x0, 5.55), (x1, 5.55))
    ax.text(4.4, 4.45, "password, message", ha="center", fontsize=7.5, color=INK2)
    arrow(ax, (4.4, 4.7), (4.4, 4.9))
    # detection path
    ax.text(11.9, 3.8, "Detection path", fontsize=8.5, fontweight="bold", color=ORANGE, ha="right")
    box(ax, 0.1, 2.2, 2.3, 1.3, "Image loader\n(files or folders)")
    box(ax, 3.1, 2.2, 2.6, 1.3, "Steganalysis\nchi-square (PoV)\nRS analysis, alpha check")
    box(ax, 6.4, 2.2, 2.6, 1.3, "Decision\nthreshold on RS\nestimate (calibrated)")
    box(ax, 9.6, 2.2, 2.3, 1.3, "Report writer\nHTML / JSON / CSV")
    for x0, x1 in ((2.4, 3.1), (5.7, 6.4), (9.0, 9.6)):
        arrow(ax, (x0, 2.85), (x1, 2.85))
    # shared
    box(ax, 0.1, 0.3, 5.6, 1.0, "Shared: error classes,\nmetrics (PSNR, MSE, LSB plane)", fill="#fafafa", fs=7.5)
    box(ax, 6.4, 0.3, 5.5, 1.0, "Storage: no database; the 37-byte\nheader lives inside the stego image", fill="#fafafa", fs=7.5)
    for xx in (1.25, 4.4, 7.7):
        arrow(ax, (xx, 7.0), (xx, 6.2), color="#9aa7b8")
    save(fig, "fig01_architecture.png")


def fig_dataflow():
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.2, 9.55, "Embedding", fontsize=9, fontweight="bold", color=BLUE)
    ax.text(6.4, 9.55, "Extraction", fontsize=9, fontweight="bold", color=ORANGE)
    emb = ["1  Load cover, check size\nand mode",
           "2  Random salt (16 B) and\nnonce (12 B)",
           "3  Argon2id(password, salt)\n-> HKDF -> enc key | scatter key",
           "4  AES-256-GCM encrypt,\nAAD = 37-byte header",
           "5  Pick positions:\nsequential or keyed permutation",
           "6  Replace LSBs: header first,\nthen ciphertext + tag",
           "7  Save as PNG\n(refuse to overwrite)"]
    ext = ["1  Load image", "2  Read first 296 LSBs = header;\nvalidate version, flags, KDF cost, length",
           "3  Argon2id + HKDF with salt\nfrom the header", "4  Recompute positions\n(same permutation)",
           "5  Read ciphertext + tag bits", "6  AES-256-GCM verify and decrypt",
           "7  Message  or  one generic error"]
    h, gap, y0 = 0.95, 0.45, 8.35
    for i, (a, b) in enumerate(zip(emb, ext)):
        y = y0 - i * (h + gap)
        box(ax, 0.2, y, 5.4, h, a, fs=7.6)
        box(ax, 6.4, y, 5.4, h, b, fs=7.6, fill="#fdf3ee", edge="#efc9b6")
        if i < len(emb) - 1:
            arrow(ax, (2.9, y), (2.9, y - gap))
            arrow(ax, (9.1, y), (9.1, y - gap))
    ax.set_ylim(-0.4, 10)
    save(fig, "fig02_dataflow.png")


def fig_frame():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fields = [("ver", 3), ("flg", 3), ("t", 2.5), ("m", 2.5), ("p", 2.5), ("salt (16 B)", 13), ("nonce (12 B)", 13.5), ("len (4)", 8)]
    x = 2
    ax.text(2, 9.3, "Header: 37 bytes (296 samples), always at the start, all fields authenticated as AAD", fontsize=8, fontweight="bold")
    for name, w in fields:
        ax.add_patch(Rectangle((x, 6.3), w, 1.6, fc=PANEL, ec=EDGE, lw=0.8))
        ax.text(x + w / 2, 7.1, name, ha="center", va="center", fontsize=6.6)
        x += w
    hdr_end = x
    ax.text(2, 5.5, "ver = format version, flg = flags (scatter), t / m / p = Argon2id passes, log2(memory), lanes", fontsize=7, color=INK2)
    ax.add_patch(Rectangle((hdr_end + 2, 6.3), 98 - hdr_end - 2, 1.6, fc="#e3f0ff", ec=BLUE, lw=0.9))
    ax.text((hdr_end + 2 + 98) / 2, 7.1, "ciphertext  (message + 16-byte GCM tag)", ha="center", va="center", fontsize=8)
    ax.text(40, 9.3, "", fontsize=8)
    ax.text(hdr_end + 2, 8.25, "Body: n bits at sequential or key-selected positions", fontsize=7.5, color=INK2)
    # sample stream
    ax.text(2, 4.4, "Colour samples in reading order (R G B R G B ...), 1 bit per sample", fontsize=8, fontweight="bold")
    rng = np.random.default_rng(4)
    for row, (title, mode) in enumerate((("sequential", "seq"), ("scatter", "sca"))):
        y = 2.7 - row * 1.6
        ax.text(2, y + 0.45, title, fontsize=7.5, va="center", color=INK2)
        n = 50
        for i in range(n):
            ax.add_patch(Rectangle((20 + i * 1.56, y), 1.4, 0.9, fc="#f0f0f0", ec="#d9d9d9", lw=0.4))
        for i in range(8):
            ax.add_patch(Rectangle((20 + i * 1.56, y), 1.4, 0.9, fc=ORANGE, ec="none"))
        body = range(8, 8 + 22) if mode == "seq" else sorted(rng.choice(np.arange(8, n), 22, replace=False))
        for i in body:
            ax.add_patch(Rectangle((20 + i * 1.56, y), 1.4, 0.9, fc=BLUE, ec="none"))
    ax.add_patch(Rectangle((20, -0.55), 1.4, 0.7, fc=ORANGE, ec="none"))
    ax.text(22, -0.2, "header bit", fontsize=7, va="center")
    ax.add_patch(Rectangle((40, -0.55), 1.4, 0.7, fc=BLUE, ec="none"))
    ax.text(42, -0.2, "ciphertext bit", fontsize=7, va="center")
    ax.add_patch(Rectangle((62, -0.55), 1.4, 0.7, fc="#f0f0f0", ec="#d9d9d9", lw=0.4))
    ax.text(64, -0.2, "unchanged sample", fontsize=7, va="center")
    ax.set_ylim(-1, 10)
    save(fig, "fig03_frame.png")


# ---------------------------------------------------------------- image figure
def fig_visual():
    d = RES / "demo"
    names = [("cover.png", "Cover"), ("stego_sequential.png", "Stego, sequential, 50% full"),
             ("stego_scatter.png", "Stego, scatter, 50% full")]
    planes = [("lsbplane_cover.png", "LSB plane of cover (red channel)"), ("lsbplane_seq.png", "LSB plane, sequential"),
              ("lsbplane_scatter.png", "LSB plane, scatter")]
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.5))
    for ax, (f, t) in zip(axes[0], names):
        ax.imshow(Image.open(d / f))
        ax.set_title(t, fontsize=7.5, fontweight="normal")
    for ax, (f, t) in zip(axes[1], planes):
        ax.imshow(Image.open(d / f), cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=7.5, fontweight="normal")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(h_pad=0.8, w_pad=0.4)
    save(fig, "fig04_visual.png")


def fig_chi_curve():
    df = pd.read_csv(RES / "chi_progressive_demo.csv")
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    cols = {"clean": INK2, "sequential": BLUE, "scatter": ORANGE}
    for name, g in df.groupby("image"):
        ax.plot(g.frac, g.p, color=cols[name], lw=1.8, marker="o", ms=3, markeredgecolor="white", markeredgewidth=0.6)
    ax.axvline(0.5, color="#bbbbbb", lw=0.9)
    ax.text(0.57, 0.62, "end of the\nembedded prefix\n(50% of the stream)", fontsize=7.5, color=INK2, va="center")
    label(ax, 0.2, 0.92, "sequential, 50% full", BLUE)
    label(ax, 0.2, 0.30, "scatter, 50% full", ORANGE, ha="left")
    label(ax, 0.62, 0.035, "clean cover", INK2, ha="left")
    ax.set_xlabel("fraction of the sample stream analysed (prefix length / total)")
    ax.set_ylabel("chi-square p-value")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(0, 1.02)
    style(ax)
    save(fig, "fig05_chi_curve.png")


# ---------------------------------------------------------------- results
def fig_quality():
    imp = pd.read_csv(RES / "imperceptibility.csv")
    g = imp.groupby("rate").agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"), psnr_min=("psnr_min", "min")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax = axes[0]
    r = np.linspace(0.01, 1.0, 100)
    ax.plot(r, 10 * np.log10(255 ** 2 / (r / 2)), color="#bbbbbb", lw=1.2)
    ax.plot(g.rate, g.psnr, color=BLUE, lw=1.8, marker="o", ms=4, markeredgecolor="white")
    ax.set_xscale("log")
    ax.set_xlabel("embedding rate (bits per sample)")
    ax.set_ylabel("PSNR (dB)")
    ax.text(0.97, 0.93, "measured (blue) = theory (grey)", transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            fontweight="bold", color=BLUE)
    ax.annotate(f"{g.psnr.iloc[-1]:.1f} dB at full capacity", (1.0, g.psnr.iloc[-1]), (0.012, 54.0), fontsize=7.5, color=INK,
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    style(ax)
    ax = axes[1]
    ax.plot(g.rate, g.ssim, color=BLUE, lw=1.8, marker="o", ms=4, markeredgecolor="white")
    ax.set_xscale("log")
    ax.set_xlabel("embedding rate (bits per sample)")
    ax.set_ylabel("SSIM")
    ax.set_ylim(0.99, 1.0005)
    style(ax)
    fig.tight_layout(w_pad=2)
    save(fig, "fig06_quality.png")


def fig_rs_estimate():
    df = pd.read_csv(RES / "features.csv")
    s = df[(df.cls == "stego") & (df.rate <= 0.75)]
    clean = df[df.cls == "clean"].rs
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot([0, 0.8], [0, 0.8], color="#bbbbbb", lw=1)
    for mode, col, dx in (("sequential", BLUE, 0.985), ("scatter", ORANGE, 1.015)):
        g = s[s["mode"] == mode].groupby("rate").rs
        med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
        x = med.index.values * dx
        ax.vlines(x, q1.values, q3.values, color=col, lw=2.2)
        ax.plot(x, med.values, "o", color=col, ms=4.5, markeredgecolor="white", markeredgewidth=0.7)
    ax.axhline(0.1, color=INK2, lw=0.9)
    ax.text(0.79, 0.115, "decision threshold 0.10", fontsize=7.5, color=INK2, ha="right")
    label(ax, 0.5, 0.2, "sequential", BLUE, ha="right")
    label(ax, 0.68, 0.43, "scatter", ORANGE, ha="right")
    ax.text(0.5, 0.78, "perfect estimate", fontsize=7.5, color="#999999", rotation=33, ha="center")
    ax.set_xlabel("true embedding rate (bits per sample)")
    ax.set_ylabel("RS estimate of rate")
    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.15, 0.9)
    ax.text(0.79, -0.12, f"clean covers: median {clean.median():.2f}, 5-95%: {clean.quantile(.05):.2f} to {clean.quantile(.95):.2f}",
            fontsize=7.5, color=INK2, ha="right")
    style(ax)
    save(fig, "fig07_rs_estimate.png")


def fig_auc():
    df = pd.read_csv(RES / "detection_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, mode in zip(axes, ("sequential", "scatter")):
        for name, col in (("RS analysis", BLUE), ("Chi-square (progressive p)", ORANGE), ("Chi-square (global p)", AQUA)):
            g = df[(df["mode"] == mode) & (df.method == name)]
            ax.plot(g.rate, g.auc, color=col, lw=1.8, marker="o", ms=3.5, markeredgecolor="white", markeredgewidth=0.6)
        ax.axhline(0.5, color="#bbbbbb", lw=0.9)
        ax.set_xscale("log")
        ax.set_title(f"{mode.capitalize()} embedding", fontsize=8.5)
        ax.set_xlabel("embedding rate (bits per sample)")
        ax.set_ylim(0.45, 1.02)
        style(ax)
    axes[0].set_ylabel("ROC AUC (260 clean covers)")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=BLUE, lw=2, marker="o", ms=4, label="RS analysis"),
               Line2D([0], [0], color=ORANGE, lw=2, marker="o", ms=4, label="chi-square, prefix windows"),
               Line2D([0], [0], color=AQUA, lw=2, marker="o", ms=4, label="chi-square, whole image")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.09))
    for ax in axes:
        ax.text(0.012, 0.47, "chance level", fontsize=7, color="#999999")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig08_auc.png")


def fig_tpr():
    r = pd.read_csv(RES / "loso_rules.csv")
    th = json.loads((RES / "thresholds.json").read_text())
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for mode, col in (("sequential", BLUE), ("scatter", ORANGE)):
        g = r[(r.rule == "RS analysis") & (r["mode"] == mode)]
        ax.plot(g.rate, g.tpr, color=col, lw=1.8, marker="o", ms=4, markeredgecolor="white")
    fpr = th["loso_fpr"]
    ax.axhline(fpr, color=INK2, lw=0.9)
    ax.text(1.05, fpr + 0.025, f"false-positive rate on clean covers: {100 * fpr:.1f}%", fontsize=7.5, color=INK2, ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("embedding rate (bits per sample)")
    ax.set_ylabel("detection rate (held-out sources)")
    ax.set_ylim(-0.02, 1.05)
    label(ax, 0.095, 0.72, "scatter", ORANGE, ha="right")
    label(ax, 0.3, 0.3, "sequential", BLUE, ha="right")
    style(ax)
    save(fig, "fig09_tpr.png")


def fig_roc():
    c = pd.read_csv(RES / "roc_curves.csv")
    fig, axes = plt.subplots(2, 2, figsize=(5.8, 5.2), sharex=True, sharey=True)
    for i, rate in enumerate((0.1, 0.5)):
        for j, mode in enumerate(("sequential", "scatter")):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color="#cccccc", lw=0.9)
            for name, col in (("RS analysis", BLUE), ("Chi-square (progressive p)", ORANGE)):
                g = c[(c.rate == rate) & (c["mode"] == mode) & (c.method == name)].sort_values(["fpr", "tpr"])
                ax.step(g.fpr, g.tpr, where="post", color=col, lw=1.7)
            ax.set_title(f"{mode}, rate {rate}", fontsize=8, fontweight="normal")
            style(ax, "both")
            if i == 0 and j == 0:
                label(ax, 0.14, 0.55, "RS", BLUE)
                label(ax, 0.5, 0.3, "chi-square", ORANGE)
            if i == 1:
                ax.set_xlabel("false-positive rate")
            if j == 0:
                ax.set_ylabel("true-positive rate")
    fig.tight_layout()
    save(fig, "fig10_roc.png")


def fig_sources():
    cs = pd.read_csv(RES / "clean_stats_by_source.csv").sort_values("chi_glob_z_median")
    fp = pd.read_csv(RES / "loso_fpr_by_source.csv").query("rule=='RS analysis'").set_index("source").fpr
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.4), sharey=True)
    ax = axes[0]
    ax.barh(cs.source, cs.chi_glob_z_median, color=BLUE, height=0.55)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("chi-square z (median)")
    ax.text(0.97, 0.03, "z near 0: value pairs already\nbalanced, a clean cover looks\n\"embedded\"", transform=ax.transAxes,
            fontsize=7, color=INK2, ha="right", va="bottom")
    style(ax, "x")
    ax = axes[1]
    y = np.arange(len(cs))
    ax.hlines(y, cs.rs_min, cs.rs_max, color=BLUE, lw=2.2)
    ax.plot(cs.rs_median, y, "o", color="white", ms=4.5, markeredgecolor=BLUE, markeredgewidth=1.4)
    ax.axvline(th_rs(), color=INK2, lw=0.9)
    ax.text(th_rs() + 0.01, len(cs) - 0.6, "threshold", fontsize=7.5, color=INK2)
    for yi, s in zip(y, cs.source):
        v = fp.get(s, 0)
        if v > 0:
            ax.text(0.36, yi, f"{100 * v:.0f}% flagged", fontsize=7, color=INK, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(cs.source)
    ax.set_xlabel("RS estimate (min, median, max)")
    ax.set_xlim(-0.6, 0.6)
    style(ax, "x")
    fig.tight_layout(w_pad=1)
    save(fig, "fig11_sources.png")


def th_rs():
    return json.loads((RES / "thresholds.json").read_text())["rs_p"]


def fig_size():
    d = pd.read_csv(RES / "size_effect.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), sharey=True)
    for ax, rate in zip(axes, (0.1, 0.5)):
        sub = d[d.rate == rate]
        rs = sub[sub.method == "RS analysis"].groupby("size").auc.mean()
        cs = sub[(sub.method != "RS analysis") & (sub["mode"] == "sequential")].set_index("size").auc
        cc = sub[(sub.method != "RS analysis") & (sub["mode"] == "scatter")].set_index("size").auc
        for ser, col in ((rs, BLUE), (cs, ORANGE), (cc, AQUA)):
            ax.plot(range(len(ser)), ser.values, color=col, lw=1.8, marker="o", ms=4, markeredgecolor="white")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["128x128", "256x256", "512x512"])
        ax.set_title(f"rate {rate}", fontsize=8.5)
        ax.set_ylim(0.45, 1.03)
        style(ax)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c, lw=1.8, marker="o", ms=4, markeredgecolor="white") for c in (BLUE, ORANGE, AQUA)]
    fig.legend(hs, ["RS analysis (both modes)", "chi-square, sequential", "chi-square, scatter"],
               loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    axes[0].set_ylabel("ROC AUC")
    fig.tight_layout(w_pad=1, rect=(0, 0.08, 1, 1))
    save(fig, "fig12_size.png")


def fig_perf():
    p = pd.read_csv(RES / "performance.csv")
    num = p[pd.to_numeric(p["size"], errors="coerce").notna()].copy()
    num["size"] = num["size"].astype(int)
    num["mp"] = num["size"] ** 2 / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ax = axes[0]
    for op, col, nm in (("embed (scatter)", BLUE, "embed, scatter"), ("extract (scatter)", ORANGE, "extract, scatter"), ("detect", AQUA, "detect")):
        g = num[num.op == op]
        ax.plot(g.mp, g.seconds, color=col, lw=1.8, marker="o", ms=4, markeredgecolor="white")
        label(ax, g.mp.iloc[-1] - 0.1, g.seconds.iloc[-1] + (0.12 if op == "embed (scatter)" else (-0.2 if op == "extract (scatter)" else 0.12)),
              nm, col, ha="right", fontsize=7.5)
    ax.set_xlabel("image size (megapixels, RGB)")
    ax.set_ylabel("wall time of one CLI call (s)")
    ax.set_ylim(0, None)
    style(ax)
    ax = axes[1]
    for op, col in (("embed (scatter)", BLUE), ("extract (scatter)", ORANGE), ("detect", AQUA)):
        g = num[num.op == op]
        ax.plot(g.mp, g.peak_rss_mb, color=col, lw=1.8, marker="o", ms=4, markeredgecolor="white")
    ax.set_xlabel("image size (megapixels, RGB)")
    ax.set_ylabel("peak memory (MiB)")
    ax.set_ylim(0, None)
    style(ax)
    fig.tight_layout(w_pad=2)
    save(fig, "fig13_performance.png")


if __name__ == "__main__":
    fig_architecture()
    fig_dataflow()
    fig_frame()
    fig_visual()
    fig_chi_curve()
    fig_quality()
    fig_rs_estimate()
    fig_auc()
    fig_tpr()
    fig_roc()
    fig_sources()
    fig_size()
    if (RES / "performance.csv").exists():
        fig_perf()
