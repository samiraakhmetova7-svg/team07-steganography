"""Reproduces every number in report section 5.9.

    python experiments/run_experiments.py features calibrate evaluate
    python experiments/run_experiments.py correctness performance compare demo
    python experiments/run_experiments.py all

Outputs go to results/*.csv|json (and results/demo/ for illustration images).
Everything is seeded; the covers are public-domain sample images (corpus.py).
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import corpus  # noqa: E402
import stegtool as st  # noqa: E402
from stegtool import crypto, imageio, lsb, metrics  # noqa: E402
from stegtool import steganalysis as sa  # noqa: E402
from stegtool.crypto import KdfParams  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
FAST = KdfParams.fast_for_tests()
RATES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
MODES = [lsb.SEQUENTIAL, lsb.SCATTER]
PW = "experiment-password-not-a-real-secret"
HEADER_AND_TAG = crypto.HEADER_LEN + crypto.TAG_LEN


def n_samples(arr: np.ndarray) -> int:
    return arr.shape[0] * arr.shape[1] * lsb.used_channels(arr)


def payload_len(arr: np.ndarray, rate: float) -> int:
    """Bytes of plaintext so that header+ciphertext occupy `rate` bits per sample."""
    return int(min(lsb.capacity_bytes(arr), max(1, round(rate * n_samples(arr) / 8) - HEADER_AND_TAG)))


def feats(arr: np.ndarray) -> dict:
    flat = sa._informative(arr)
    prog = sa.chi_square_progressive(flat)
    ok = [r for r in prog if not np.isnan(r.p_value)]
    best = max(ok, key=lambda r: r.p_value)
    rs, _ = sa.rs_analysis(arr)
    return dict(chi_best_p=best.p_value, chi_best_win=best.n, chi_glob_p=prog[-1].p_value,
                chi_glob_z=prog[-1].z, chi_step=sa.chi_step_score(prog), rs=rs, rs_eff=sa.rs_effective(rs))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=None if a.ndim == 2 else 2, data_range=255))


# --------------------------------------------------------------------------- features
def _cover_job(args):
    split, idx, cover = args
    rng = np.random.default_rng(corpus.SEED + 1000 + idx)
    rows = []
    base = dict(split=split, cid=cover.cid, source=cover.source, kind=cover.kind)
    rows.append({**base, "cls": "clean", "mode": "-", "rate": 0.0, **feats(cover.array)})
    for mode in MODES:
        for rate in RATES:
            n = payload_len(cover.array, rate)
            s = st.embed(cover.array, rng.bytes(n), PW, mode=mode, kdf=FAST)
            rows.append({**base, "cls": "stego", "mode": mode, "rate": rate, "n_bytes": n,
                         **feats(s), "psnr": metrics.psnr(cover.array, s), "ssim": ssim(cover.array, s),
                         "changed": metrics.changed_fraction(cover.array, s),
                         "maxdiff": metrics.max_abs_diff(cover.array, s)})
    return rows


def stage_features():
    jobs = []
    for split, names in (("calibration", corpus.CALIBRATION), ("test", corpus.TEST)):
        for i, c in enumerate(corpus.make_covers(names)):
            jobs.append((split, i, c))
    print(f"[features] {len(jobs)} covers x {len(MODES) * len(RATES)} stego variants")
    with Pool(2) as pool:
        out = pool.map(_cover_job, jobs, chunksize=4)
    df = pd.DataFrame([r for rows in out for r in rows])
    df.to_csv(RES / "features.csv", index=False)
    print(df.groupby(["split", "cls"]).size())


# --------------------------------------------------------------------------- calibration (leave-one-source-out)
RS_GRID = [round(x, 3) for x in np.arange(0.02, 0.2001, 0.01)]
CHI_GRID = [0.5, 0.9, 0.99, 0.999, 1.01]
STEP_GRID = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.01]
RULES = {  # name -> (use RS, use chi best-p, use chi step)
    "RS analysis": (True, False, False),
    "Chi-square (progressive p)": (False, True, False),
    "Chi-square (p-value drop)": (False, False, True),
    "RS OR chi-square p": (True, True, False),
}
MIN_RATE_FOR_FIT = 0.05


def _flag(d: pd.DataFrame, rule, a, b, c) -> pd.Series:
    f = np.zeros(len(d), dtype=bool)
    if rule[0]:
        f |= (d.rs_eff >= a).values
    if rule[1]:
        f |= (d.chi_best_p >= b).values
    if rule[2]:
        f |= (d.chi_step >= c).values
    return pd.Series(f, index=d.index)


def _fit(train: pd.DataFrame, rule):
    clean = train[train.cls == "clean"]
    stego = train[(train.cls == "stego") & (train.rate >= MIN_RATE_FOR_FIT)]
    best = None
    for a in (RS_GRID if rule[0] else [9]):
        for b in (CHI_GRID if rule[1] else [9]):
            for c in (STEP_GRID if rule[2] else [9]):
                fpr = float(_flag(clean, rule, a, b, c).mean())
                if fpr > 0.05:
                    continue
                tpr = float(stego.assign(f=_flag(stego, rule, a, b, c)).groupby(["mode", "rate"]).f.mean().mean())
                key = (round(tpr, 4), -fpr)
                if best is None or key > best[0]:
                    best = (key, a, b, c)
    return best


def stage_calibrate():
    """Thresholds are chosen so that FPR <= 5% on the training sources and tested on a held-out source."""
    df = pd.read_csv(RES / "features.csv")
    sources = sorted(df.source.unique())
    rows, fpr_rows, final = [], [], {}
    for name, rule in RULES.items():
        fl = pd.Series(False, index=df.index)
        for s in sources:
            best = _fit(df[df.source != s], rule)
            te = df[df.source == s]
            if best is None:            # no threshold reaches FPR <= 5%: the rule never fires
                fl[te.index] = False
                continue
            _, a, b, c = best
            fl[te.index] = _flag(te, rule, a, b, c)
        clean = df[df.cls == "clean"]
        stego = df[df.cls == "stego"]
        for (mode, rate), g in stego.groupby(["mode", "rate"]):
            rows.append(dict(rule=name, mode=mode, rate=rate, tpr=float(fl[g.index].mean()),
                             fpr=float(fl[clean.index].mean())))
        for s in sources:
            idx = clean[clean.source == s].index
            fpr_rows.append(dict(rule=name, source=s, fpr=float(fl[idx].mean())))
        best_all = _fit(df, rule)
        final[name] = None if best_all is None else dict(rs_p=best_all[1], chi_p=best_all[2], step=best_all[3],
                                                         in_sample_mean_tpr=best_all[0][0], in_sample_fpr=-best_all[0][1])
    pd.DataFrame(rows).to_csv(RES / "loso_rules.csv", index=False)
    pd.DataFrame(fpr_rows).to_csv(RES / "loso_fpr_by_source.csv", index=False)
    rs = final["RS analysis"]
    loso = pd.DataFrame(rows).query("rule=='RS analysis'")
    out = dict(rs_p=float(rs["rs_p"]), in_sample_fpr=float(rs["in_sample_fpr"]),
               loso_fpr=float(loso.fpr.iloc[0]), loso_mean_tpr_rate_ge_0_05=float(loso[loso.rate >= 0.05].tpr.mean()),
               n_clean=int((df.cls == "clean").sum()), n_sources=len(sources),
               constraint="FPR <= 5% on the training sources; evaluated leave-one-source-out", all_rules=final)
    (RES / "thresholds.json").write_text(json.dumps(out, indent=2))
    print("[calibrate]", json.dumps({k: v for k, v in out.items() if k != "all_rules"}))
    print(pd.DataFrame(rows).pivot_table(index=["rule", "mode"], columns="rate", values="tpr").round(2).to_string())


# --------------------------------------------------------------------------- threshold-free evaluation
def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    x = np.r_[neg, pos]
    r = rankdata(x)
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def roc(neg: np.ndarray, pos: np.ndarray):
    thr = np.unique(np.r_[neg, pos, np.inf])[::-1]
    return [(float((neg >= t).mean()), float((pos >= t).mean())) for t in thr]


def stage_evaluate():
    df = pd.read_csv(RES / "features.csv")
    clean, stego = df[df.cls == "clean"], df[df.cls == "stego"]
    score = {"Chi-square (progressive p)": "chi_best_p", "Chi-square (global p)": "chi_glob_p",
             "Chi-square (p-value drop)": "chi_step", "RS analysis": "rs_eff"}
    rows, curves = [], []
    for mode in MODES:
        for rate in RATES:
            s = stego[(stego["mode"] == mode) & (stego.rate == rate)]
            for name, col in score.items():
                neg, pos = clean[col].fillna(0).values, s[col].fillna(0).values
                thr5 = np.quantile(neg, 0.95)
                rows.append(dict(method=name, mode=mode, rate=rate, auc=auc(neg, pos),
                                 tpr_at_5pct_fpr=float((pos > thr5).mean())))
                if rate in (0.1, 0.5) and name in ("Chi-square (progressive p)", "RS analysis"):
                    curves += [dict(method=name, mode=mode, rate=rate, fpr=f, tpr=t) for f, t in roc(neg, pos)]
    pd.DataFrame(rows).to_csv(RES / "detection_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(RES / "roc_curves.csv", index=False)
    cs = clean.groupby("source").agg(kind=("kind", "first"), n=("cid", "size"), rs_median=("rs", "median"),
                                     rs_max=("rs", "max"), rs_min=("rs", "min"), chi_glob_z_median=("chi_glob_z", "median"),
                                     chi_best_p_median=("chi_best_p", "median")).reset_index()
    cs.to_csv(RES / "clean_stats_by_source.csv", index=False)
    imp = stego.groupby(["mode", "rate"]).agg(
        psnr=("psnr", "mean"), psnr_min=("psnr", "min"), ssim=("ssim", "mean"), ssim_min=("ssim", "min"),
        changed=("changed", "mean"), maxdiff=("maxdiff", "max")).reset_index()
    imp.to_csv(RES / "imperceptibility.csv", index=False)
    print("[evaluate] clean covers:", len(clean), " stego:", len(stego))
    print(pd.DataFrame(rows).pivot_table(index=["method", "mode"], columns="rate", values="auc").round(2).to_string())


# --------------------------------------------------------------------------- effect of image size
def stage_size():
    th = json.loads((RES / "thresholds.json").read_text())
    names = ["astronaut", "camera", "brick", "grass", "gravel", "immunohistochemistry", "retina", "hubble_deep_field", "cell"]
    rows = []
    for size in (128, 256, 512):
        covers = corpus.make_covers(names, crops=8, size=size, seed=corpus.SEED + size)
        rng = np.random.default_rng(size)
        for c in covers:
            rows.append(dict(size=size, cid=c.cid, source=c.source, cls="clean", mode="-", rate=0.0, **feats(c.array)))
            for mode in MODES:
                for rate in (0.1, 0.5):
                    s = st.embed(c.array, rng.bytes(payload_len(c.array, rate)), PW, mode=mode, kdf=FAST)
                    rows.append(dict(size=size, cid=c.cid, source=c.source, cls="stego", mode=mode, rate=rate, **feats(s)))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "size_features.csv", index=False)
    out = []
    for size, g in df.groupby("size"):
        clean = g[g.cls == "clean"]
        for (mode, rate), s in g[g.cls == "stego"].groupby(["mode", "rate"]):
            for name, col in (("Chi-square (progressive p)", "chi_best_p"), ("RS analysis", "rs_eff")):
                out.append(dict(size=size, mode=mode, rate=rate, method=name,
                                auc=auc(clean[col].fillna(0).values, s[col].fillna(0).values)))
    pd.DataFrame(out).to_csv(RES / "size_effect.csv", index=False)
    print(pd.DataFrame(out).pivot_table(index=["method", "mode", "rate"], columns="size", values="auc").round(2).to_string())


# --------------------------------------------------------------------------- correctness / security
def _positions(stego: np.ndarray, password: str) -> np.ndarray:
    flat = lsb._flat(stego)
    hdr = crypto.Header.unpack(lsb._to_bytes(flat[:lsb.HEADER_BITS] & 1))
    keys = crypto.derive_keys(password, hdr.salt, hdr.kdf)
    return lsb._body_positions(flat.size, hdr.ct_len * 8, hdr.scatter, keys.scatter)


def _flip(stego: np.ndarray, pos: int) -> np.ndarray:
    flat = lsb._flat(stego)
    flat[pos] ^= 1
    return lsb._merge(stego, flat)


def _fails(stego: np.ndarray, password: str) -> bool:
    try:
        lsb.extract(stego, password)
        return False
    except st.ExtractionError:
        return True


def stage_correctness():
    covers = corpus.make_covers(corpus.CALIBRATION) + corpus.make_covers(corpus.TEST)
    rng = np.random.default_rng(99)
    rt = dict(trials=0, ok=0, cover_untouched=0, maxdiff_le1=0)
    sec = dict(trials=0, wrong_pw_rejected=0, body_flip_rejected=0, header_flip_rejected=0,
               clean_cover_rejected=0, wrong_data_accepted=0)
    for c in covers:
        cap = lsb.capacity_bytes(c.array)
        for mode in MODES:
            for n in sorted({1, min(100, cap), cap // 2, cap}):
                msg = rng.bytes(n)
                orig = c.array.copy()
                s = lsb.embed(c.array, msg, PW, mode=mode, kdf=FAST)
                rt["trials"] += 1
                rt["ok"] += int(lsb.extract(s, PW) == msg)
                rt["cover_untouched"] += int(np.array_equal(orig, c.array))
                rt["maxdiff_le1"] += int(metrics.max_abs_diff(orig, s) <= 1)
            # security trials with a mid-size message
            msg = rng.bytes(max(1, cap // 4))
            s = lsb.embed(c.array, msg, PW, mode=mode, kdf=FAST)
            pos = _positions(s, PW)
            sec["trials"] += 1
            sec["wrong_pw_rejected"] += int(_fails(s, PW + "x"))
            sec["body_flip_rejected"] += int(_fails(_flip(s, int(rng.choice(pos))), PW))
            sec["header_flip_rejected"] += int(_fails(_flip(s, int(rng.integers(0, lsb.HEADER_BITS))), PW))
            sec["clean_cover_rejected"] += int(_fails(c.array, PW))
            for variant in (s, _flip(s, int(rng.choice(pos)))):
                try:
                    got = lsb.extract(variant, PW)
                    sec["wrong_data_accepted"] += int(got != msg)
                except st.ExtractionError:
                    pass
    out = dict(round_trip=rt, security=sec, n_covers=len(covers))
    (RES / "correctness.json").write_text(json.dumps(out, indent=2))
    print("[correctness]", json.dumps(out, indent=1))


# --------------------------------------------------------------------------- performance
def _run_cli(args: list[str], env=None) -> tuple[float, float]:
    cmd = [sys.executable, "-m", "stegtool", *args]
    e = {"PYTHONPATH": str(ROOT / "src"), **(env or {})}
    out = subprocess.run([sys.executable, str(ROOT / "experiments" / "_measure.py"), json.dumps(cmd), json.dumps(e)],
                         capture_output=True, text=True, check=True).stdout
    r = json.loads(out)
    if r["code"] not in (0, 3):
        raise RuntimeError(f"command failed: {args}")
    return r["seconds"], r["rss_mb"]


def stage_performance():
    from PIL import Image
    base = corpus.load_source("astronaut")
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pw = td / "pw.txt"
        pw.write_text("benchmark-password\n")
        msg = td / "msg.bin"
        msg.write_bytes(os.urandom(1024))
        rows.append(dict(size="startup", op="--version", seconds=np.median([_run_cli(["--version"])[0] for _ in range(5)]),
                         peak_rss_mb=_run_cli(["--version"])[1], megapixels=0))
        for size in (256, 512, 1024, 2048):
            cover = td / f"c{size}.png"
            Image.fromarray(base).resize((size, size), Image.BICUBIC).save(cover)
            for mode in MODES:
                stego = td / f"s{size}_{mode}.png"
                ts = []
                for _ in range(3):
                    if stego.exists():
                        stego.unlink()
                    ts.append(_run_cli(["embed", "-i", str(cover), "-o", str(stego), "-f", str(msg),
                                        "--mode", mode, "--password-file", str(pw)]))
                rows.append(dict(size=size, op=f"embed ({mode})", seconds=float(np.median([t[0] for t in ts])),
                                 peak_rss_mb=max(t[1] for t in ts), megapixels=size * size / 1e6))
                ts = [_run_cli(["extract", "-i", str(stego), "-o", str(td / "out.bin"), "--force",
                                "--password-file", str(pw)]) for _ in range(3)]
                rows.append(dict(size=size, op=f"extract ({mode})", seconds=float(np.median([t[0] for t in ts])),
                                 peak_rss_mb=max(t[1] for t in ts), megapixels=size * size / 1e6))
            ts = [_run_cli(["detect", str(cover)]) for _ in range(3)]
            rows.append(dict(size=size, op="detect", seconds=float(np.median([t[0] for t in ts])),
                             peak_rss_mb=max(t[1] for t in ts), megapixels=size * size / 1e6))
        # KDF alone
        kd = []
        for _ in range(5):
            t0 = time.perf_counter()
            crypto.derive_keys("pw", bytes(16), crypto.DEFAULT_KDF)
            kd.append(time.perf_counter() - t0)
        rows.append(dict(size="kdf", op="Argon2id 64 MiB, t=3, p=4", seconds=float(np.median(kd)), peak_rss_mb=np.nan, megapixels=0))
        # many-file scan
        files = []
        for i, c in enumerate(corpus.make_covers(corpus.TEST, crops=5)):
            p = td / f"scan{i:03d}.png"
            Image.fromarray(c.array).save(p)
            files.append(p)
        t0 = time.perf_counter()
        _run_cli(["detect", str(td), "--report", str(td / "r.html")])
        rows.append(dict(size="scan", op=f"detect folder ({len(files) + 8} images 256x256)",
                         seconds=time.perf_counter() - t0, peak_rss_mb=np.nan, megapixels=0))
    pd.DataFrame(rows).to_csv(RES / "performance.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


# --------------------------------------------------------------------------- comparison with an existing tool
def stage_compare():
    from stegano import lsb as slsb
    from stegano.lsb import generators
    from PIL import Image
    th = json.loads((RES / "thresholds.json").read_text())
    covers = [c for c in corpus.make_covers(corpus.TEST, crops=10) if c.kind == "rgb"]
    rng = np.random.default_rng(5)
    alphabet = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,", dtype=np.uint8)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for c in covers:
            cp = td / "c.png"
            Image.fromarray(c.array).save(cp)
            for rate in (0.05, 0.25):
                n = payload_len(c.array, rate)
                text = alphabet[rng.integers(0, len(alphabet), n)].tobytes().decode()
                variants = {}
                t0 = time.perf_counter()
                v = np.array(slsb.hide(str(cp), text))
                variants["stegano LSB (sequential, no encryption)"] = (v, time.perf_counter() - t0)
                if rate == 0.05:
                    try:
                        t0 = time.perf_counter()
                        v = np.array(slsb.hide(str(cp), text[:600], generator=generators.eratosthenes()))
                        variants["stegano LSB (prime positions, no encryption)"] = (v, time.perf_counter() - t0)
                    except Exception:
                        pass
                for mode in MODES:
                    t0 = time.perf_counter()
                    v = lsb.embed(c.array, text.encode(), PW, mode=mode, kdf=FAST)
                    variants[f"stegtool {mode} (AES-256-GCM)"] = (v, time.perf_counter() - t0)
                for name, (arr, dt) in variants.items():
                    f = feats(arr)
                    readable = False
                    if name.startswith("stegano LSB (sequential"):
                        sp = td / "s.png"
                        Image.fromarray(arr).save(sp)
                        try:
                            readable = slsb.reveal(str(sp)) is not None
                        except Exception:
                            readable = False
                    elif name.startswith("stegano"):
                        readable = True
                    rows.append(dict(cid=c.cid, source=c.source, rate=rate, tool=name, psnr=metrics.psnr(c.array, arr),
                                     changed=metrics.changed_fraction(c.array, arr), seconds=dt,
                                     rs=f["rs"], chi_best_p=f["chi_best_p"],
                                     flag_rs=f["rs_eff"] >= th["rs_p"], flag_chi=False,
                                     readable_without_key=readable))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "comparison_raw.csv", index=False)
    summ = df.groupby(["rate", "tool"]).agg(n=("cid", "size"), psnr=("psnr", "mean"), changed=("changed", "mean"),
                                           seconds=("seconds", "median"), rs_mean=("rs", "mean"),
                                           det_rs=("flag_rs", "mean"), det_chi=("flag_chi", "mean"),
                                           readable=("readable_without_key", "mean")).reset_index()
    summ["det_any"] = df.assign(a=lambda d: d.flag_rs | d.flag_chi).groupby(["rate", "tool"]).a.mean().values
    summ.to_csv(RES / "comparison.csv", index=False)
    print(summ.round(3).to_string())


# --------------------------------------------------------------------------- illustration inputs
def stage_demo():
    from PIL import Image
    d = RES / "demo"
    d.mkdir(exist_ok=True)
    src = corpus.load_source("coffee")[:400, :400]
    Image.fromarray(src).save(d / "cover.png")
    n = payload_len(src, 0.5)
    msg = np.random.default_rng(3).bytes(n)
    s_seq = lsb.embed(src, msg, PW, mode="sequential", kdf=FAST)
    s_sca = lsb.embed(src, msg, PW, mode="scatter", kdf=FAST)
    Image.fromarray(s_seq).save(d / "stego_sequential.png")
    Image.fromarray(s_sca).save(d / "stego_scatter.png")
    for name, arr in (("cover", src), ("seq", s_seq), ("scatter", s_sca)):
        Image.fromarray(metrics.lsb_plane_image(arr[..., 0])).save(d / f"lsbplane_{name}.png")
    Image.fromarray(metrics.diff_image(src, s_seq)[..., 0]).save(d / "diff_seq.png")
    rows = []
    for name, arr in (("clean", src), ("sequential", s_seq), ("scatter", s_sca)):
        flat = sa._informative(arr)
        sizes = list(range(8192, flat.size + 1, 8192))
        for r in sa.chi_square_progressive(flat, sizes):
            rows.append(dict(image=name, n=r.n, frac=r.n / flat.size, p=r.p_value, z=r.z))
    pd.DataFrame(rows).to_csv(RES / "chi_progressive_demo.csv", index=False)
    print("[demo] written to", d, " payload bytes:", n, " of capacity", lsb.capacity_bytes(src))


def stage_env():
    import PIL
    import scipy
    import skimage
    import stegano
    info = dict(python=platform.python_version(), platform=platform.platform(), cpu_cores=os.cpu_count(),
                numpy=np.__version__, pillow=PIL.__version__, scipy=scipy.__version__,
                cryptography=__import__("cryptography").__version__, pandas=pd.__version__,
                scikit_image=skimage.__version__, stegano=getattr(stegano, "__version__", "3.0.0"),
                stegtool=st.__version__, seed=corpus.SEED, crops_per_source=corpus.CROPS_PER_SOURCE,
                crop_size=corpus.CROP, calibration_sources=corpus.CALIBRATION, test_sources=corpus.TEST)
    (RES / "environment.json").write_text(json.dumps(info, indent=2))
    print("[env]", info)


STAGES = dict(env=stage_env, features=stage_features, calibrate=stage_calibrate, evaluate=stage_evaluate, size=stage_size,
              correctness=stage_correctness, performance=stage_performance, compare=stage_compare, demo=stage_demo)

if __name__ == "__main__":
    wanted = sys.argv[1:] or ["all"]
    if wanted == ["all"]:
        wanted = ["env", "features", "calibrate", "evaluate", "size", "correctness", "demo", "compare", "performance"]
    for name in wanted:
        t0 = time.perf_counter()
        STAGES[name]()
        print(f"--- {name} done in {time.perf_counter() - t0:.1f}s")
