# StegTool - LSB steganography with authenticated encryption, plus a steganalysis detector

Course mini-project, *Foundations of Cybersecurity*, topic 7 (Steganography Tool and Detector).
Python 3.10+, Pillow, NumPy, SciPy, `cryptography`.

StegTool does two defensive jobs:

1. **Hide** a short message in a lossless image (PNG/BMP) with LSB replacement. The message is
   encrypted first with AES-256-GCM, using a key derived from a password with Argon2id.
2. **Detect** LSB embedding in images (chi-square test on pairs of values, RS analysis, and an
   alpha-channel check), with a calibrated decision rule and HTML / JSON / CSV reports.

> **Ethics and scope.** Use it only on images you own, on synthetic or public images, or inside the
> course lab. The detector is the defensive half: it helps find hidden data, for example the
> alpha-channel payloads in the Worok malware campaign. Do not use the tool to hide data on systems
> or networks you do not own. No real personal data is used anywhere in this repository.

## Install

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                      # optional: gives you the `stegtool` command
```

Without `pip install -e .` run it as `PYTHONPATH=src python -m stegtool ...`.

## Quick start (uses the files in `sample_data/`)

```bash
cd sample_data
stegtool capacity -i cover.png
stegtool embed -i cover.png -o stego.png -m "Meet at the library at 18:00." \
        --mode scatter --password-file demo_password.txt
stegtool extract -i stego.png --password-file demo_password.txt        # prints the message
stegtool extract -i stego.png --password-file wrong_password.txt       # one generic error, exit code 1
stegtool compare cover.png stego.png --diff-image diff.png
stegtool detect cover.png stego_scatter_half_full.png --report report.html
stegtool lsb-plane -i stego.png -o plane.png
```

Passwords are never accepted on the command line (they would end up in shell history and in the
process list). Use `--password-file FILE`, `--password-env VAR`, or type it at the hidden prompt.

| Command | What it does |
|---|---|
| `embed` | encrypt and hide text (`-m`) or a file (`-f`); `--mode sequential` (default) or `scatter` |
| `extract` | recover the message; wrong password, tampering and "no message" give the same error |
| `capacity` | maximum message size for an image |
| `detect` | analyse files/folders (`-r`); `--report out.html/.json/.csv`; `--fail-on-detect` returns exit code 3 |
| `compare` | PSNR, MSE, changed samples and max difference for a cover/stego pair; optional difference map |
| `lsb-plane` | save the LSB plane as an image (visual attack) |

Exit codes: 0 success, 1 expected error (bad input, wrong password), 3 detection found something
(with `--fail-on-detect`), 70 internal error, 130 interrupted.

## How it works (short)

* **Frame**: a 37-byte header (version, flags, Argon2id cost, 16-byte salt, 12-byte nonce, ciphertext
  length) is written into the first 296 LSBs; the ciphertext+tag follows. The header is the AAD of
  AES-GCM, so any change to it breaks authentication. Header fields are range-checked before use.
* **Keys**: Argon2id (default t=3, 64 MiB, 4 lanes) -> HKDF-SHA256 -> `enc_key` and `scatter_key`.
  A fresh random salt and nonce are used for every message.
* **Scatter mode** hides the ciphertext at key-selected positions (AES-CTR-driven permutation)
  instead of the first samples.
* **Detector**: RS analysis gives a message-length estimate; the default rule flags a file when the
  estimate is >= 0.10 (calibrated for about 5% false positives, leave-one-source-out). The chi-square
  statistics are reported as extra information; the evaluation shows they are unreliable on small
  or already-balanced covers, so they are off in the default decision.

See `docs/DEFENCE_NOTES.md` for the likely examiner questions, and the report for the full analysis.

## Limits (read before using)

* Works on **lossless** formats. JPEG re-compression, resizing or screenshots destroy the message.
* LSB replacement is detectable at moderate and high embedding rates (see the report). Small
  messages in large natural photos are the realistic use. This is a teaching tool, not a covert
  channel for adversarial settings.
* Only a shared password protects the message: no sender authentication, no forward secrecy.
* Images above 12 million pixels are refused (denial-of-service guard).

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                  # 100 tests, includes the 64-case matrix of the report
pytest --cov=stegtool --cov-report=term-missing
python scripts/run_test_matrix.py       # rewrites results/test_cases.csv
```

## Reproduce the experiments and figures

```bash
pip install -r requirements-experiments.txt   # adds scikit-image, pandas, matplotlib, stegano
python experiments/run_experiments.py all   # several minutes on 2 cores; writes results/*.csv|json
python experiments/make_figures.py      # writes results/figures/*.png
python scripts/make_screenshots.py      # terminal-style screenshots from real runs
```

Everything is seeded (`SEED = 20261220`). Images come from the sample set bundled with scikit-image
(public domain / CC0), so nothing is downloaded. See `docs/DATASET.md`.

## Repository layout

```
src/stegtool/        crypto.py, lsb.py, steganalysis.py, imageio.py, metrics.py, report.py, cli.py
tests/               unit tests and the 64-case test matrix (tests/matrix_cases.py)
experiments/         corpus.py, run_experiments.py, make_figures.py
scripts/             run_test_matrix.py, make_screenshots.py
results/             CSV/JSON results, figures/, demo/
sample_data/         cover, messages, throw-away demo passwords, example outputs
docs/                DATASET.md, DEFENCE_NOTES.md
```

## Secrets

No real passwords, keys or tokens are stored in the repository. `sample_data/demo_password.txt`
and `wrong_password.txt` are throw-away values for the demo only. `.gitignore` excludes `.env`,
`*.key`, `password.txt` and `secrets.*`.

## Third-party components and AI use

Libraries: Pillow, NumPy, SciPy, `cryptography`, scikit-image (sample images), `stegano`
(comparison only), pytest. Algorithms are cited in the report (Westfeld and Pfitzmann 1999;
Fridrich, Goljan and Du 2001; RFC 9106; NIST SP 800-38D). The RS and chi-square detectors are
implemented from the papers, not copied from any package.
An AI assistant was used to draft code, tests and documentation; the declaration is in
Appendix C of the report. Team members must be able to explain every part of this code.

## Licence

MIT, see `LICENSE`.
