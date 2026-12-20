"""Run the test matrix and write results/test_cases.csv (report appendix B)."""
from __future__ import annotations

import csv
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from matrix_cases import build_cases  # noqa: E402


def run() -> list[dict]:
    rows = []
    for cid, desc, inp, exp, fn in build_cases():
        try:
            ok, actual = fn()
        except Exception as exc:  # a crash is a failed case, never a silent pass
            ok, actual = False, f"crashed: {type(exc).__name__}: {exc}"
            traceback.print_exc()
        rows.append(dict(ID=cid, Description=desc, Input=inp, Expected=exp, Actual=str(actual),
                         Result="PASS" if ok else "FAIL"))
    return rows


if __name__ == "__main__":
    rows = run()
    out = ROOT / "results" / "test_cases.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(r["Result"] == "PASS" for r in rows)
    print(f"{n_pass}/{len(rows)} cases passed -> {out}")
    for r in rows:
        if r["Result"] != "PASS":
            print("FAIL", r["ID"], r["Description"], "|", r["Actual"])
    sys.exit(0 if n_pass == len(rows) else 1)
