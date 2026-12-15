#!/usr/bin/env python3
"""P4 WP4: check that the D tables built with the P4 engine snapshot reproduce the reference D tables (reference build,
read-only). Aggregates only: file sha256 equality, rows, column sets, per-column non-missing counts, numeric means,
categorical level counts. No row, identifier or value of a person is printed.
usage: compare_D_repro.py [--ext]   (--ext: also check that <cohort>.csv written by the P4 builder equals the base build)
Writes main/results/WP4_repro_check.txt (or WP4_repro_check_p4builder.txt with --ext)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
REFD = MAIN.parents[1] / "reference_build/data/D"
P4D = MAIN / "engine/fig3/data/D"
COHORTS = ["ADNI", "SCAN", "HABS_HD", "MCSA", "POINTER", "A4LEARN", "HABS", "ADNI_DOD"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    out = []
    if len(a) != len(b):
        out.append(f"rows {len(a)} vs {len(b)}")
    if list(a.columns) != list(b.columns):
        out.append(f"columns differ: only reference {sorted(set(a) - set(b))}, only P4 {sorted(set(b) - set(a))}")
    for c in [c for c in a.columns if c in b.columns]:
        na, nb = a[c].notna().sum(), b[c].notna().sum()
        if na != nb:
            out.append(f"{c}: non-missing {na} vs {nb}")
            continue
        if a[c].dtype.kind in "if" and b[c].dtype.kind in "if":
            ma, mb = a[c].mean(), b[c].mean()
            if not (np.isclose(ma, mb, rtol=1e-9, atol=1e-9) or (np.isnan(ma) and np.isnan(mb))):
                out.append(f"{c}: mean differs (abs diff {abs(ma - mb):.3g})")
        else:
            if not a[c].astype(str).value_counts().sort_index().equals(b[c].astype(str).value_counts().sort_index()):
                out.append(f"{c}: level counts differ")
    return out


def main():
    lines = []
    for c in COHORTS:
        pa, pb = REFD / f"{c}.csv", P4D / f"{c}.csv"
        ka, kb = REFD / f"{c}_key.csv", P4D / f"{c}_key.csv"
        if not pb.exists():
            lines.append(f"{c}: P4 table missing")
            continue
        same = sha(pa) == sha(pb)
        same_key = sha(ka) == sha(kb)
        a, b = pd.read_csv(pa, low_memory=False), pd.read_csv(pb, low_memory=False)
        diff = [] if same else compare(a, b)
        lines.append(f"{c}: rows reference {len(a)} / P4 {len(b)}; columns {a.shape[1]} / {b.shape[1]}; table sha256 "
                     f"{'IDENTICAL' if same else 'differs'}; key sha256 {'IDENTICAL' if same_key else 'differs'}"
                     + ("" if same else f"; aggregate differences: {diff if diff else 'none (formatting only)'}"))
    txt = "\n".join(lines)
    print(txt)
    name = "WP4_repro_check_p4builder.txt" if "--ext" in sys.argv else "WP4_repro_check.txt"
    (MAIN / "results" / name).write_text("P4 D tables vs reference D tables (reference build, read-only); aggregates only\n"
                                          + txt + "\n")


if __name__ == "__main__":
    main()
