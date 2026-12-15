#!/usr/bin/env python3
"""Validate the Fig 3 ADNI D rebuild against the earlier ADNI D table (built from the original
per-scan regional CSVs and native FastSurfer stats). Linked through the two key files (registry person); only
aggregate agreement is printed: n linked, Pearson r, median |difference|, exact-agreement rates.
Writes results/validate_adni_rebuild.txt."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
OLD = F3.parent / "reference_adni_build/data"


def main():
    new = pd.read_csv(F3 / "data/D/ADNI.csv").merge(pd.read_csv(F3 / "data/D/ADNI_key.csv"), on="person_code")
    old = pd.read_csv(OLD / "adni_D_table.csv").merge(pd.read_csv(OLD / "adni_D_table_key.csv"), on="person_code")
    m = new.merge(old, on="person", suffixes=("_new", "_old"))
    lines = [f"people: rebuild {len(new)}, earlier table {len(old)}, linked {len(m)}"]
    shared = [c for c in old.columns if c not in ("person_code", "person") and c in new.columns]
    for c in shared:
        a, b = m[f"{c}_new"], m[f"{c}_old"]
        both = a.notna() & b.notna()
        nn, no = int(a.notna().sum()), int(b.notna().sum())
        if a.dtype.kind in "fi" and b.dtype.kind in "fi":
            if both.sum() > 2:
                r = np.corrcoef(a[both], b[both])[0, 1]
                md = float(np.median(np.abs(a[both] - b[both])))
                eq = float(np.mean(np.isclose(a[both], b[both], atol=1e-3)))
                lines.append(f"{c:36s} non-missing new {nn:5d} old {no:5d} both {int(both.sum()):5d} | r {r:.4f} | "
                             f"median|diff| {md:.4g} | equal {eq:.3f}")
            else:
                lines.append(f"{c:36s} non-missing new {nn:5d} old {no:5d} both {int(both.sum())}")
        else:
            eq = float((a[both].astype(str) == b[both].astype(str)).mean()) if both.any() else float("nan")
            lines.append(f"{c:36s} non-missing new {nn:5d} old {no:5d} both {int(both.sum()):5d} | exact agreement {eq:.3f}")
    (F3 / "results/validate_adni_rebuild.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
