#!/usr/bin/env python3
"""WP4 round 4: aggregate summary of tau_choroid_plexus_suvr on D (n, median, IQR by cohort x tracer and by tracer;
cells with n < 10 suppressed; no minima / maxima). Also the same for the temporal meta-ROI, for reference.
Writes main/results/WP4_choroid_plexus_D.txt."""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
D = MAIN / "engine/fig3/data/D"
COHORTS = ["A4LEARN", "ADNI", "ADNI_DOD", "HABS", "HABS_HD", "MCSA", "POINTER", "SCAN"]


def q(s):
    if len(s) < 10:
        return "n<10"
    return f"n {len(s):>5}  median {s.median():.3f}  IQR {s.quantile(.25):.3f}-{s.quantile(.75):.3f}"


rows = []
for c in COHORTS:
    b = pd.read_csv(D / f"{c}.csv", usecols=["person_code", "tau_tracer", "tau_temporal_metaroi_suvr"])
    e2 = pd.read_csv(D / f"{c}_p4ext2.csv")
    rows.append(b.merge(e2, on="person_code").assign(cohort=c))
t = pd.concat(rows, ignore_index=True)
cp = t.dropna(subset=["tau_choroid_plexus_suvr"])
lines = ["tau_choroid_plexus_suvr on D (baseline tau scan; labels 31 / 63; voxel-weighted mean, as common.py)", "",
         "by cohort x tracer:"]
for (c, tr), g in cp.groupby(["cohort", "tau_choroid_plexus_tracer"]):
    lines.append(f"  {c:<9} {tr:<7} choroid {q(g.tau_choroid_plexus_suvr)}   | temporal meta-ROI {q(g.tau_temporal_metaroi_suvr)}")
lines += ["", "by tracer (all cohorts):"]
for tr, g in cp.groupby("tau_choroid_plexus_tracer"):
    lines.append(f"  {tr:<7} choroid {q(g.tau_choroid_plexus_suvr)}   | temporal meta-ROI {q(g.tau_temporal_metaroi_suvr)}")
n_tau = t.tau_temporal_metaroi_suvr.notna().sum()
lines += ["", f"people with a baseline tau SUVR: {n_tau}; with choroid-plexus SUVR: {len(cp)}"]
(MAIN / "results/WP4_choroid_plexus_D.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
