#!/usr/bin/env python3
"""Per-tracer amyloid-positivity cut-offs for the Fig 3 multi-cohort dictionary, derived on D ONLY.
Rule (written before running; phase A, 2026-11-17):
  - AV45 1.11 and FBB 1.08 are kept exactly (frozen Fig 2 subgroup definition the typed records were made against);
    their D mixture cut-offs are reported as a check only.
  - Every other amyloid tracer (PIB, FMM, NAV4694): 2-component Gaussian mixture (sklearn, n_init 10, seed 0) on the
    baseline cortical composite SUVR of all D people with that tracer, pooled over cohorts; the cut-off is the SUVR
    between the two component means where the posterior of the higher component is 0.5. HABS PIB uses a different
    reference region (cerebellar grey, label ids 8 / 47, as recorded in the manifest) and gets its own key "HABS:PIB".
  - A tracer (key) with fewer than 100 D people gets no cut-off: amyloid_positive is then undefined in its chunks.
Writes grammar/amyloid_cutoffs.json and results/amyloid_cutoffs_D.txt (aggregates only)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
FROZEN = {"AV45": 1.11, "FBB": 1.08}
N_MIN = 100


def gmm_cut(x):
    g = GaussianMixture(2, n_init=10, random_state=0).fit(x.reshape(-1, 1))
    hi = int(np.argmax(g.means_.ravel()))
    lo_m, hi_m = sorted(g.means_.ravel())
    grid = np.linspace(lo_m, hi_m, 4001)
    post = g.predict_proba(grid.reshape(-1, 1))[:, hi]
    cut = float(grid[np.argmin(np.abs(post - 0.5))])
    sd = np.sqrt(g.covariances_.ravel())
    order = np.argsort(g.means_.ravel())
    return cut, g.means_.ravel()[order], sd[order], g.weights_[order]


def main():
    frames = [pd.read_csv(f, usecols=["cohort", "amyloid_tracer", "amyloid_cortical_composite_suvr"])
              for f in sorted((F3 / "data/D").glob("*.csv")) if not f.name.endswith("_key.csv")]
    d = pd.concat(frames).dropna()
    d["key"] = np.where((d.cohort == "HABS") & (d.amyloid_tracer == "PIB"), "HABS:PIB", d.amyloid_tracer)
    cuts, lines = dict(FROZEN), []
    for k, g in d.groupby("key"):
        x = g.amyloid_cortical_composite_suvr.to_numpy()
        line = f"{k:9s} n {len(x):5d} cohorts {sorted(g.cohort.unique())}"
        if len(x) >= N_MIN:
            c, m, s, w = gmm_cut(x)
            line += (f" | GMM cut {c:.3f}; components mean {m.round(3).tolist()} sd {s.round(3).tolist()} "
                     f"weight {w.round(2).tolist()}")
            if k not in FROZEN:
                cuts[k] = round(c, 3)
            else:
                line += f" | kept frozen {FROZEN[k]}"
        else:
            line += " | too few D people: no cut-off"
        line += f" | share >= cut-off: {np.mean(x >= cuts[k]):.2f}" if k in cuts else ""
        lines.append(line)
    (F3 / "grammar").mkdir(exist_ok=True)
    json.dump({"_doc": __doc__.split("\n")[1:9], "cutoffs": cuts}, open(F3 / "grammar/amyloid_cutoffs.json", "w"),
              indent=1)
    (F3 / "results").mkdir(exist_ok=True)
    (F3 / "results/amyloid_cutoffs_D.txt").write_text("\n".join(lines) + f"\n\ncut-offs used: {cuts}\n")
    print("\n".join(lines))
    print("cut-offs used:", cuts)


if __name__ == "__main__":
    main()
