#!/usr/bin/env python3
"""M1-S diagnostic (post hoc, D only, reads existing banks): is the shared-noise excess in discoveries concentrated in
claims with several (X, Y) options (min over options of correlated vs independent e-values)? Per-claim exceedance
P(e >= t) of the OBSERVED bank, independent (clean) vs shared, at the H50 / H100 median depths of M1."""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import run_confirm as RC  # noqa: E402
import expected_power_A1 as ep  # noqa: E402
OUT = MAIN / "results/methods"
assert RC.gate(["D"]) == "rehearsal"
DF, _ = RC.load_tables(["D"])
claims, _ = RC.load_claims("ensemble_v1", "primary", list(DF.columns))
byid = {c["claim_id"]: c for c in claims}
meta = json.load(open(OUT / "banks_clean_meta.json"))
ids = [c["claim_id"] for c in meta["claims"]]
nopt = np.array([len(ep._groups(byid[i]["rec"], "R2")) for i in ids])
ci, cs = np.load(OUT / "banks_clean.npz")["obs"], np.load(OUT / "banks_shared.npz")["obs"]
L = [f"M1-S diagnostic: {len(ids)} claims; R2 options per claim: " + str({int(k): int((nopt == k).sum()) for k in np.unique(nopt)})]
for ri, t in ((2, 77.0), (4, 24.0)):
    ei, es = (ci[:, ri, :] >= t).mean(1), (cs[:, ri, :] >= t).mean(1)
    for name, s in (("1 option", nopt == 1), (">1 option", nopt > 1)):
        d = es[s] - ei[s]
        L.append(f"  r index {ri} (t {t:.0f}) {name:9s}: claims {s.sum()}; mean exceedance indep {ei[s].mean():.4f}, shared {es[s].mean():.4f}; "
                 f"diff {d.mean():+.4f} (SE {d.std(ddof=1) / np.sqrt(max(s.sum(), 2)):.4f})")
(OUT / "m1s_diag.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
