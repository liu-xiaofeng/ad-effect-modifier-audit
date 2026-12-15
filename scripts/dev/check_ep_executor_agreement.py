#!/usr/bin/env python3
"""Diagnostic (synthetic data only): D7 fast-path P(r) vs the executor on planted copies, one synthetic claim."""
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, expected_power as ep, p4_core as pc
from test_p4_core import synth, ann, COLS
from multiprocessing import Pool
df = synth(n=3000, seed=21); rec = pc.compile_claim(ann(), COLS)
rr = ep.expected_power(rec, df, exclude_cohorts=("ADNI",), fams=("R2",), n_draws=3000, thresholds=(10.0,), size_sets=("rel",))
me = rr["me_std"]; P = ep.p_curve(rr, 10.0)
def one(seed):
    rng = np.random.default_rng([777, seed]); out = []
    for _ in range(40):
        dp = ep.plant_dataset(rec, df, 0.25, me, rng, exclude_cohorts=("ADNI",))
        e = pc.evaluate(rec, dp, exclude_cohorts=("ADNI",), families=("R2",))["R2"]["e"]; out.append(float(e >= 10))
    return out
with Pool(16) as p: O = sum(p.map(one, range(25)), [])
O = np.array(O); print(f"P(0.25) fast path (3000 draws) {P[0]:.4f} +- {np.sqrt(P[0]*(1-P[0])/3000):.4f}; executor on planted copies "
      f"{O.mean():.4f} +- {np.sqrt(O.mean()*(1-O.mean())/len(O)):.4f} (n {len(O)})")
