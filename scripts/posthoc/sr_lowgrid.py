#!/usr/bin/env python3
"""Plan SR-3 (provenance/posthoc_SR_submission_review_20261205.txt): P_i(r) on a finer grid below 0.25.

Re-runs the frozen power stage (run_power_A1.py logic; run_confirm.py and expected_power_A1.py imported unchanged, their
sha256 checked against the A1 addendum) for the F-R2 claims of one confirmation run, on the grid r in {0 (the 'null'
size), 0.05, 0.10, 0.15, 0.20, 0.25}. r = 0.25 is also on the original grid; with the same seed and label it must
reproduce the stored P exactly (self-check). Same draws (1,000), thresholds, seed and exclusions as the A1 re-run.
Claim-level probabilities only (no participant rows). Output: results/posthoc/SR_lowgrid_<tag>/power_lowgrid.jsonl.

usage: sr_lowgrid.py --roles C1,C2,E --claims ensemble_v1 --name confirm_ensemble_v1 --tag ens
       sr_lowgrid.py --roles D --claims full_q38_v1.1_r2 --name rehearsal_D_q38_r2 --tag devsmoke --limit 5 (smoke, D)"""
import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import run_confirm as rc  # noqa: E402  (frozen; imported, never modified)
import expected_power_A1 as ep1  # noqa: E402
import run_power_A1 as rp1  # noqa: E402  (for its hash records only)

LOW = (0.05, 0.10, 0.15, 0.20, 0.25)
GRID = (0.0,) + LOW


def _one(args):
    i, thresholds, draws = args
    c = rc.CLAIMS[i]
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ep1.expected_power(c["rec"], rc.DF, exclude_cohorts=list(c["sources"]), fams=("R2",), n_draws=draws,
                                     thresholds=tuple(thresholds), size_sets=("null", "rel"), seed=rc.SEED, n_verify=2)
        r2 = res.get("R2")
        if not r2 or res.get("me_std") is None:
            return dict(claim_id=c["claim_id"], ok=True, usable=False, sec=time.time() - t0)
        labs = ["null"] + [ep1.rlabel(r) for r in LOW]
        P = {str(t): [r2[lab]["p"][t] for lab in labs] for t in thresholds}
        return dict(claim_id=c["claim_id"], ok=True, usable=True, grid=list(GRID), P=P, me_std=res["me_std"],
                    verify_max_dp=res["verify_max_dp"], sec=time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}", sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    roles = a.roles.split(",")
    mode = rc.gate(roles)
    rec = rp1.a1_hashes()
    for f in ("main/scripts/expected_power_A1.py",):
        h = rp1.sha(MAIN.parent / f)
        if rec.get(f) != h:
            raise SystemExit(f"{f}: sha256 {h} differs from the A1 record")
    if mode != "rehearsal" and a.limit:
        raise SystemExit("--limit is for the development smoke run only")
    ep1.REL_SIZES = LOW                       # the only change: the r grid of the 'rel' size set
    src = MAIN / "confirm" / a.name / "SEALED"
    out = MAIN / "results/posthoc" / f"SR_lowgrid_{a.tag}"
    if (out / "power_lowgrid.jsonl").exists():
        raise SystemExit(f"{out}/power_lowgrid.jsonl exists: written once")
    out.mkdir(parents=True, exist_ok=True)
    rc.DF, _ = rc.load_tables(roles)
    rc.CLAIMS, _ = rc.load_claims(a.claims, "primary", list(rc.DF.columns))
    fam = json.load(open(src / "families_verdicts.json"))["families"]
    ids = set(fam["F-R2"]["discovered"])
    thr = sorted(set(rc.THR_GRID + [round(fam["F-R2"]["t_depth"], 6)] if fam["F-R2"]["t_depth"] else rc.THR_GRID))
    idx = [i for i, c in enumerate(rc.CLAIMS) if c["claim_id"] in ids]
    if a.limit:
        idx = idx[:a.limit]
    t0 = time.time()
    with Pool(a.workers) as pool:
        pw = pool.map(_one, [(i, thr, a.draws) for i in idx], chunksize=1)
    with open(out / "power_lowgrid.jsonl", "w") as f:
        for r in pw:
            f.write(json.dumps(r, default=float) + "\n")
    # self-check: P at r = 0.25 equals the stored A1 value (same seed, label and draws)
    a1 = MAIN / "confirm" / a.name / "SEALED_A1/power.jsonl"
    dmax, n_cmp = None, 0
    if a1.exists():
        st = {r["claim_id"]: r for r in map(json.loads, open(a1)) if not r.get("no_adni") and r.get("usable")}
        d = []
        for r in pw:
            s = st.get(r["claim_id"])
            if r.get("usable") and s:
                for t in s["P"]:
                    if t in r["P"]:
                        d.append(abs(r["P"][t][-1] - s["P"][t][0]))
        dmax, n_cmp = (float(max(d)) if d else None), len(d)
    log = dict(name=a.name, claims=a.claims, roles=roles, mode=mode, tag=a.tag, grid=list(GRID), draws=a.draws,
               jobs=len(idx), exceptions=sum(not r["ok"] for r in pw), not_usable=sum(1 for r in pw if r["ok"] and not r["usable"]),
               self_check_r025_max_abs_diff=dmax, self_check_pairs=n_cmp, wall_s=round(time.time() - t0, 1),
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(log, open(out / "log.json", "w"), indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
