#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan PN (provenance/posthoc_PN_permutation_null_20261122.txt).
Label-permutation null for F4a (mode n) and PH-A3 (modes c, x) on the confirmation cohorts, one group G per run.
  k = 0: observed labels, F4_GROUPS as in PH-A (same RNG streams) -> must reproduce results/posthoc/<ph>/ph_f4.json A3.
  k >= 1: within each (F4 cohort, role) stratum, the labels G / NH_White are permuted among the G and NH_White rows
          (counts preserved); F4_GROUPS = [G]; seed [20261126, g, k].
Statistics per k (ph_f4_diag code, unchanged): gap_n over all n-eligible claims; gap_c, gap_x and change = gap_x - gap_c
over the claims eligible in n and x (as PH-A). Records are appended to records.jsonl (resumable after preemption).
Outputs results/posthoc/<out>/pn.txt / pn.json (aggregates only).
usage: pn_null.py --roles C1,C2,E --claims ensemble_v1 --ph PH_A_ensemble_v1 --group NH_Black --K 200 --out <name>"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts/posthoc"))
import run_confirm as RC  # noqa: E402
import ph_f4_diag as PH  # noqa: E402

GROUPS0 = list(RC.F4_GROUPS)                     # PH-A order (RNG streams of k = 0)


def permute(DF0, G, k):
    rng = np.random.default_rng([20261126, GROUPS0.index(G), k])
    lab = DF0["race_ethnicity"].to_numpy(object).copy()
    pool = DF0["cohort"].isin(RC.F4_COHORTS).to_numpy() & np.isin(lab, [G, RC.F4_REF])
    keys = DF0["cohort"].astype(str) + "|" + DF0["_role"].astype(str)
    for s in np.unique(keys[pool]):
        ii = np.flatnonzero(pool & (keys == s).to_numpy())
        lab[ii] = rng.permutation(lab[ii])
    DF = DF0.copy()
    DF["race_ethnicity"] = lab
    return DF


def stats(out, G):
    el = lambda res: {r["claim_id"]: r for r in res if r.get("ok") and r.get("eligible", {}).get(G)}  # noqa: E731
    r0, r1, rc = el(out["n"]), el(out["x"]), el(out["c"])
    pG, pW = PH.f4a_rates(list(r0.values()), G)
    common = [c for c in r0 if c in r1 and c in rc]
    p1G, p1W = PH.f4a_rates([r1[c] for c in common], G)
    pcG, pcW = PH.f4a_rates([rc[c] for c in common], G)
    gx, gc = float((p1G - p1W).mean()), float((pcG - pcW).mean())
    return dict(gap_n=float((pG - pW).mean()), gap_c=gc, gap_x=gx, change=gx - gc, claims_n=len(r0), claims_common=len(common),
                exceptions=sum(1 for m in out for r in out[m] if not r.get("ok")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--ph", required=True, help="results/posthoc/<ph>/ph_f4.json for the k = 0 check")
    ap.add_argument("--group", required=True, choices=GROUPS0)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--k0", type=int, default=0, help="first k of this job (records_<k0>_<k1>.jsonl; resumable)")
    ap.add_argument("--k1", type=int, default=-1, help="last k of this job (default K)")
    ap.add_argument("--summarize", action="store_true", help="merge all records*.jsonl and write pn.txt / pn.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    t0 = time.time()
    roles = a.roles.split(",")
    RC.gate(roles)
    DF0, _ = RC.load_tables(roles)
    RC.CLAIMS, integ = RC.load_claims(a.claims, "primary", list(DF0.columns))
    assert integ["record_mismatch_vs_stored"] == 0 and integ["recompile_failed"] == 0, integ
    idx = [i for i, c in enumerate(RC.CLAIMS) if c["rec"]["readings"].get("ME")]
    G = a.group
    od = MAIN / "results/posthoc" / a.out
    od.mkdir(parents=True, exist_ok=True)
    k1 = a.K if a.k1 < 0 else a.k1
    recf = od / f"records_{a.k0}_{k1}.jsonl"
    done = {}
    for f in sorted(od.glob("records*.jsonl")):
        for r in map(json.loads, open(f)):
            done[r["k"]] = r
    if not a.summarize:
        run_ks(a, od, recf, done, idx, DF0, G, a.k0, k1)
        if not all(k in done for k in range(0, a.K + 1)):
            print(f"job k {a.k0}..{k1} done; {sum(k in done for k in range(a.K + 1))}/{a.K + 1} records in total")
            return
    summarize(a, od, done, idx, G, roles, t0)


def run_ks(a, od, recf, done, idx, DF0, G, k0, k1):
    for k in range(k0, k1 + 1):
        if k in done:
            continue
        if k == 0:
            RC.F4_GROUPS, DF = list(GROUPS0), DF0
        else:
            RC.F4_GROUPS, DF = [G], permute(DF0, G, k)
        RC.DF = DF                                   # set BEFORE forking the pool
        out = {}
        with Pool(a.workers) as pool:
            for mode in ("n", "c", "x"):
                out[mode] = pool.map(PH._f4a_ph, [(i, mode) for i in idx], chunksize=1)
        rec = dict(k=k, **stats(out, G))
        with open(recf, "a") as f:
            f.write(json.dumps(rec) + "\n")
        done[k] = rec
        print(json.dumps(rec), flush=True)


def summarize(a, od, done, idx, G, roles, t0):
    missing = [k for k in range(0, a.K + 1) if k not in done]
    if missing:
        raise SystemExit(f"missing k: {missing[:10]} ... ({len(missing)})")
    obs = done[0]
    ph = json.load(open(MAIN / "results/posthoc" / a.ph / "ph_f4.json"))["A3"][G]
    chk = dict(gap_n=(obs["gap_n"], ph["g0_all"][0]), gap_c=(obs["gap_c"], ph["g_control"][0]),
               gap_x=(obs["gap_x"], ph["g_matched"][0]), change=(obs["change"], ph["change"][0]))
    repro = all(abs(u - v) < 1e-9 for u, v in chk.values())
    nul = [done[k] for k in range(1, a.K + 1)]
    S, L = {}, [f"POST HOC PN (provenance/posthoc_PN_permutation_null_20261122.txt). Claims {a.claims}; roles {roles}; G = {G}; "
                f"K = {a.K}; claims with a paired ME {len(idx)}",
                f"k = 0 reproduces PH-A3 ({a.ph}): {'YES' if repro else 'NO'} "
                + "; ".join(f"{k} {u:+.4f} vs {v:+.4f}" for k, (u, v) in chk.items()),
                f"exceptions over all runs: {sum(r['exceptions'] for r in done.values())}", ""]
    for key in ("gap_n", "gap_c", "gap_x", "change"):
        v = np.array([r[key] for r in nul])
        o = obs[key]
        if key == "change":
            p = (1 + int(np.sum(v >= o))) / (len(v) + 1)
            side = "upper"
        else:
            p = (1 + int(np.sum(v <= o))) / (len(v) + 1)
            side = "lower"
        S[key] = dict(observed=o, mean=float(v.mean()), sd=float(v.std(ddof=1)), p2_5=float(np.percentile(v, 2.5)),
                      p97_5=float(np.percentile(v, 97.5)), p_perm=p, side=side, centred=o - float(v.mean()),
                      z=(o - float(v.mean())) / float(v.std(ddof=1)))
        d = S[key]
        L.append(f"  {key:7s} observed {o:+.4f}; null mean {d['mean']:+.4f} SD {d['sd']:.4f} 95% [{d['p2_5']:+.4f}, "
                 f"{d['p97_5']:+.4f}]; one-sided ({side}) permutation p {p:.4f}; null-centred {d['centred']:+.4f} (z {d['z']:+.2f})")
    gc = obs["gap_c"]
    share_raw = obs["change"] / abs(gc) if gc else float("nan")
    share_c = S["change"]["centred"] / abs(gc) if gc else float("nan")
    L.append(f"  share of the control gap closed by matching: raw {share_raw:.2f}; null-centred {share_c:.2f}")
    rd_gap = "calibrated" if S["gap_n"]["p_perm"] < 0.05 else "within label-exchangeability noise"
    rd_chg = "exceeds the matching artefact" if S["change"]["p_perm"] < 0.05 else "within the matching artefact"
    L.append(f"  readings (fixed in the plan): F4a gap {rd_gap}; matching change {rd_chg}")
    L.append(f"\nwall time {time.time() - t0:.0f} s (this invocation)")
    (od / "pn.txt").write_text("\n".join(L) + "\n")
    json.dump(dict(group=G, claims=a.claims, K=a.K, reproduces_PH_A3=repro, check=chk, summary=S, share_raw=share_raw,
                   share_centred=share_c, readings=dict(gap=rd_gap, change=rd_chg)), open(od / "pn.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
