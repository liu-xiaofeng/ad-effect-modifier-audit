#!/usr/bin/env python3
"""POST HOC MP (provenance/posthoc_MP_mirrored_claims_20261214.txt): claims that name opposite groups for one and the
same test cannot both be of the reference size in their claimed directions. Counts of such groups, the expected number
of replications when at most one direction of a test can hold, and r* on those sums. Sealed claim-level results and
stored power curves of the ensemble annotation; analyze_main_A1.interp_P and expected_power_A1.solve_rstar unchanged.
Aggregates only. usage: mp_mirrored.py"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import analyze_main_A1 as A  # noqa: E402
import expected_power_A1 as ep  # noqa: E402

OUT = MAIN / "results/posthoc/MP"
GRID = list(ep.R_GRID)


def pooled_chunks(opt):
    return tuple(sorted((t["chunk"], t["n"]) for t in opt["chunks"]
                        if not t["failed"] and t["b_std"] is not None and t["se_std"] is not None
                        and math.isfinite(t["b_std"]) and math.isfinite(t["se_std"]) and t["se_std"] > 0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = A.load("confirm_ensemble_v1")
    famR2 = D["fam"]["F-R2"]
    t = famR2["t_depth"]
    recs = {}
    for line in open(MAIN / "claims/ensemble_v1/claims.jsonl"):
        c = json.loads(line)
        if c.get("testable"):
            recs[c["claim_id"]] = c
    ids = [c for c in sorted(famR2["discovered"]) if c in D["power"] and D["power"][c].get("ok") and D["power"][c].get("usable")]
    P = {c: A.interp_P(D["power"][c]["P"], t) for c in ids}
    O = {c: float(bool(famR2["discovered"][c])) for c in ids}
    j1, j05 = GRID.index(1.0), GRID.index(0.5)
    base = ep.solve_rstar(np.array([P[c] for c in ids]), np.array([O[c] for c in ids]))
    assert len(ids) == 274 and abs(base["S"][j1] - 83.00) < 0.01 and abs(base["S"][j05] - 24.65) < 0.01, (len(ids), base["S"])
    assert base["rstar"] is not None and abs(base["rstar"] - 0.29) < 0.005, base
    groups, nokey = defaultdict(lambda: {1: [], -1: []}), []
    for c in ids:
        o = D["claims"][c]["ev"]["R2"]["options"][0]
        b = o["std"]["b"]
        h1 = recs[c]["record"]["readings"]["R2"][0]["h1"]
        if b is None or b == 0:
            nokey.append(c)                     # no pooled estimate of the first option: a group of its own
            groups[("single", c)][1].append(c)
            continue
        key = (json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str), pooled_chunks(o), round(abs(b), 9))
        groups[key][1 if h1 * b > 0 else -1].append(c)
    multi = [g for g in groups.values() if len(g[1]) + len(g[-1]) > 1]
    mirrored = [g for g in groups.values() if g[1] and g[-1]]
    both = sum(1 for g in mirrored if sum(O[c] for c in g[1]) > 0 and sum(O[c] for c in g[-1]) > 0)
    assert both == 0, both                                                                      # code check of MP-1
    rows = []
    for g in groups.values():
        s = [np.sum([P[c] for c in g[d]], axis=0) if g[d] else np.zeros(len(GRID)) for d in (1, -1)]
        rows.append(np.maximum(s[0], s[1]))
    Pg = np.array(rows)
    sol = ep.solve_rstar(Pg, np.array([sum(O.values())]))
    J = dict(claims=len(ids), threshold=t, baseline=dict(expected_r1=base["S"][j1], expected_r05=base["S"][j05], rstar=base["rstar"]),
             groups=len(groups), groups_with_more_than_one_claim=len(multi), mirrored_groups=len(mirrored),
             claims_in_mirrored_groups=sum(len(g[1]) + len(g[-1]) for g in mirrored),
             replications_in_mirrored_groups=int(sum(O[c] for g in mirrored for d in (1, -1) for c in g[d])),
             claims_without_pooled_estimate=len(nokey),
             one_direction=dict(expected_r1=float(Pg[:, j1].sum()), expected_r05=float(Pg[:, j05].sum()), observed=sol["O"],
                                rstar=sol["rstar"], bound=sol["bound"], S=sol["S"], non_monotone=sol["non_monotone"]))
    k = J["one_direction"]
    L = ["POST HOC MP (plan sha %s). Aggregates only." % open(MAIN / "provenance/posthoc_MP_mirrored_claims_20261214.sha256").read()[:8], "",
         "Claims with a usable power curve %d; expected replications %.2f (r = 1), %.2f (r = 0.5); r* %.3f" % (
             len(ids), base["S"][j1], base["S"][j05], base["rstar"]),
         "MP-1 tests (groups) %d; with more than one claim %d; mirrored (both directions claimed) %d, holding %d claims and %d of the observed replications; claims without a pooled estimate %d" % (
             J["groups"], J["groups_with_more_than_one_claim"], J["mirrored_groups"], J["claims_in_mirrored_groups"],
             J["replications_in_mirrored_groups"], J["claims_without_pooled_estimate"]),
         "MP-2 at most one direction per test: expected %.2f (r = 1), %.2f (r = 0.5); sums over the grid %s" % (
             k["expected_r1"], k["expected_r05"], [round(v, 2) for v in k["S"]]),
         "MP-3 r* on these sums, observed %d: %s" % (k["observed"], ("%.3f" % k["rstar"]) if k["rstar"] is not None else k["bound"])]
    (OUT / "mp.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "mp.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
