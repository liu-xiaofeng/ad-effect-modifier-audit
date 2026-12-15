#!/usr/bin/env python3
"""POST HOC RV13 (provenance/posthoc_RV13_review_checks_20261213.txt): four checks raised by an independent review.
RV13-1 power at the confirmation threshold; RV13-2 sample sizes of the MX-2 claims; RV13-3 transport direct tests counted
once per distinct test; RV13-4 U.S. POINTER removed from readings that use the diagnosis column. Claim-level sealed
results only; functions of analyze_main_A1.py and ma_audit.py imported unchanged. Aggregates only.
usage: PYTHONPATH=scratch/pylib_openpyxl rv13_checks.py"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
import analyze_main_A1 as A  # noqa: E402
import ma_audit as MA  # noqa: E402

OUT = MAIN / "results/posthoc/RV13"
GRID = [0.25, 0.5, 0.75, 1.0, 1.5]


def key(o):
    return json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)


def ebh_count(es, q=0.10):
    es = sorted(es, reverse=True)
    m = len(es)
    return max([k for k, e in enumerate(es, 1) if e >= m / (q * k)] or [0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = A.load("confirm_ensemble_v1")
    CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl")) if c.get("testable")}
    famR2, famME = D["fam"]["F-R2"], D["fam"]["F-ME"]
    pair = sorted(famR2["discovered"])
    J, L = {}, ["POST HOC RV13 (plan sha 637a3883). Aggregates only.", ""]

    # RV13-1
    t = famR2["t_depth"]
    P = {c: A.interp_P(D["power"][c]["P"], t) for c in pair if c in D["power"] and D["power"][c].get("ok")
         and D["power"][c].get("usable")}
    M = np.array(list(P.values()))
    j1, j05 = GRID.index(1.0), GRID.index(0.5)
    tot1, tot05 = M[:, j1].sum(), M[:, j05].sum()
    hi1 = M[:, j1] >= 0.8
    J["RV13-1"] = dict(t=t, claims=len(P), expected_r1=float(tot1), expected_r05=float(tot05),
                       median_P_r1=float(np.median(M[:, j1])), median_P_r05=float(np.median(M[:, j05])),
                       n_P80_r1=int(hi1.sum()), n_P80_r05=int((M[:, j05] >= 0.8).sum()),
                       share_expected_r1_from_P80=float(M[hi1, j1].sum() / tot1))
    L.append(f"RV13-1 t = {t:.1f}; {len(P)} claims; expected at r = 1 {tot1:.2f} (Results 83), at r = 0.5 {tot05:.2f} (25); "
             f"median P_i {np.median(M[:, j1]):.3f} (r = 1), {np.median(M[:, j05]):.3f} (r = 0.5); P_i >= 0.8: {int(hi1.sum())} "
             f"(r = 1), {int((M[:, j05] >= 0.8).sum())} (r = 0.5); share of the r = 1 expectation from those: "
             f"{M[hi1, j1].sum() / tot1:.3f}")

    # RV13-2 (MX-2 selection as in mx_mechanism.py)
    def n_first(r):
        o = r["ev"]["R2"]["options"][0]
        return sum(ch.get("n", 0) for ch in o["chunks"] if not ch["failed"])
    nall = [n_first(D["claims"][c]) for c in pair if D["claims"][c].get("ok")]
    rows = []
    for cid in pair:
        r, c = D["claims"].get(cid), CL.get(cid)
        if not r or not r.get("ok") or c is None or cid not in famME["discovered"]:
            continue
        r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
        r2s, mes = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
        if r2s[0]["y_mode"] == "binary" or len(r2o) != len(r2s) or len(meo) != len(mes):
            continue
        o = r2o[0]
        jj = next((k for k, m in enumerate(meo) if key(m) == key(o)), None)
        if jj is None or o["std"].get("b") is None or meo[jj]["std"].get("b") is None:
            continue
        nt = c["annotation"].get("n_total")
        if isinstance(nt, (int, float)) and nt >= 20:
            rows.append((float(nt), n_first(r)))
    J["RV13-2"] = dict(paired_median_n=float(np.median(nall)), mx2_claims=len(rows),
                       mx2_source_median=float(np.median([a for a, _ in rows])),
                       mx2_test_median=float(np.median([b for _, b in rows])))
    L.append(f"RV13-2 median participants, first R2 option, paired claims: {np.median(nall):.1f} (Results 1,641); MX-2 claims "
             f"{len(rows)}: source median {np.median([a for a, _ in rows]):.1f}, our tests median {np.median([b for _, b in rows]):.1f}")

    # RV13-3
    f4 = json.load(open(MAIN / "confirm/confirm_ensemble_v1/SEALED/f4.json"))
    TR = {"HABS_HD", "ADNI", "SCAN"}
    J["RV13-3"] = {}
    for G in f4["groups"]:
        items = [(x["claim_id"], x["e"][G]) for x in f4["f4b"] if x.get("ok") and isinstance(x.get("e"), dict)
                 and x["e"].get(G) is not None]
        orig = ebh_count([e for _, e in items])
        grp = defaultdict(list)
        for cid, e in items:
            c = CL.get(cid)
            opts = sorted({key(o) for o in (c["record"]["readings"].get("ME", []) if c else [])})
            exc = sorted(set(c.get("sources") or ()) & TR) if c else []
            grp[json.dumps([opts, exc])].append(e)
        spread = max((max(v) / min(v) if min(v) > 0 else float("inf")) for v in grp.values() if len(v) > 1) if any(len(v) > 1 for v in grp.values()) else 1.0
        uniq = [v[0] for v in grp.values()]
        J["RV13-3"][G] = dict(claims=len(items), discoveries_claims=orig, distinct_tests=len(grp),
                              discoveries_distinct=ebh_count(uniq), max_ratio_within_group=float(spread),
                              largest_e=float(max(uniq)), threshold_first_distinct=len(grp) / 0.10)
        L.append(f"RV13-3 {G}: claims {len(items)}, discoveries {orig}; distinct tests {len(grp)}, discoveries {ebh_count(uniq)}; "
                 f"largest e {max(uniq):.1f} against the first e-BH threshold {len(grp) / 0.10:.0f}; max e ratio within a test "
                 f"{spread:.3f}")

    # RV13-4
    drop = {}
    for cid in pair:
        c = CL[cid]
        uses_dx = '"diagnosis"' in json.dumps(c["record"]["readings"], default=str)
        if uses_dx and "POINTER" in MA.fitted(D["claims"][cid]):
            drop[cid] = ["POINTER"]
    fl, info = MA.cleaned_flags(D, pair, drop)
    base, _ = MA.cleaned_flags(D, pair, {})
    O0, Q0 = sum(base["R2"].values()), sum(base["ME"].values())
    O1, Q1 = sum(fl["R2"].values()), sum(fl["ME"].values())
    J["RV13-4"] = dict(claims_affected=len(drop), O_before=O0, Q_before=Q0, O_after=O1, Q_after=Q1,
                       lost_R2=sorted(c for c in pair if base["R2"][c] and not fl["R2"][c]),
                       lost_ME=len([c for c in pair if base["ME"][c] and not fl["ME"][c]]),
                       gained_ME=len([c for c in pair if fl["ME"][c] and not base["ME"][c]]))
    L.append(f"RV13-4 claims using diagnosis with a POINTER chunk: {len(drop)}; modifications {O0} -> {O1}; main effects {Q0} -> "
             f"{Q1} (lost {J['RV13-4']['lost_ME']}, gained {J['RV13-4']['gained_ME']})")
    (OUT / "rv13.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "rv13.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
