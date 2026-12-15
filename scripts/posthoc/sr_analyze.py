#!/usr/bin/env python3
"""Plan SR (provenance/posthoc_SR_submission_review_20261205.txt): analyses SR-1 to SR-3 on claim-level results.
  SR-1  conventional per-claim rates: share of claims whose pooled standardized estimate (first option, oriented by the
        claimed direction; the estimates of Fig. 3c / figdata_claims.build) has a 90% CI entirely above 0 (one-sided
        P < 0.05, no multiplicity control), for the modification and for the paired main effect; also entirely below 0.
        Paired difference with the cluster bootstrap over papers of analyze_main_A1 (2,000, seed 20261121).
  SR-2  confirmation split C1 alone: paired contrast (O vs Q, e-BH within each family of the C1 run) and r*
        (analyze_main_A1.e1 on confirm/<name>_C1).
  SR-3  r* on the grid {0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.5, 0.75, 1, 1.5}: P below 0.25 from SR_lowgrid, from 0.25 up
        from the A1 power file (the two must agree at 0.25); expected replications at r = 0 (no modification).
Functions of analyze_main_A1.py and expected_power_A1.py imported unchanged. Aggregates only.
usage: sr_analyze.py sr1 | sr2 | sr3 | all"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
sys.path.insert(0, str(MAIN / "paper/figures"))
import analyze_main_A1 as A  # noqa: E402
import expected_power_A1 as ep  # noqa: E402
import figdata_claims as FC  # noqa: E402
from compile_corpus import cp  # noqa: E402

OUT = MAIN / "results/posthoc/SR"
ANN = (("ens", "confirm_ensemble_v1", "ensemble_v1"), ("q38", "confirm_q38_r2", "full_q38_v1.1_r2"))
GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.5, 0.75, 1.0, 1.5)


def fr(v):
    return "below 0" if v == -np.inf else ">1.5" if v == np.inf else f"{v:.3f}"


def sr1():
    J, L = {}, ["SR-1 conventional per-claim rates (pooled 90% CI entirely in the claimed direction; first option)"]
    for tag, label, claims in ANN:
        D = A.load(label)
        rows = [r for r in FC.build(label, claims) if r["r2"] is not None and r["me"] is not None]
        papers = [D["claims"][r["claim_id"]]["paper_id"] for r in rows]
        mod = np.array([r["r2"][1] > 0 for r in rows], float)
        me = np.array([r["me"][1] > 0 for r in rows], float)
        mod_opp = int(sum(r["r2"][2] < 0 for r in rows))
        me_opp = int(sum(r["me"][2] < 0 for r in rows))
        m, ci = A.cluster_boot_mean(mod - me, papers)
        n = len(rows)
        J[tag] = dict(n=n, papers=len(set(papers)), mod=int(mod.sum()), me=int(me.sum()), mod_opposite=mod_opp,
                      me_opposite=me_opp, expected_null_each_side=0.05 * n, diff=m, ci=ci)
        L.append(f"{tag}: n {n} ({len(set(papers))} papers); modification {cp(int(mod.sum()), n)} (opposite {mod_opp}); "
                 f"main effect {cp(int(me.sum()), n)} (opposite {me_opp}); expected by chance {0.05 * n:.1f} per side; "
                 f"difference {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    return J, L


def sr2():
    J, L = {}, ["SR-2 confirmation split C1 alone"]
    for tag, label, claims in ANN:
        lab = f"{label}_C1"
        D = A.load(lab)
        famR2, famME = D["fam"]["F-R2"], D["fam"]["F-ME"]["discovered"]
        pair = [c for c in famR2["discovered"] if c in famME]
        papers = [D["claims"][c]["paper_id"] for c in pair]
        O = np.array([float(famR2["discovered"][c]) for c in pair])
        Q = np.array([float(famME[c]) for c in pair])
        m, ci = A.cluster_boot_mean(O - Q, papers)
        bs, n, miss = A.e1(D)
        hi = float(bs["ci95"][1]) if bs else None
        holds = bool(ci[1] < 0 and hi is not None and hi < 1)
        J[tag] = dict(label=lab, m_R2=famR2["m"], t_R2=famR2["t_depth"], pairs=len(pair), papers=len(set(papers)),
                      O=int(O.sum()), Q=int(Q.sum()), diff=m, ci=ci,
                      rstar=(bs["point"]["rstar"] if bs else None), bound=(bs["point"]["bound"] if bs else None),
                      rstar_ci=([float(x) for x in bs["ci95"]] if bs else None), r1_expected=(float(bs["point"]["S"][3]) if bs else None),
                      e1_claims=n, without_P=miss, holds=holds)
        L.append(f"{tag} ({lab}): pairs {len(pair)} ({len(set(papers))} papers); O {cp(int(O.sum()), len(pair))}; "
                 f"Q {cp(int(Q.sum()), len(pair))}; O - Q {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]; "
                 f"{A.fmt_r(bs) if bs else 'r* not computed'}; claims {n} (without P {miss}); reading: holds {holds}")
    return J, L


def sr3():
    J, L = {}, ["SR-3 r* on the grid " + ", ".join(f"{g:g}" for g in GRID)]
    for tag, label, claims in ANN:
        D = A.load(label)
        famR2 = D["fam"]["F-R2"]
        t = famR2["t_depth"]
        low = {r["claim_id"]: r for r in map(json.loads, open(MAIN / f"results/posthoc/SR_lowgrid_{tag}/power_lowgrid.jsonl"))
               if r.get("ok") and r.get("usable")}
        P, O, papers, d25 = [], [], [], []
        for cid in famR2["discovered"]:
            hi_ = D["power"].get(cid)
            lo_ = low.get(cid)
            if not hi_ or not hi_.get("ok") or not hi_.get("usable") or not lo_:
                continue
            ph, pl = A.interp_P(hi_["P"], t), A.interp_P(lo_["P"], t)
            d25.append(abs(pl[-1] - ph[0]))
            P.append(np.concatenate([pl[:-1], ph]))
            O.append(float(famR2["discovered"][cid]))
            papers.append(D["claims"][cid]["paper_id"])
        P, O = np.array(P), np.array(O)
        bs = ep.bootstrap_rstar(P, O, papers, B=A.B, seed=A.SEED, grid=GRID)
        S = P.sum(axis=0)
        pt = bs["point"]
        J[tag] = dict(claims=len(O), O=float(O.sum()), S=dict(zip([f"{g:g}" for g in GRID], S.tolist())),
                      rstar=pt["rstar"], bound=pt["bound"], ci=[float(x) for x in bs["ci95"]],
                      share_below=bs["share_below"], max_diff_at_025=float(max(d25)) if d25 else None)
        L.append(f"{tag}: claims {len(O)}; observed {O.sum():.0f}; expected at r = 0 {S[0]:.2f}, 0.1 {S[2]:.2f}, 0.25 {S[5]:.2f}, "
                 f"0.5 {S[6]:.2f}, 1 {S[8]:.2f}; r* = {fr(pt['rstar']) if pt['rstar'] is not None else pt['bound']} "
                 f"95% CI [{fr(bs['ci95'][0])}, {fr(bs['ci95'][1])}] (share of resamples below 0: {bs['share_below']:.3f}); "
                 f"check at 0.25: max |P_low - P_A1| = {max(d25) if d25 else float('nan'):.2e}")
    return J, L


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in (("sr1", sr1), ("sr2", sr2), ("sr3", sr3)):
        if which in (name, "all"):
            J, L = f()
            json.dump(J, open(OUT / f"{name}.json", "w"), indent=1, default=float)
            (OUT / f"{name}.txt").write_text("\n".join(L) + "\n")
            print("\n".join(L))


if __name__ == "__main__":
    main()
