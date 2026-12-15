#!/usr/bin/env python3
"""Methods validation M1 / M2 analysis (provenance/methods_validation_M_plan_20261121.txt). Reads the claim-level
e-value banks of m12_banks.py (development data D only) and simulates literatures:
  replicate k: e_i = OBSERVED bank draw k of claim i at its true r_i -> e-BH (q = 0.10) -> O_i; t = m / (q max(R, 1));
  P_i(r) = share of claim i's P bank with e >= t on the D21 grid; r* = expected_power_A1.solve_rstar; 95% CI by
  bootstrap_rstar (cluster bootstrap over papers, B = 300 per replicate for speed).
Scenarios and success criteria exactly as in the plan. Writes results/methods/m12_results.txt / .json.
usage: m12_analyze.py [--reps 200] [--B 300]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import expected_power_A1 as ep  # noqa: E402
sys.path.insert(0, str(MAIN / "engine/fig3/scripts/stats"))
import evalues as ev  # noqa: E402

Q = 0.10
R_BANK = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
GRID = R_BANK[1:]
OUT = MAIN / "results/methods"


def load(cond):
    z = np.load(OUT / f"banks_{cond}.npz")
    meta = json.load(open(OUT / f"banks_{cond}_meta.json"))
    return z["obs"], z["P"], meta


def P_at(Pb, t):
    """(claims, grid) exceedance probabilities at threshold t (grid = r_bank[1:])."""
    return (Pb[:, 1:, :] >= t).mean(axis=2)


def rnum(sol):
    return ep._rnum(sol)


def run(obs, Pb, papers, ridx, reps, B, seed):
    """ridx: per-claim index into R_BANK (true r_i). Returns per-replicate records."""
    m = obs.shape[0]
    out = []
    for k in range(reps):
        e = obs[np.arange(m), ridx, k]
        O = ev.ebh(e, Q).astype(float)
        R = int(O.sum())
        t = m / (Q * max(R, 1))
        P = P_at(Pb, t)
        bs = ep.bootstrap_rstar(P, O, papers, B=B, seed=seed + k)
        out.append(dict(R=R, t=t, rstar=rnum(bs["point"]), lo=bs["ci95"][0], hi=bs["ci95"][1], raw=float(O.mean())))
    return out


def target_dagger(Pb, ridx, t):
    """power-equivalent size: solves sum_i P_i(r) = sum_i P_i(r_i) at depth t (P_i(r_i) from the bank, r_i = 0 allowed)."""
    full = (Pb >= t).mean(axis=2)                      # (claims, len(R_BANK))
    expected = full[np.arange(len(ridx)), ridx].sum()
    return rnum(ep.solve_rstar(full[:, 1:], np.array([expected])))


def summ(recs, target):
    r = np.array([x["rstar"] for x in recs])
    lo = np.array([x["lo"] for x in recs])
    hi = np.array([x["hi"] for x in recs])
    fin = np.isfinite(r)
    med = float(np.median(np.where(fin, r, np.where(r < 0, 0.25, 1.5))))   # below / above grid -> grid edge for the median
    cov = float(np.mean((lo <= target) & (target <= hi)))
    return dict(median=med, iqr=[float(np.percentile(np.where(fin, r, np.where(r < 0, 0.25, 1.5)), 25)),
                                 float(np.percentile(np.where(fin, r, np.where(r < 0, 0.25, 1.5)), 75))],
                share_below_grid=float(np.mean(r == -np.inf)), share_above_grid=float(np.mean(r == np.inf)),
                coverage=cov, bias=(med - target if np.isfinite(target) else None), target=target,
                raw_rate=float(np.mean([x["raw"] for x in recs])), mean_R=float(np.mean([x["R"] for x in recs])),
                hi_below_05=float(np.mean(hi < 0.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--m2only", default="", help="amendment M-3: run only M2 on banks noise70<SUFFIX> / noise50<SUFFIX>")
    ap.add_argument("--shared", action="store_true", help="amendment M-4: M1-S on the shared-noise OBSERVED bank")
    ap.add_argument("--pc", action="store_true", help="plan PC step 1 (joint P bank, design-effect CI), D only")
    a = ap.parse_args()
    L, J = ["METHODS VALIDATION M1 / M2 (development data D only; provenance/methods_validation_M_plan_20261121.txt)", ""], {}
    obs, Pb, meta = load("clean")
    papers = np.array([c["paper_id"] for c in meta["claims"]])
    ids = [c["claim_id"] for c in meta["claims"]]
    m = len(ids)
    if a.shared:
        shared_section(a, obs, Pb, ids, papers)
        return
    if a.pc:
        pc_section(a, ids, papers)
        return
    if a.m2only:
        L[0] += f" -- M2 only, banks noise70{a.m2only} / noise50{a.m2only} (amendment M-3)"
        m2_section(a, obs, Pb, ids, L, J, a.m2only)
        (OUT / f"m2{a.m2only}_results.txt").write_text("\n".join(L) + "\n")
        json.dump(J, open(OUT / f"m2{a.m2only}_results.json", "w"), default=float)
        print("\n".join(L))
        return
    rng = np.random.default_rng(20261124)
    scen = {"H0": np.zeros(m, int), "H25": np.full(m, 1), "H50": np.full(m, 2), "H100": np.full(m, 4),
            "MIX": np.where(rng.random(m) < 0.3, 4, 0), "HET": rng.integers(0, 5, m)}
    L.append(f"clean banks: {m} claims ({meta['n_obs']} observed / {meta['n_p']} P draws per r); skipped {meta['skipped']}")
    for s, ridx in scen.items():
        recs = run(obs, Pb, papers, ridx, a.reps, a.B, 1000)
        tmed = float(np.median([x["t"] for x in recs]))
        target = {"H0": 0.0, "H25": 0.25, "H50": 0.5, "H100": 1.0}.get(s)
        if target is None:
            target = target_dagger(Pb, ridx, tmed)
        J[s] = summ(recs, target)
        J[s]["records"] = recs
        d = J[s]
        L.append(f"  {s:5s} target {target:.3f}: r* median {d['median']:.3f} IQR [{d['iqr'][0]:.3f}, {d['iqr'][1]:.3f}]; "
                 f"below grid {d['share_below_grid']:.2f}; coverage {d['coverage']:.2f}; raw replication rate "
                 f"{d['raw_rate']:.3f} (mean R {d['mean_R']:.1f}); depth t median {tmed:.0f}")
    # POWER: H50 on the 50% subsample
    obs_h, P_h, meta_h = load("half")
    papers_h = np.array([c["paper_id"] for c in meta_h["claims"]])
    recs = run(obs_h, P_h, papers_h, np.full(len(papers_h), 2), a.reps, a.B, 2000)
    J["POWER"] = summ(recs, 0.5)
    J["POWER"]["records"] = recs
    L.append(f"  POWER (H50, 50% of D) r* median {J['POWER']['median']:.3f}; coverage {J['POWER']['coverage']:.2f}; raw rate "
             f"{J['POWER']['raw_rate']:.3f} vs {J['H50']['raw_rate']:.3f} at full size; claims {len(papers_h)}")
    # criteria M1
    crit = {}
    for s in ("H50", "H100", "MIX", "HET"):
        crit[f"(a) {s}"] = abs(J[s]["bias"]) <= 0.05 and J[s]["coverage"] >= 0.90
    crit["(b) H0"] = J["H0"]["share_below_grid"] >= 0.90 and J["H0"]["hi_below_05"] >= 0.90
    rel = abs(J["POWER"]["raw_rate"] - J["H50"]["raw_rate"]) / max(J["H50"]["raw_rate"], 1e-9)
    crit["(c) POWER"] = rel >= 0.5 and abs(J["POWER"]["median"] - J["H50"]["median"]) <= 0.05
    L.append("  M1 criteria: " + "; ".join(f"{k} {'MET' if v else 'NOT MET'}" for k, v in crit.items())
             + f" (raw-rate relative change {rel:.2f})")
    J["M1_criteria"] = crit
    m2_section(a, obs, Pb, ids, L, J, "")
    (OUT / "m12_results.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "m12_results.json", "w"), default=float)
    print("\n".join(L))


def _bank(cond, key, ids):
    z = np.load(OUT / f"banks_{cond}.npz")
    meta = json.load(open(OUT / f"banks_{cond}_meta.json"))
    assert [c["claim_id"] for c in meta["claims"]] == ids, f"{cond}: claims differ from the clean bank"
    return z[key]


def ci_b(rec, f_lo, f_hi):
    """Remedy B: CI_B = r_hat + f (CI - r_hat); f of the nearer grid scenario (H50 if r_hat < 0.75, else H100)."""
    r, lo, hi = rec["rstar"], rec["lo"], rec["hi"]
    if not np.isfinite(r):
        return lo, hi
    f = f_lo if r < 0.75 else f_hi
    return (r + f * (lo - r) if np.isfinite(lo) else lo), (r + f * (hi - r) if np.isfinite(hi) else hi)


def pc_section(a, ids, papers):
    """plan PC step 1 (provenance/posthoc_PC_rstar_calibration_20261122.txt), D only."""
    obs_s, obs_ck, obs_s2 = (_bank(c, "obs", ids) for c in ("shared", "claimkeys", "shared2"))
    Pj = _bank("joint", "P", ids)
    m = len(ids)
    rng = np.random.default_rng(20261124)                       # identical scenario draws to M1
    scen = {"H0": np.zeros(m, int), "H25": np.full(m, 1), "H50": np.full(m, 2), "H100": np.full(m, 4),
            "MIX": np.where(rng.random(m) < 0.3, 4, 0), "HET": rng.integers(0, 5, m)}
    L = ["PLAN PC STEP 1 (D only): joint-option P bank (Remedy A) and design-effect CI (Remedy B)", ""]
    J = {}
    # B1: design effect from the independent replicas (shared2 vs claimkeys), joint P
    f = {}
    for s in ("H50", "H100"):
        rs2 = run(obs_s2, Pj, papers, scen[s], a.reps, a.B, 6000)
        rck = run(obs_ck, Pj, papers, scen[s], a.reps, a.B, 5000)
        sd2 = float(np.std([x["rstar"] for x in rs2 if np.isfinite(x["rstar"])]))
        sdk = float(np.std([x["rstar"] for x in rck if np.isfinite(x["rstar"])]))
        f[s] = sd2 / sdk
        J[f"B1_{s}"] = dict(sd_shared2=sd2, sd_claimkeys=sdk, f=f[s], cov_claimkeys=summ(rck, {"H50": 0.5, "H100": 1.0}[s])["coverage"])
        L.append(f"  B1 {s}: SD r* shared-keys {sd2:.4f} vs claim-keys {sdk:.4f} -> f = {f[s]:.3f}; cluster-CI coverage with "
                 f"claim-keys {J[f'B1_{s}']['cov_claimkeys']:.2f}")
    # A1 + B2 on the M1-S literatures (shared OBSERVED bank) with the joint P bank
    crit = {}
    for s in ("H0", "H50", "H100", "MIX", "HET"):
        recs = run(obs_s, Pj, papers, scen[s], a.reps, a.B, 1000)
        tmed = float(np.median([x["t"] for x in recs]))
        target = {"H0": 0.0, "H50": 0.5, "H100": 1.0}.get(s)
        if target is None:
            target = target_dagger(Pj, scen[s], tmed)
        d = summ(recs, target)
        cb = [ci_b(x, f["H50"], f["H100"]) for x in recs]
        covB = float(np.mean([(lo <= target <= hi) for lo, hi in cb]))
        hiB05 = float(np.mean([hi < 0.5 for lo, hi in cb]))
        d.update(coverage_B=covB, hi_below_05_B=hiB05)
        J[s] = d
        L.append(f"  {s:5s} target {target:.3f}: r* median {d['median']:.3f} (bias {d['median'] - target:+.3f}); cluster-CI "
                 f"coverage {d['coverage']:.2f}; CI_B coverage {covB:.2f}; mean R {d['mean_R']:.1f}")
        if s == "H0":
            crit["B2 H0 (M1 b)"] = d["share_below_grid"] >= 0.90 and hiB05 >= 0.90
        elif s in ("H50", "H100"):
            crit[f"A1 {s} bias"] = abs(d["median"] - target) <= (0.01 if s == "H50" else 0.02)
            crit[f"B2 {s} coverage"] = covB >= 0.90
        else:
            crit[f"B2 {s} (M1 a)"] = abs(d["median"] - target) <= 0.05 and covB >= 0.90
    L.append("  criteria: " + "; ".join(f"{k} {'MET' if v else 'NOT MET'}" for k, v in crit.items()))
    L.append(f"  STEP 1 overall: {'MET' if all(crit.values()) else 'NOT MET'}")
    J["f"], J["criteria"], J["met"] = f, crit, bool(all(crit.values()))
    (OUT / "pc_step1.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "pc_step1.json", "w"), default=float)
    print("\n".join(L))


def shared_section(a, obs, Pb, ids, papers):
    """M1-S (amendment M-4): M1 scenarios with the shared-noise OBSERVED bank and the clean P bank; same seeds as M1."""
    z = np.load(OUT / "banks_shared.npz")
    meta_s = json.load(open(OUT / "banks_shared_meta.json"))
    ids_s = [c["claim_id"] for c in meta_s["claims"]]
    assert ids_s == ids, "shared bank must hold the same claims, in the same order, as the clean bank"
    obs_s = z["obs"]
    m = len(ids)
    J1 = json.load(open(OUT / "m12_results.json"))
    rng = np.random.default_rng(20261124)                       # identical scenario draws to M1
    scen = {"H0": np.zeros(m, int), "H25": np.full(m, 1), "H50": np.full(m, 2), "H100": np.full(m, 4),
            "MIX": np.where(rng.random(m) < 0.3, 4, 0), "HET": rng.integers(0, 5, m)}
    L = ["METHODS VALIDATION M1-S (amendment M-4): shared-noise literatures, D only; clean P bank", "",
         f"{m} claims; OBSERVED draws share participant keys across claims", ""]
    J, crit = {}, {}
    for s in ("H0", "H50", "H100", "MIX", "HET"):
        ridx = scen[s]
        recs = run(obs_s, Pb, papers, ridx, a.reps, a.B, 1000)
        tmed = float(np.median([x["t"] for x in recs]))
        target = {"H0": 0.0, "H50": 0.5, "H100": 1.0}.get(s)
        if target is None:
            target = target_dagger(Pb, ridx, tmed)
        d = summ(recs, target)
        d["records"] = recs
        J[s] = d
        sd_s = float(np.std([x["rstar"] for x in recs if np.isfinite(x["rstar"])])) if s != "H0" else float("nan")
        sd_i = float(np.std([x["rstar"] for x in J1[s]["records"] if np.isfinite(x["rstar"])])) if s != "H0" else float("nan")
        w_s = float(np.median([x["hi"] - x["lo"] for x in recs if np.isfinite(x["hi"] - x["lo"])] or [np.nan]))
        d.update(sd_rstar=sd_s, sd_rstar_indep=sd_i, ci_width=w_s, sd_R=float(np.std([x["R"] for x in recs])),
                 sd_R_indep=float(np.std([x["R"] for x in J1[s]["records"]])))
        L.append(f"  {s:5s} target {target:.3f}: r* median {d['median']:.3f}; coverage {d['coverage']:.2f} "
                 f"(independent M1 {J1[s]['coverage']:.2f}); SD r* {sd_s:.3f} vs {sd_i:.3f} independent; median CI width "
                 f"{w_s:.3f}; mean R {d['mean_R']:.1f} (SD {d['sd_R']:.1f} vs {d['sd_R_indep']:.1f}); raw rate {d['raw_rate']:.3f}")
        if s == "H0":
            crit["(b) H0"] = d["share_below_grid"] >= 0.90 and d["hi_below_05"] >= 0.90
        else:
            crit[f"(a) {s}"] = abs(d["bias"]) <= 0.05 and d["coverage"] >= 0.90
    L.append("  M1-S criteria: " + "; ".join(f"{k} {'MET' if v else 'NOT MET'}" for k, v in crit.items()))
    J["criteria"] = crit
    (OUT / "m1s_results.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "m1s_results.json", "w"), default=float)
    print("\n".join(L))


def m2_section(a, obs, Pb, ids, L, J, sfx):
    # M2: noise conditions, H50, on the claims present in the noise banks (numeric outcomes), vs clean on the same claims
    L.append("")
    m2 = {}
    for cond in (f"noise70{sfx}", f"noise50{sfx}"):
        o2, Pw2, meta2 = load(cond)
        ids2 = [c["claim_id"] for c in meta2["claims"]]
        sel = np.array([ids.index(c) for c in ids2])
        pp = np.array([c["paper_id"] for c in meta2["claims"]])
        if "clean_same" not in m2:
            rc = run(obs[sel], Pb[sel], pp, np.full(len(sel), 2), a.reps, a.B, 3000)
            m2["clean_same"] = summ(rc, 0.5)
        rn = run(o2, Pw2, pp, np.full(len(sel), 2), a.reps, a.B, 4000)
        m2[cond] = summ(rn, 0.5)
        m2[cond]["records"] = rn
    n70, n50 = f"noise70{sfx}", f"noise50{sfx}"
    for k in ("clean_same", n70, n50):
        d = m2[k]
        L.append(f"  M2 {k:10s}: r* median {d['median']:.3f}; coverage {d['coverage']:.2f}; raw replication rate {d['raw_rate']:.3f}")
    c2 = {"rho 0.7": abs(m2[n70]["median"] - m2["clean_same"]["median"]) <= 0.05,
          "rho 0.5": abs(m2[n50]["median"] - m2["clean_same"]["median"]) <= 0.10,
          "raw rate monotone": m2["clean_same"]["raw_rate"] > m2[n70]["raw_rate"] > m2[n50]["raw_rate"]}
    L.append("  M2 criteria: " + "; ".join(f"{k} {'MET' if v else 'NOT MET'}" for k, v in c2.items()))
    J["M2"] = m2
    J["M2_criteria"] = c2


if __name__ == "__main__":
    main()
