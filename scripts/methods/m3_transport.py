#!/usr/bin/env python3
"""Methods validation M3 (provenance/methods_validation_M_plan_20261121.txt). DEVELOPMENT DATA (role D) ONLY.
Exposure matching vs equal-n subsampling in transport comparisons, on pseudo-strata of D with known truth:
  T0  random 50/50 pseudo-groups PW / PG (identical effects by construction);
  T1  composition difference: P(PG) = 0.6 if cognitively unimpaired (CN), 0.25 if MCI / dementia, 0.5 if missing
      (identical effects within diagnosis; narrower disease range in PG);
  T2  true effect difference: T0 groups, PG slope halved in every claim chunk (y <- y - 0.5 b (x - mean x), b = pooled
      chunk OLS slope; numeric / ordered outcomes only; binary-outcome claims are skipped and counted).
Modes as scripts/posthoc/ph_f4_diag.py: n (original equal-n F4a subsampling), c (same-size random control), x
(exposure-matched). The F4a machinery (e-values, min over options, product over chunks, 200 subsamples, e-BH per family
within each subsample, cluster bootstrap over papers) is reused; F4_COHORTS = all internal D cohorts.
Writes results/methods/m3_transport.txt / .json (aggregates only).
usage: m3_transport.py [--workers 32] [--limit N]"""
import argparse
import json
import math
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts/posthoc"))
import run_confirm as RC  # noqa: E402
import analyze_main_A1 as AM  # noqa: E402
import ph_f4_diag as PH  # noqa: E402

pc = RC.pc
SEED = 20261125
SCEN = None


def assign(DF, scen, k=0):
    sid = [SEED, {"T0": 0, "T1": 1, "T1b": 3, "T2": 0}[scen]] + ([k] if k else [])   # T2 uses the T0 groups; k > 0: null splits (M-2)
    rng = np.random.default_rng(sid)
    u = rng.random(len(DF))
    if scen == "T1":
        dx = DF["diagnosis"]
        p = np.where(dx.eq("CN"), 0.6, np.where(dx.isin(["MCI", "Dementia"]), 0.25, 0.5))
    elif scen == "T1b":                                     # amendment M-1: exposure-range composition (amyloid)
        a = pc._num(DF["amyloid_cortical_composite_suvr"])
        rank = a.groupby([DF["cohort"], DF["amyloid_tracer"]]).rank(pct=True)
        p = np.where(rank.isna(), 0.5, np.where(rank <= 0.5, 0.65, 0.35))
    else:
        p = np.full(len(DF), 0.5)
    return np.where(u < p, "PG", "PW")


def _attenuate(tG, tW):
    """halve the PG slope: y <- y - 0.5 b (x - mean x) on PG rows, b = pooled chunk OLS slope of y on x."""
    x = np.concatenate([tG["x0"].to_numpy(float), tW["x0"].to_numpy(float)])
    y = np.concatenate([tG["y"].to_numpy(float), tW["y"].to_numpy(float)])
    b = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)) if np.var(x) > 0 else 0.0
    t = tG.copy()
    t["y"] = t["y"] - 0.5 * b * (t["x0"] - t["x0"].mean())
    return t


def f4a(args):
    """ph_f4_diag._f4a_ph with an optional PG-slope attenuation (T2); otherwise identical."""
    i, mode = args
    c = RC.CLAIMS[i]
    fe = RC._fast_slope_e
    S = RC.F4_SUBSAMPLES
    try:
        opts = [dict(sp, frame=None) for sp in RC._me_options(c)]
        out = {"claim_id": c["claim_id"], "ok": True, "eligible": {}, "e_G": {}, "e_W": {}, "skipped_binary": 0}
        if not opts:
            return out
        if SCEN == "T2" and any(sp["y_mode"] == "binary" for sp in opts):
            out["skipped_binary"] = 1
            return out
        d = RC.DF[RC.DF["cohort"].isin(RC.F4_COHORTS) & ~RC.DF["cohort"].isin(set(c["sources"]))]
        rng = np.random.default_rng([RC.SEED, zlib.crc32(c["claim_id"].encode())])
        rngx = np.random.default_rng([RC.SEED, zlib.crc32(c["claim_id"].encode()), 1 if mode == "x" else 2])
        G = RC.F4_GROUPS[0]
        eG_opt, eW_opt = [], []
        for sp in opts:
            logit = sp["y_mode"] == "binary"
            eG, eW = np.ones(S), np.ones(S)
            used = 0
            for ch, g in d.groupby(pc.chunk(sp, d)):
                gG, gW = g[g["race_ethnicity"].eq(G)], g[g["race_ethnicity"].eq(RC.F4_REF)]
                if (len(gG) < RC.F4_MIN or len(gW) < RC.F4_MIN or not pc.sample(sp, gG)["eligible"]
                        or not pc.sample(sp, gW)["eligible"]):
                    continue
                tG, tW = pc.table(sp, gG), pc.table(sp, gW)
                n = min(len(tG), len(tW))
                if n < RC.F4_MIN:
                    continue
                if SCEN == "T2":
                    tG = _attenuate(tG, tW)
                if mode == "n":
                    used += 1
                    full_G = fe(tG, sp["s"], logit, sp["adjust"]) if len(tG) == n else None
                    full_W = fe(tW, sp["s"], logit, sp["adjust"]) if len(tW) == n else None
                    for k in range(S):
                        eg = full_G if len(tG) == n else fe(tG.iloc[rng.choice(len(tG), n, replace=False)], sp["s"], logit, sp["adjust"])
                        ew = full_W if len(tW) == n else fe(tW.iloc[rng.choice(len(tW), n, replace=False)], sp["s"], logit, sp["adjust"])
                        eG[k] *= eg if eg is not None else 1.0
                        eW[k] *= ew if ew is not None else 1.0
                    continue
                plan = PH._matched_plan(tG, tW)
                if plan is None:
                    continue
                used += 1
                iG, iW, tgt = plan
                if mode == "c":
                    T = int(tgt.sum())
                    iG, iW, tgt = [np.arange(len(tG))], [np.arange(len(tW))], np.array([T])
                g_full = all(t >= len(ix) for ix, t in zip(iG, tgt))
                full_G = fe(tG.iloc[PH._draw(rngx, iG, tgt)], sp["s"], logit, sp["adjust"]) if g_full else None
                for k in range(S):
                    eg = full_G if g_full else fe(tG.iloc[PH._draw(rngx, iG, tgt)], sp["s"], logit, sp["adjust"])
                    ew = fe(tW.iloc[PH._draw(rngx, iW, tgt)], sp["s"], logit, sp["adjust"])
                    eG[k] *= eg if eg is not None else 1.0
                    eW[k] *= ew if ew is not None else 1.0
            if used:
                eG_opt.append(eG)
                eW_opt.append(eW)
        if eG_opt:
            out["eligible"][G] = True
            out["e_G"][G] = np.minimum.reduce(eG_opt).tolist()
            out["e_W"][G] = np.minimum.reduce(eW_opt).tolist()
        return out
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


def summarize(res, paper, G="PG"):
    rows = {r["claim_id"]: r for r in res if r.get("ok") and r.get("eligible", {}).get(G)}
    return rows


def main():
    global SCEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--null", type=int, default=0, help="amendment M-2: K random T0 splits, point estimates only")
    a = ap.parse_args()
    t0 = time.time()
    assert RC.gate(["D"]) == "rehearsal"
    DF0, _ = RC.load_tables(["D"])
    claims, integ = RC.load_claims("ensemble_v1", "primary", list(DF0.columns))
    idx = [i for i, c in enumerate(claims) if c["rec"]["readings"].get("ME")]
    if a.limit:
        idx = idx[:a.limit]
    paper = {c["claim_id"]: c["paper_id"] for c in claims}
    RC.CLAIMS = claims
    RC.F4_COHORTS = list(RC.INTERNAL)
    RC.F4_GROUPS = ["PG"]
    RC.F4_REF = "PW"
    if a.null:                                      # amendment M-2: split-permutation null (T0 splits k = 1..K)
        SCEN = "T0"
        recs = []
        for k in range(1, a.null + 1):
            DF = DF0.copy()
            DF["race_ethnicity"] = assign(DF, "T0", k)
            RC.DF = DF                                  # set BEFORE forking the pool
            out = {}
            with Pool(a.workers) as pool:
                for mode in ("n", "c", "x"):
                    out[mode] = pool.map(f4a, [(i, mode) for i in idx], chunksize=1)
            common = sorted(set.intersection(*[set(summarize(out[m], paper)) for m in ("n", "c", "x")]))
            rec = dict(k=k, claims=len(common))
            for mode in ("n", "c", "x"):
                rows = summarize(out[mode], paper)
                pG, pW = PH.f4a_rates([rows[c] for c in common], "PG")
                rec[f"gap_{mode}"] = float((pG - pW).mean())
            rec["change_x_minus_c"] = rec["gap_x"] - rec["gap_c"]
            recs.append(rec)
            print(json.dumps(rec), flush=True)
        S = {}
        for key in ("gap_n", "gap_c", "gap_x", "change_x_minus_c"):
            v = np.array([r[key] for r in recs])
            S[key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), p2_5=float(np.percentile(v, 2.5)),
                          p97_5=float(np.percentile(v, 97.5)))
        out_d = MAIN / "results/methods"
        json.dump(dict(K=a.null, summary=S, records=recs), open(out_d / "m3_null.json", "w"), indent=1)
        Ln = [f"M3 split-permutation null (amendment M-2): K = {a.null} random 50/50 splits of D; {len(idx)} claims"]
        Ln += [f"  {k:18s} mean {v['mean']:+.4f}  SD {v['sd']:.4f}  95% range [{v['p2_5']:+.4f}, {v['p97_5']:+.4f}]" for k, v in S.items()]
        (out_d / "m3_null.txt").write_text("\n".join(Ln) + "\n")
        print("\n".join(Ln))
        return
    L = ["METHODS VALIDATION M3 (development data D only; provenance/methods_validation_M_plan_20261121.txt)",
         f"claims with a paired ME: {len(idx)}; cohorts: {RC.F4_COHORTS}", ""]
    J = {}
    for scen in ("T0", "T1", "T1b", "T2"):
        SCEN = scen
        DF = DF0.copy()
        DF["race_ethnicity"] = assign(DF, scen)
        RC.DF = DF
        L.append(f"{scen}: PG share {np.mean(DF['race_ethnicity'] == 'PG'):.3f}; impaired share PG "
                 f"{DF.loc[DF.race_ethnicity == 'PG', 'diagnosis'].isin(['MCI', 'Dementia']).mean():.3f} vs PW "
                 f"{DF.loc[DF.race_ethnicity == 'PW', 'diagnosis'].isin(['MCI', 'Dementia']).mean():.3f}")
        out = {}
        with Pool(a.workers) as pool:
            for mode in ("n", "c", "x"):
                out[mode] = pool.map(f4a, [(i, mode) for i in idx], chunksize=1)
        common = set.intersection(*[set(summarize(out[m], paper)) for m in ("n", "c", "x")])
        common = sorted(common)
        J[scen] = {}
        for mode in ("n", "c", "x"):
            rows = summarize(out[mode], paper)
            rr = [rows[c] for c in common]
            pG, pW = PH.f4a_rates(rr, "PG")
            g, ci = AM.cluster_boot_mean(list(pG - pW), [paper[c] for c in common])
            J[scen][mode] = dict(gap=g, ci=ci, rate_G=float(pG.mean()), rate_W=float(pW.mean()), claims=len(common))
            L.append(f"  mode {mode}: claims {len(common)}; rates PG {pG.mean():.3f}, PW {pW.mean():.3f}; gap {g:+.3f} "
                     f"[{ci[0]:+.3f}, {ci[1]:+.3f}]")
        if scen == "T1b":                                   # amendment M-1: amyloid-PET-exposure claims
            amy = [c for c in common if next(cc for cc in claims if cc["claim_id"] == c)["x_code"] == "amyloid_pet"]
            J[scen]["amyloid_exposure"] = {}
            for mode in ("n", "c", "x"):
                rows = summarize(out[mode], paper)
                if len(amy) >= 5:
                    pG, pW = PH.f4a_rates([rows[c] for c in amy], "PG")
                    g, ci = AM.cluster_boot_mean(list(pG - pW), [paper[c] for c in amy])
                    J[scen]["amyloid_exposure"][mode] = dict(gap=g, ci=ci, claims=len(amy))
                    L.append(f"    amyloid-exposure claims, mode {mode}: {len(amy)} claims; gap {g:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        sk = sum(r.get("skipped_binary", 0) for r in out["n"] if r.get("ok"))
        exc = sum(1 for m in out for r in out[m] if not r.get("ok"))
        L.append(f"  skipped binary-outcome claims {sk}; exceptions {exc}")
        # criteria (fixed in the plan)
        n_, c_, x_ = J[scen]["n"], J[scen]["c"], J[scen]["x"]
        inc0 = lambda d: d["ci"][0] <= 0 <= d["ci"][1]  # noqa: E731
        if scen == "T0":
            ok = inc0(n_) and inc0(c_) and inc0(x_)
        elif scen in ("T1", "T1b"):
            ok = (not inc0(n_) and n_["gap"] < 0 and not inc0(c_) and c_["gap"] < 0
                  and (abs(x_["gap"]) <= 0.5 * abs(c_["gap"]) or inc0(x_)))
        else:
            ok = (not inc0(x_) and x_["gap"] < 0 and abs(x_["gap"]) >= 0.75 * abs(c_["gap"]))
        J[scen]["criterion_met"] = bool(ok)
        L.append(f"  criterion (plan): {'MET' if ok else 'NOT MET'}")
    L.append(f"\nwall time {time.time() - t0:.0f} s")
    out_d = MAIN / "results/methods"
    out_d.mkdir(parents=True, exist_ok=True)
    (out_d / "m3_transport.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(out_d / "m3_transport.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
