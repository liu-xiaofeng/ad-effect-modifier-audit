#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: PH-A of provenance/posthoc_PH_plan_20261121.txt (Fig 4 diagnostics).
  A0  the F4a computation in mode "n" (original subsampler) must reproduce the sealed f4.json e_G / e_W exactly
  A1  composition of the F4 strata (aggregates; cells n < 11 suppressed)
  A2  signal decomposition of rho_G - rho_W (numeric / ordered outcomes, first ME option, full strata)
  A3  exposure-matched F4a (both strata drawn to G's X distribution within each chunk)
Reuses the frozen run_confirm.py (tables, claims, the F4 constants and _fast_slope_e) and analyze_main_A1.py
(e-BH flags, cluster bootstrap). Nothing frozen is modified.
Outputs results/posthoc/<out>/ph_f4.txt (report) and ph_f4.json (claim-level aggregates for figures; no person rows).
usage: ph_f4_diag.py --roles C1,C2,E --claims ensemble_v1 --sealed confirm/confirm_ensemble_v1/SEALED --out <name>
       [--workers 32] [--limit N]"""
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
import pandas as pd

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import run_confirm as RC  # noqa: E402  (frozen; sets the engine paths)
import analyze_main_A1 as AM  # noqa: E402

pc = RC.pc
S = RC.F4_SUBSAMPLES
NSUP = 11


# ------------------------------------------------------------------------------------------------ A0 / A3: F4a engine
def _bins(xG, xW):
    """bin labels for G and W rows: distinct values if <= 5 in the chunk, else G's quintile edges; W rows outside G's
    observed range [min, max] get no bin (-1, amendment PH-1)."""
    u = np.unique(np.concatenate([xG, xW]))
    if u.size <= 5:
        vals = np.unique(xG)
        bG = np.searchsorted(vals, xG)
        bW = np.where(np.isin(xW, vals), np.searchsorted(vals, xW), -1)
        return bG, bW, len(vals)
    edges = np.quantile(xG, [0.2, 0.4, 0.6, 0.8])
    bW = np.where((xW >= xG.min()) & (xW <= xG.max()), np.searchsorted(edges, xW, side="right"), -1)
    return np.searchsorted(edges, xG, side="right"), bW, 5


def _matched_plan(tG, tW):
    """-> (per-bin index lists for G and W, targets) or None when the matched total is < F4_MIN."""
    xG, xW = tG["x0"].to_numpy(float), tW["x0"].to_numpy(float)
    bG, bW, k = _bins(xG, xW)
    iG = [np.flatnonzero(bG == b) for b in range(k)]
    iW = [np.flatnonzero(bW == b) for b in range(k)]
    nG = np.array([len(i) for i in iG])
    nW = np.array([len(i) for i in iW])
    f = min([1.0] + [nW[b] / nG[b] for b in range(k) if nG[b] > 0])
    tgt = np.floor(f * nG + 1e-9).astype(int)
    if tgt.sum() < RC.F4_MIN:
        return None
    return iG, iW, tgt


def _draw(rng, idx, tgt):
    return np.concatenate([rng.choice(i, t, replace=False) if t < len(i) else i for i, t in zip(idx, tgt) if t > 0])


def _f4a_ph(args):
    """mode 'n': exactly run_confirm._f4a_one (same RNG stream and calls). mode 'x': exposure-matched subsampling.
    mode 'c' (amendment PH-1): the n-matched CONTROL for 'x' - same chunks and the same per-chunk total as 'x', drawn at
    random from each whole stratum, so that 'x' and 'c' differ only in the X distribution."""
    i, mode = args
    c = RC.CLAIMS[i]
    fe = RC._fast_slope_e
    try:
        opts = [dict(sp, frame=None) for sp in RC._me_options(c)]
        out = {"claim_id": c["claim_id"], "ok": True, "eligible": {}, "e_G": {}, "e_W": {}, "n_chunks": {},
               "dropped_by_matching": {}, "sdx_ratio_before": {}, "sdx_ratio_after": {}}
        if not opts:
            return out
        d = RC.DF[RC.DF["cohort"].isin(RC.F4_COHORTS) & ~RC.DF["cohort"].isin(set(c["sources"]))]
        rng = np.random.default_rng([RC.SEED, zlib.crc32(c["claim_id"].encode())])
        rngx = np.random.default_rng([RC.SEED, zlib.crc32(c["claim_id"].encode()), 1 if mode == "x" else 2])
        for G in RC.F4_GROUPS:
            eG_opt, eW_opt, nch, drop, sdb, sda = [], [], 0, 0, [], []
            for sp in opts:
                logit = sp["y_mode"] == "binary"
                eG, eW = np.ones(S), np.ones(S)
                used = 0
                for ch, g in d.groupby(pc.chunk(sp, d)):
                    gG = g[g["race_ethnicity"].eq(G)]
                    gW = g[g["race_ethnicity"].eq(RC.F4_REF)]
                    if (len(gG) < RC.F4_MIN or len(gW) < RC.F4_MIN or not pc.sample(sp, gG)["eligible"]
                            or not pc.sample(sp, gW)["eligible"]):
                        continue
                    tG, tW = pc.table(sp, gG), pc.table(sp, gW)
                    n = min(len(tG), len(tW))
                    if n < RC.F4_MIN:
                        continue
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
                    plan = _matched_plan(tG, tW)
                    if plan is None:
                        drop += 1
                        continue
                    used += 1
                    iG, iW, tgt = plan
                    if mode == "c":                                  # same total, no bin structure, whole strata
                        T = int(tgt.sum())
                        iG, iW, tgt = [np.arange(len(tG))], [np.arange(len(tW))], np.array([T])
                    sx = lambda t: float(t["x0"].std(ddof=1))  # noqa: E731
                    if sx(tG) > 0:
                        sdb.append(math.log(sx(tW) / sx(tG)) if sx(tW) > 0 else np.nan)
                    g_full = all(t >= len(ix) for ix, t in zip(iG, tgt))
                    full_G = fe(tG.iloc[_draw(rngx, iG, tgt)], sp["s"], logit, sp["adjust"]) if g_full else None
                    for k in range(S):
                        jG = None if g_full else _draw(rngx, iG, tgt)
                        jW = _draw(rngx, iW, tgt)
                        eg = full_G if g_full else fe(tG.iloc[jG], sp["s"], logit, sp["adjust"])
                        ew = fe(tW.iloc[jW], sp["s"], logit, sp["adjust"])
                        if k == 0:
                            a, b = tW["x0"].iloc[jW].std(ddof=1), (tG["x0"] if g_full else tG["x0"].iloc[jG]).std(ddof=1)
                            if a > 0 and b > 0:
                                sda.append(math.log(a / b))
                        eG[k] *= eg if eg is not None else 1.0
                        eW[k] *= ew if ew is not None else 1.0
                if used:
                    eG_opt.append(eG)
                    eW_opt.append(eW)
                    nch = max(nch, used)
            out["dropped_by_matching"][G] = drop
            out["sdx_ratio_before"][G] = [float(v) for v in sdb if np.isfinite(v)]
            out["sdx_ratio_after"][G] = [float(v) for v in sda if np.isfinite(v)]
            if eG_opt:
                out["eligible"][G] = True
                out["e_G"][G] = np.minimum.reduce(eG_opt).tolist()
                out["e_W"][G] = np.minimum.reduce(eW_opt).tolist()
                out["n_chunks"][G] = nch
        return out
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


def f4a_rates(rows, G):
    """as analyze_main_A1 (D26.7): e-BH per family within each subsample; per-claim discovery rates."""
    eg = np.array([r["e_G"][G] for r in rows])
    ew = np.array([r["e_W"][G] for r in rows])
    pG, pW = np.zeros(len(rows)), np.zeros(len(rows))
    for k in range(ew.shape[1]):
        dg, _ = AM.ebh_flags({r["claim_id"]: eg[i, k] for i, r in enumerate(rows)})
        dk, _ = AM.ebh_flags({r["claim_id"]: ew[i, k] for i, r in enumerate(rows)})
        pG += np.array([dg[r["claim_id"]] for r in rows], float)
        pW += np.array([dk[r["claim_id"]] for r in rows], float)
    return pG / ew.shape[1], pW / ew.shape[1]


# ------------------------------------------------------------------------------------------------ A2: decomposition
def _decomp_one(args):
    i, = args
    c = RC.CLAIMS[i]
    try:
        me = RC._me_options(c)
        out = {"claim_id": c["claim_id"], "ok": True, "binary": False, "G": {}}
        if not me:
            return out
        sp = dict(me[0], frame=None)
        if sp["y_mode"] == "binary":
            out["binary"] = True
            return out
        d = RC.DF[RC.DF["cohort"].isin(RC.F4_COHORTS) & ~RC.DF["cohort"].isin(set(c["sources"]))]
        s = float(sp["s"])
        for G in RC.F4_GROUPS:
            rows = []
            for ch, g in d.groupby(pc.chunk(sp, d)):
                gG = g[g["race_ethnicity"].eq(G)]
                gW = g[g["race_ethnicity"].eq(RC.F4_REF)]
                if (len(gG) < RC.F4_MIN or len(gW) < RC.F4_MIN or not pc.sample(sp, gG)["eligible"]
                        or not pc.sample(sp, gW)["eligible"]):
                    continue
                tG, tW = pc.table(sp, gG), pc.table(sp, gW)
                if min(len(tG), len(tW)) < RC.F4_MIN:
                    continue
                xg, yg = tG["x0"].to_numpy(float), tG["y"].to_numpy(float)
                xw, yw = tW["x0"].to_numpy(float), tW["y"].to_numpy(float)
                xp, yp = np.concatenate([xg, xw]), np.concatenate([yg, yw])
                SX, SY = xp.std(ddof=1), yp.std(ddof=1)
                st = {}
                ok = SX > 0 and SY > 0
                for lab, x, y in (("G", xg, yg), ("W", xw, yw)):
                    sx, sy = x.std(ddof=1), y.std(ddof=1)
                    if not (sx > 0 and sy > 0):
                        ok = False
                        break
                    b = float(np.cov(x, y, ddof=1)[0, 1] / sx ** 2)
                    rho = float(np.corrcoef(x, y)[0, 1])
                    st[lab] = dict(sx=sx, sy=sy, beta=s * b * SX / SY, kappa=(sx / SX) / (sy / SY), rho=s * rho,
                                   rsd=sy * math.sqrt(max(1 - rho ** 2, 0.0)))
                if not ok:
                    continue
                bG, bW, kG, kW = st["G"]["beta"], st["W"]["beta"], st["G"]["kappa"], st["W"]["kappa"]
                rows.append(dict(w=len(xg) + len(xw), gap=st["G"]["rho"] - st["W"]["rho"],
                                 slope1=(bG - bW) * kW, design1=bG * (kG - kW),
                                 slope2=(bG - bW) * kG, design2=bW * (kG - kW),
                                 slopeS=(bG - bW) * (kG + kW) / 2, designS=(kG - kW) * (bG + bW) / 2,
                                 rhoG=st["G"]["rho"], rhoW=st["W"]["rho"],
                                 lsx=math.log(st["G"]["sx"] / st["W"]["sx"]), lsy=math.log(st["G"]["sy"] / st["W"]["sy"]),
                                 lrsd=(math.log(st["G"]["rsd"] / st["W"]["rsd"]) if st["G"]["rsd"] > 0 and st["W"]["rsd"] > 0 else np.nan)))
            if rows:
                w = np.array([r["w"] for r in rows], float)
                agg = {k: float(np.nansum(w * np.array([r[k] for r in rows])) / w[np.isfinite([r[k] for r in rows])].sum())
                       for k in rows[0] if k != "w"}
                agg["chunks"] = len(rows)
                out["G"][G] = agg
        return out
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


# ------------------------------------------------------------------------------------------------ A1: composition
def composition():
    d = RC.DF[RC.DF["cohort"].isin(RC.F4_COHORTS) & RC.DF["race_ethnicity"].isin([RC.F4_REF] + RC.F4_GROUPS)].copy()
    amy, _ = pc._mod_values(dict(kind="binary", base="amyloid_positive", value=None), d)
    d["_amy"] = amy
    d["_imp"] = np.where(d["diagnosis"].notna(), d["diagnosis"].isin(["MCI", "Dementia"]).astype(float), np.nan)
    L = []
    for (co, ra), g in d.groupby(["cohort", "race_ethnicity"]):
        if len(g) < NSUP:
            L.append(f"  {co:8s} {ra:9s} n < {NSUP} (suppressed)")
            continue

        def pct(col):
            v = g[col].dropna()
            return f"{100 * v.mean():5.1f}% (n {len(v)})" if len(v) >= NSUP else "suppressed"
        L.append(f"  {co:8s} {ra:9s} n {len(g):5d}; age {g['age'].mean():5.1f}; educ {g['education_years'].mean():4.1f}; "
                 f"female {pct('female')}; APOE e4 {pct('apoe4_carrier')}; impaired {pct('_imp')}; amyloid+ {pct('_amy')}")
    return L


# ------------------------------------------------------------------------------------------------ main
def boot_ci(vals, papers):
    m, ci = AM.cluster_boot_mean(vals, papers)
    return m, ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--sealed", required=True, help="folder with the sealed f4.json of this claim list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    roles = a.roles.split(",")
    RC.gate(roles)
    RC.DF, _ = RC.load_tables(roles)
    RC.CLAIMS, integ = RC.load_claims(a.claims, "primary", list(RC.DF.columns))
    assert integ["record_mismatch_vs_stored"] == 0 and integ["recompile_failed"] == 0, integ
    idx = [i for i, c in enumerate(RC.CLAIMS) if c["rec"]["readings"].get("ME")]
    if a.limit:
        idx = idx[:a.limit]
    paper = {c["claim_id"]: c["paper_id"] for c in RC.CLAIMS}
    with Pool(a.workers) as pool:
        A0 = pool.map(_f4a_ph, [(i, "n") for i in idx], chunksize=1)
        A3 = pool.map(_f4a_ph, [(i, "x") for i in idx], chunksize=1)
        A3c = pool.map(_f4a_ph, [(i, "c") for i in idx], chunksize=1)
        A2 = pool.map(_decomp_one, [(i,) for i in idx], chunksize=1)
    out = MAIN / "results/posthoc" / a.out
    out.mkdir(parents=True, exist_ok=True)
    L = [f"POST HOC (provenance/posthoc_PH_plan_20261121.txt), PH-A. Claims {a.claims}; roles {roles}; sealed {a.sealed}.",
         f"Claims with a paired ME: {len(idx)}. Exceptions: A0 {sum(not r['ok'] for r in A0)}, A3 {sum(not r['ok'] for r in A3)}, "
         f"A3 control {sum(not r['ok'] for r in A3c)}, A2 {sum(not r['ok'] for r in A2)}.", ""]
    # A0
    sealed = {r["claim_id"]: r for r in json.load(open(MAIN / a.sealed / "f4.json"))["f4a"] if r.get("ok")}
    # amendment PH-1: floating point differs across CPU types (AMD / Intel nodes), so A0 checks (i) the relative
    # difference of every e-value (<= 1e-6) and (ii) that the per-claim F4a discovery rates are IDENTICAL.
    mx, mrel, nchk, miss = 0.0, 0.0, 0, 0
    for r in A0:
        s = sealed.get(r["claim_id"])
        if s is None or set(s.get("e_G", {})) != set(r.get("e_G", {})):
            miss += 1
            continue
        for G in r["e_G"]:
            for k in ("e_G", "e_W"):
                x, y = np.array(s[k][G]), np.array(r[k][G])
                mx = max(mx, float(np.max(np.abs(x - y))))
                mrel = max(mrel, float(np.max(np.abs(x - y) / np.maximum(np.abs(x), 1e-300))))
                nchk += 1
    same_rates = True
    for G in RC.F4_GROUPS:
        ids = [r["claim_id"] for r in A0 if r.get("ok") and r.get("eligible", {}).get(G) and r["claim_id"] in sealed]
        if ids:
            a_ = f4a_rates([next(r for r in A0 if r["claim_id"] == c) for c in ids], G)
            b_ = f4a_rates([sealed[c] for c in ids], G)
            same_rates &= bool(np.array_equal(a_[0], b_[0]) and np.array_equal(a_[1], b_[1]))
    a0_ok = (miss == 0 and mrel <= 1e-6 and same_rates and (a.limit or len(A0) == len(sealed)))
    L.append(f"A0 reproduction of the sealed F4a: arrays compared {nchk}; claims not matching in eligibility {miss}; "
             f"max |diff| {mx:.3g}; max relative diff {mrel:.3g}; per-claim F4a rates identical {same_rates} -> "
             f"{'PASS' if a0_ok else 'FAIL'} (node {os.uname().nodename})")
    L.append("")
    # A1
    L.append("A1 composition (rows of the F4 cohorts in these roles; aggregates; amyloid+ = engine definition):")
    L += composition()
    L.append("")
    # A2
    L.append("A2 signal decomposition of rho_G - rho_W (numeric / ordered outcomes; first ME option; oriented by the claimed "
             "ME direction; chunk weights n_G + n_W; mean over claims; cluster bootstrap over papers):")
    L.append(f"  binary-outcome claims set aside: {sum(1 for r in A2 if r.get('ok') and r.get('binary'))}")
    jA2 = {}
    for G in RC.F4_GROUPS:
        rows = [r for r in A2 if r.get("ok") and G in r.get("G", {})]
        if not rows:
            L.append(f"  {G}: no claim")
            continue
        pp = [paper[r["claim_id"]] for r in rows]
        res = {k: boot_ci([r["G"][G][k] for r in rows], pp)
               for k in ("gap", "slopeS", "designS", "slope1", "design1", "slope2", "design2", "rhoG", "rhoW")}
        g = res["gap"][0]
        sh = {k: (res[k][0] / g if g else float("nan")) for k in ("slopeS", "designS", "slope1", "design1", "slope2", "design2")}
        sci0 = res["slopeS"][1][0] <= 0 <= res["slopeS"][1][1]
        # amendment PH-1: the reading uses the Shapley (midpoint) split; both orderings are reported
        if sh["designS"] >= 0.5 and sci0:
            lab = "exposure-range / design driven"
        elif sh["slopeS"] >= 0.5 and not sci0:
            lab = "effect driven"
        else:
            lab = "mixed"
        f = lambda k: f"{res[k][0]:+.4f} [{res[k][1][0]:+.4f}, {res[k][1][1]:+.4f}]"  # noqa: E731
        med = lambda k: float(np.nanmedian([r["G"][G][k] for r in rows]))  # noqa: E731
        L.append(f"  {G}: claims {len(rows)}; rho_G {f('rhoG')}; rho_W {f('rhoW')}; gap {f('gap')}")
        L.append(f"    Shapley (primary): slope part {f('slopeS')} (share {sh['slopeS']:.2f}); design part {f('designS')} (share {sh['designS']:.2f})")
        L.append(f"    ordering 1: slope part {f('slope1')} (share {sh['slope1']:.2f}); design part {f('design1')} (share {sh['design1']:.2f})")
        L.append(f"    ordering 2: slope part {f('slope2')} (share {sh['slope2']:.2f}); design part {f('design2')} (share {sh['design2']:.2f})")
        L.append(f"    median ratio G/W: SD of X {math.exp(med('lsx')):.3f}; SD of Y {math.exp(med('lsy')):.3f}; residual SD "
                 f"{math.exp(med('lrsd')):.3f}; claims with SDx_G < SDx_W {sum(r['G'][G]['lsx'] < 0 for r in rows)}/{len(rows)}")
        L.append(f"    reading (rule fixed in the plan): {lab}")
        jA2[G] = dict(n=len(rows), **{k: dict(mean=res[k][0], ci=res[k][1]) for k in res}, shares=sh, reading=lab)
    L.append("")
    # A3
    L.append("A3 exposure-matched F4a (both strata drawn to G's X distribution; otherwise identical to F4a). Amendment PH-1:")
    L.append("   the comparator is the n-matched CONTROL (same chunks, same per-chunk totals, random draws), so that matched and")
    L.append("   control differ only in the X distribution; the original F4a is shown for reference.")
    jA3 = {}
    for G in RC.F4_GROUPS:
        r0 = {r["claim_id"]: r for r in A0 if r.get("ok") and r.get("eligible", {}).get(G)}
        r1 = {r["claim_id"]: r for r in A3 if r.get("ok") and r.get("eligible", {}).get(G)}
        rc = {r["claim_id"]: r for r in A3c if r.get("ok") and r.get("eligible", {}).get(G)}
        if not r0 or not r1:
            L.append(f"  {G}: not computable (claims original {len(r0)}, matched {len(r1)})")
            continue
        assert set(r1) == set(rc), "matched and control must have the same claims"
        p0G, p0W = f4a_rates(list(r0.values()), G)
        g0, ci0 = boot_ci(list(p0G - p0W), [paper[c] for c in r0])
        common = [c for c in r0 if c in r1]
        pp = [paper[c] for c in common]
        p1G, p1W = f4a_rates([r1[c] for c in common], G)
        g1, ci1 = boot_ci(list(p1G - p1W), pp)
        pcG, pcW = f4a_rates([rc[c] for c in common], G)
        gc, cic = boot_ci(list(pcG - pcW), pp)
        dd, cid_ = boot_ci(list((p1G - p1W) - (pcG - pcW)), pp)          # paired change matched - control
        p0Gc, p0Wc = f4a_rates([r0[c] for c in common], G)
        g0c, ci0c = boot_ci(list(p0Gc - p0Wc), pp)
        drop = sum(r.get("dropped_by_matching", {}).get(G, 0) for r in A3 if r.get("ok"))
        sb = [v for r in A3 if r.get("ok") for v in r.get("sdx_ratio_before", {}).get(G, [])]
        sa = [v for r in A3 if r.get("ok") for v in r.get("sdx_ratio_after", {}).get(G, [])]
        sc = [v for r in A3c if r.get("ok") for v in r.get("sdx_ratio_after", {}).get(G, [])]
        if ci1[0] <= 0 <= ci1[1] and abs(g1) <= 0.5 * abs(gc):
            lab = "largely explained by exposure range"
        elif not (ci1[0] <= 0 <= ci1[1]) and abs(g1) >= 0.75 * abs(gc):
            lab = "not explained by exposure range"
        else:
            lab = "partly explained by exposure range"
        gm = lambda v: math.exp(np.mean(v)) if v else float("nan")  # noqa: E731
        L.append(f"  {G}: original F4a (all {len(r0)} claims) gap {g0:+.3f} [{ci0[0]:+.3f}, {ci0[1]:+.3f}] "
                 f"(rates G {p0G.mean():.3f}, W {p0W.mean():.3f}); same {len(common)} claims {g0c:+.3f} [{ci0c[0]:+.3f}, {ci0c[1]:+.3f}]")
        L.append(f"    n-matched control:  gap {gc:+.3f} [{cic[0]:+.3f}, {cic[1]:+.3f}] (rates G {pcG.mean():.3f}, W {pcW.mean():.3f})")
        L.append(f"    exposure-matched:   gap {g1:+.3f} [{ci1[0]:+.3f}, {ci1[1]:+.3f}] (rates G {p1G.mean():.3f}, W {p1W.mean():.3f})")
        L.append(f"    paired change matched - control {dd:+.3f} [{cid_[0]:+.3f}, {cid_[1]:+.3f}]")
        L.append(f"    claims lost to matching {len(r0) - len(common)}; chunks dropped by matching {drop}; geometric-mean "
                 f"SDx_W / SDx_G: full strata {gm(sb):.3f}, control {gm(sc):.3f}, matched {gm(sa):.3f}")
        L.append(f"    reading (rule of amendment PH-1, matched vs control): {lab}")
        jA3[G] = dict(g0_all=[g0, ci0], g0_same=[g0c, ci0c], g_control=[gc, cic], g_matched=[g1, ci1], change=[dd, cid_],
                      claims_all=len(r0), claims_same=len(common),
                      rates_control=[float(pcG.mean()), float(pcW.mean())], rates_matched=[float(p1G.mean()), float(p1W.mean())],
                      chunks_dropped=drop, sdx_ratio=dict(full=gm(sb), control=gm(sc), matched=gm(sa)), reading=lab)
    L.append(f"\nwall time {time.time() - t0:.0f} s")
    (out / "ph_f4.txt").write_text("\n".join(L) + "\n")
    json.dump(dict(A0=dict(pass_=bool(a0_ok), max_diff=mx, max_rel=mrel, same_rates=same_rates, compared=nchk, mismatched=miss), A2=jA2, A3=jA3,
                   A2_claims=[dict(claim_id=r["claim_id"], **{G: r["G"].get(G) for G in RC.F4_GROUPS}) for r in A2 if r.get("ok")]),
              open(out / "ph_f4.json", "w"), default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
