"""Plan NR, part NR-2 (provenance/posthoc_NR_nature_review_20261207.txt): the main effect conditioned on the modifier as
the yardstick. POST HOC (planned after unsealing); reported whatever it shows.

  power    P_i(r) of the sealed F-R2 claims with the planted interaction r x |ME_cond,i|, where ME_cond,i is the
           coefficient of z(X) in z(Y) ~ z(X) + M (the claim's frame and options, first option, raw scale, pooled over
           the same chunks with inverse-variance weights, as ME; nr_power.own_me_cond); NR grid (0, 0.05, ..., 0.5,
           0.75, 1, 1.5), 1,000 draws, seed 20261207, residuals permuted over the chunk (as now), HC3.
  analyze  r*_cond with its cluster-bootstrap CI beside the primary r* (and the marginal yardstick on the same grid,
           NR_4_<tag>/power_base_hc3.jsonl); the ratio |ME_cond| / |ME| by modifier family; r* and the direct estimate
           (sum h1 b_R2 / sum s b_ME, numeric or ordered outcomes; PH-B2) by modifier family, with the marginal and the
           conditional main effect; the plan's reading.
  dev-*    development data D only: dev-repro (the wrapper with the marginal yardstick and the chunk permutation reproduces
           expected_power_A1, the SR-3 development run and the stored M1 banks; the bootstrap reproduces
           expected_power_A1.bootstrap_rstar), dev-bank (conditional P bank on the NR grid and conditional observed banks
           at r = 0.5 and 1 of the M1 claims), dev-mis (amyloid status flipped with probability 0.1 / 0.2 within 0.05 SUVR
           of the threshold: observed banks planted with the true status and analysed with the flipped one, P banks on the
           flipped data), dev-m1 (planted sizes recovered with the conditional yardstick; bias of r* under
           misclassification in the M1 scenarios H50 and H100).
Aggregates only.
usage: nr2_condme.py power --roles C1,C2,E --claims ensemble_v1 --name confirm_ensemble_v1 --tag ens
       nr2_condme.py analyze --tags ens,q38
       nr2_condme.py dev-repro | dev-bank --kind condP|condobs | dev-mis --p 0.1 | dev-m1      (role D, tag dev)
"""
import argparse
import json
import os
import sys
import time
import warnings
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nr_power as N  # noqa: E402

rc, pc, AM, ep1 = N.rc, N.pc, N.AM, N.ep1
PRIMARY_RSTAR = 0.29                       # the plan's reference value for the restatement rule


# ================================================================================================ confirmation run
def cmd_power(a):
    roles = a.roles.split(",")
    mode, hashes = N.gate(roles, "NR2", [Path(__file__), Path(N.__file__)])
    if mode != "rehearsal" and (a.limit or a.draws != N.NR_DRAWS):
        raise SystemExit("--limit / --draws are for development runs only")
    od = N.out_dir("2", a.tag, mode)
    out = N.once(od / "power_cond.jsonl")
    t0 = time.time()
    integ = N.setup(roles, a.claims)
    _, fam = N.sealed(a.name)
    ids = set(fam["F-R2"]["discovered"])
    idx = [i for i, c in enumerate(rc.CLAIMS) if c["claim_id"] in ids]
    if a.limit:
        idx = idx[:a.limit]
    thr = N.thresholds_for(fam["F-R2"]["t_depth"])
    pw = N.run_power(idx, dict(grid=N.NR_GRID, draws=a.draws, seed=N.NR_SEED, thr=thr, yardstick="conditional",
                               perm="chunk"), a.workers)
    N.write_jsonl(out, pw)
    ok = [r for r in pw if r["ok"]]
    log = dict(part="NR-2", cmd="power", yardstick="conditional", perm="chunk", mode=mode, roles=roles, claims=a.claims,
               name=a.name, tag=a.tag, files_sha256=hashes, compile=integ,
               cond_chunk_fits_failed=int(sum(r.get("cond_failed") or 0 for r in ok)),
               claims_without_cond_yardstick=sum(1 for r in ok if r.get("me_std") is None),
               power=N.power_log(pw, grid=list(N.NR_GRID), draws=a.draws, seed=N.NR_SEED, thresholds=len(thr), claims=len(idx)),
               wall_s=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(log, open(od / "power_cond_log.json", "w"), indent=1, default=str)
    print(json.dumps(log, indent=1, default=str))


# ================================================================================================ analysis
def ratio_boot(num, den, papers, B=2000, seed=20261121):
    """ratio of sums with a cluster bootstrap over papers (PH-B2, scripts/posthoc/ph_fig3_highlights.ratio_boot)."""
    num, den, papers = np.asarray(num, float), np.asarray(den, float), np.asarray(papers)
    up = np.unique(papers)
    idx = {u: np.flatnonzero(papers == u) for u in up}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        j = np.concatenate([idx[u] for u in rng.choice(up, len(up))])
        d = den[j].sum()
        bs.append(num[j].sum() / d if d != 0 else np.nan)
    bs = np.array(bs)
    bs = bs[np.isfinite(bs)]
    return float(num.sum() / den.sum()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], int(B - len(bs))


def slope_ratio(r):
    """the Results' conversion: two equal groups with the same exposure distribution, an interaction of r times the
    average slope -> ratio of the slopes in the two groups = 1 + 2r / (2 - r)."""
    return 1 + 2 * r / (2 - r) if (r is not None and np.isfinite(r) and r < 2) else None


def direct_rows(name, claims, cond):
    """per F-R2 claim: aligned R2 estimate h1 b_R2 and aligned paired ME s b_ME (D18 pooled standardised estimates of
    the first option and the ME option with the same columns and scale; PH-B2), the conditional ME s b_MEcond (first
    option, raw scale, D18 pooling over the same chunks), outcome type, family, paper."""
    res, fam = N.sealed(name)
    recs = {}
    for line in open(N.MAIN / "claims" / claims / "claims.jsonl"):
        c = json.loads(line)
        if c.get("testable"):
            recs[c["claim_id"]] = c
    key = lambda o: json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)  # noqa: E731
    rows = []
    for cid in fam["F-R2"]["discovered"]:
        r, c = res.get(cid), recs.get(cid)
        if not r or not r.get("ok") or c is None:
            continue
        r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
        r2spec, mespec = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
        if len(r2o) != len(r2spec) or len(meo) != len(mespec):
            continue
        o = r2o[0]
        h1 = r2spec[0]["h1"]
        j = next((k for k, m in enumerate(meo) if key(m) == key(o)), None)
        bR2 = o["std"]["b"]
        bME = meo[j]["std"]["b"] if j is not None else None
        sME = mespec[j]["s"] if j is not None else None
        pcd = cond.get(cid) or {}
        bc = pcd.get("me_cond_nw")
        rows.append(dict(cid=cid, paper=r["paper_id"], family=r["family"], binary=r2spec[0]["y_mode"] == "binary",
                         r2=(h1 * bR2 if bR2 is not None else None), me=(sME * bME if bME is not None else None),
                         mec=(mespec[0]["s"] * bc if (bc is not None and mespec) else None)))
    return rows


def analyze_tag(tag, name, claims, a1):
    od2, od4 = N.OUT / f"NR_2_{tag}", N.OUT / f"NR_4_{tag}"
    res, fam = N.sealed(name)
    paper_of = {cid: r["paper_id"] for cid, r in res.items()}
    family_of = {cid: r["family"] for cid, r in res.items()}
    t = fam["F-R2"]["t_depth"]
    cond = {r["claim_id"]: r for r in N.read_jsonl(od2 / "power_cond.jsonl")}
    base = {r["claim_id"]: r for r in N.read_jsonl(od4 / "power_base_hc3.jsonl")} if (od4 / "power_base_hc3.jsonl").exists() else None
    stored = N.stored_power(name, a1=a1)
    G = N.NR_GRID
    J, L = dict(tag=tag, name=name), [f"--- annotation {tag} (run {name}; F-R2 m {fam['F-R2']['m']}, discoveries "
                                      f"{fam['F-R2']['discoveries']}, e-BH depth t = {t:.1f}) ---"]
    # ---- r*_cond beside the primary r*
    P, O, papers, ids, miss = N.assemble(fam["F-R2"], cond, paper_of, t)
    bs_c = N.boot(P, O, papers, G)
    J["rstar_cond"] = dict(N.rjson(bs_c, G, len(ids)), without_P=miss)
    Pp, Op, pp, idp, missp = N.assemble(fam["F-R2"], stored, paper_of, t)
    bs_p = N.boot(Pp, Op, pp, N.OLD_GRID)
    J["rstar_primary"] = dict(N.rjson(bs_p, N.OLD_GRID, len(idp)), without_P=missp)
    L.append(f"  r*_cond (yardstick ME_cond, NR grid, linear) = {N.fmt_r(bs_c, G)}; claims {len(ids)} (without usable P {miss})")
    L.append(f"  primary r* (yardstick ME, prespecified grid)  = {N.fmt_r(bs_p, N.OLD_GRID)}; claims {len(idp)}")
    if base:
        Pb, Ob, pb_, idb, missb = N.assemble(fam["F-R2"], base, paper_of, t)
        bs_b = N.boot(Pb, Ob, pb_, G)
        J["rstar_marginal_nrgrid"] = dict(N.rjson(bs_b, G, len(idb)), without_P=missb)
        L.append(f"  r* (yardstick ME, NR grid, same draws seed)    = {N.fmt_r(bs_b, G)}; claims {len(idb)}  [reference]")
    # ---- ratio |ME_cond| / |ME| by family (yardsticks: inverse-variance pooled, first option, raw scale)
    rat = defaultdict(list)
    for cid, r in cond.items():
        if r.get("ok") and r.get("usable") and r.get("me_marginal") not in (None, 0) and r.get("me_std") is not None:
            rat[family_of[cid]].append((abs(r["me_std"]), abs(r["me_marginal"])))
    L.append("  |ME_cond| / |ME| (yardsticks) by modifier family: median per-claim ratio [IQR]; ratio of sums")
    J["ratio_by_family"] = {}
    for f in N.FAMILIES + ["all"]:
        v = [x for k, xs in rat.items() for x in xs] if f == "all" else rat.get(f, [])
        if not v:
            continue
        q = np.array([a_ / b_ for a_, b_ in v])
        rs = sum(a_ for a_, _ in v) / sum(b_ for _, b_ in v)
        J["ratio_by_family"][f] = dict(n=len(v), median=float(np.median(q)), iqr=[float(np.percentile(q, 25)),
                                                                                    float(np.percentile(q, 75))],
                                       ratio_of_sums=float(rs), share_below_1=float(np.mean(q < 1)))
        L.append(f"    {N.FAMILY_LABEL.get(f, f):22s} n {len(v):3d}: {np.median(q):.3f} [{np.percentile(q, 25):.3f}, "
                 f"{np.percentile(q, 75):.3f}]; ratio of sums {rs:.3f}; share < 1 {np.mean(q < 1):.2f}")
    # ---- r* by family (marginal on the NR grid, conditional on the NR grid)
    J["by_family"] = {}
    grp = [family_of[c] for c in ids]
    bg_c = ep1.bootstrap_rstar(P, O, papers, B=N.B, seed=N.BOOT_SEED, grid=G, groups=grp)
    bg_m = None
    if base:
        grpb = [family_of[c] for c in idb]
        bg_m = ep1.bootstrap_rstar(Pb, Ob, pb_, B=N.B, seed=N.BOOT_SEED, grid=G, groups=grpb)
    rows = direct_rows(name, claims, cond)
    L.append("  by modifier family: replications; r* (yardstick ME | ME_cond; NR grid); direct estimate (numeric or ordered "
             "outcomes; ME | ME_cond)")
    for f in N.FAMILIES + ["all"]:
        d = dict(family=f)
        if f == "all":
            d["rstar_cond"] = J["rstar_cond"]
            d["rstar_marg"] = J.get("rstar_marginal_nrgrid")
            nO = int(O.sum())
            ncl = len(ids)
        else:
            if f not in bg_c["groups"]:
                continue
            g = bg_c["groups"][f]
            d["rstar_cond"] = N.rjson(dict(point=g["point"], ci95=g["ci95"]), G, grp.count(f))
            if bg_m and f in bg_m["groups"]:
                gm = bg_m["groups"][f]
                d["rstar_marg"] = N.rjson(dict(point=gm["point"], ci95=gm["ci95"]), G, grpb.count(f))
            nO = int(sum(O[k] for k, c in enumerate(ids) if family_of[c] == f))
            ncl = grp.count(f)
        v = [r for r in rows if (f == "all" or r["family"] == f) and not r["binary"] and r["r2"] is not None]
        vm = [r for r in v if r["me"] is not None]
        vc = [r for r in v if r["mec"] is not None]
        if len(vm) >= 5:
            e_, ci, und = ratio_boot([r["r2"] for r in vm], [r["me"] for r in vm], [r["paper"] for r in vm])
            d["direct_marg"] = dict(n=len(vm), est=e_, ci=ci, undefined=und)
        if len(vc) >= 5:
            e_, ci, und = ratio_boot([r["r2"] for r in vc], [r["mec"] for r in vc], [r["paper"] for r in vc])
            d["direct_cond"] = dict(n=len(vc), est=e_, ci=ci, undefined=und)
        J["by_family"][f] = d
        rm = d.get("rstar_marg", {}).get("text", "-")
        dm, dc = d.get("direct_marg"), d.get("direct_cond")
        fd = lambda x: f"{x['est']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}] (n {x['n']})" if x else "not computed"  # noqa: E731
        L.append(f"    {N.FAMILY_LABEL.get(f, f):22s} claims {ncl:3d}, replicated {nO}: r* {rm} | {d['rstar_cond']['text']}; "
                 f"direct {fd(dm)} | {fd(dc)}")
    # ---- reading
    pt = N.rnum(bs_c["point"])
    hi = bs_c["ci95"][1]
    restate = bool(np.isfinite(pt) and abs(pt - PRIMARY_RSTAR) > 0.05) or not np.isfinite(pt)
    far = bool(hi < 1)
    J["reading"] = dict(rstar_cond=pt, upper=hi, differs_from_029_by_more_than_005=restate, far_smaller_holds=far,
                        slope_ratio_point=slope_ratio(pt), slope_ratio_upper=slope_ratio(hi))
    L.append(f"  reading (fixed in the plan): r*_cond {N.fmt_v(pt, G)} differs from 0.29 by "
             f"{abs(pt - PRIMARY_RSTAR) if np.isfinite(pt) else float('nan'):.3f} -> conversion to a ratio of slopes "
             f"{'RESTATED with r*_cond' if restate else 'not restated'}; upper limit {N.fmt_v(hi, G)} -> 'far smaller' "
             f"{'HOLDS' if far else 'DOES NOT HOLD'}")
    if slope_ratio(hi):
        L.append(f"  ratio of slopes (equal groups, same exposure distribution): point {slope_ratio(pt):.2f}, upper limit "
                 f"{slope_ratio(hi):.2f} times as strong in the named group")
    return J, L


def cmd_analyze(a):
    tags = a.tags.split(",")
    out = {}
    for t in tags:
        name, claims = (a.name, a.claims) if a.name else N.ANN[t]
        if not t.startswith("dev"):
            N.once(N.OUT / f"NR_2_{t}" / "nr2.txt")
        out[t] = analyze_tag(t, name, claims, not a.dev_stored)
    for t in tags:
        J, L = out[t]
        head = [f"NR-2 (POST HOC; plan NR, provenance/posthoc_NR_nature_review_20261207.txt). Yardstick = main effect "
                f"conditioned on the modifier (coefficient of z(X) in z(Y) ~ z(X) + M); NR grid "
                f"{', '.join(f'{g:g}' for g in N.NR_GRID)}; 1,000 draws; seed 20261207; cluster bootstrap over papers "
                f"(2,000, seed 20261121)", ""]
        od = N.OUT / f"NR_2_{t}"
        (od / "nr2.txt").write_text("\n".join(head + L) + "\n")
        json.dump(J, open(od / "nr2.json", "w"), indent=1, default=float)
        print("\n".join(head + L))


# ================================================================================================ development (D only)
def dev_setup(claims):
    if rc.gate(["D"]) != "rehearsal":
        raise SystemExit("development checks run on role D only")
    od = N.out_dir("2", "dev", "rehearsal")
    N.setup(["D"], claims)
    return od


REPRO = {}


def _repro_job(i):
    """expected_power_A1.expected_power vs nr_power.power_claim (marginal, chunk, prespecified grid, seed 20261121)."""
    c = rc.CLAIMS[i]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            thr = REPRO["thr"]
            a_ = ep1.expected_power(c["rec"], rc.DF, exclude_cohorts=list(c["sources"]), fams=("R2",), n_draws=REPRO["draws"],
                                    thresholds=tuple(thr), size_sets=("rel",), seed=rc.SEED, n_verify=2)
            b_ = N.power_claim(c["rec"], rc.DF, list(c["sources"]), grid=N.OLD_GRID, n_draws=REPRO["draws"], seed=rc.SEED,
                               thresholds=tuple(thr))
        ra, rb = a_.get("R2"), b_.get("R2")
        if not ra or a_.get("me_std") is None:
            return dict(claim_id=c["claim_id"], ok=True, usable=False, same_usable=(not rb or b_.get("me_std") is None))
        d = 0.0
        same = True
        for r in N.OLD_GRID:
            x, y = ra[ep1.rlabel(r)], rb[N.rlab(r)]
            for tt in thr:
                d = max(d, abs(x["p"][tt] - y["p"][tt]), abs(x["p_primary"][tt] - y["p_primary"][tt]))
            same &= (x["mean_b_std"] == y["mean_b_std"]) and (x["capped_chunks"] == y["capped_chunks"])
        same &= (a_["verify_max_dp"] == b_["verify_max_dp"] and a_["routed_chunks"] == b_["routed_chunks"]
                 and a_["routed_log_draws"] == b_["routed_log_draws"] and a_["me_std"] == b_["me_std"])
        return dict(claim_id=c["claim_id"], ok=True, usable=True, max_abs_dp=d, identical_other_fields=bool(same),
                    routed=a_["routed_chunks"], verify=a_["verify_max_dp"],
                    binary=c["rec"]["readings"]["R2"][0]["y_mode"] == "binary",
                    has_log=any(sp["scale"] == "log" for sp in c["rec"]["readings"]["R2"]))
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


def _m1repro_job(k_i):
    k, i = k_i
    c = rc.CLAIMS[i]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, me = N.bank_claim(c["rec"], rc.DF, c["sources"], [0.5], 1000, lambda r: N.bank_rng("P", r, c["claim_id"]))
        Ob, _ = N.bank_claim(c["rec"], rc.DF, c["sources"], [0.5], 300, lambda r: N.bank_rng("obs", r, c["claim_id"]))
        mc = N.own_me_cond(c["rec"], rc.DF, c["sources"])
    return k, P, Ob, me, mc


def cmd_dev_repro(a):
    """D only: reproduction checks of the wrapper and the bootstrap."""
    od = dev_setup("full_q38_v1.1_r2")
    J, L = {}, ["NR-2 development checks (D only): reproduction of the existing power machinery by nr_power", ""]
    res, fam = N.sealed("rehearsal_D_q38_r2")
    ids = set(fam["F-R2"]["discovered"])
    idx = [i for i, c in enumerate(rc.CLAIMS) if c["claim_id"] in ids]
    thr = N.thresholds_for(fam["F-R2"]["t_depth"])
    # (1) expected_power_A1 vs power_claim, every F-R2 claim of the D rehearsal (q38 r2), prespecified grid
    REPRO.update(thr=thr, draws=a.draws)
    sel = idx[:a.limit] if a.limit else idx
    with Pool(a.workers) as pool:
        out = pool.map(_repro_job, sel, chunksize=1)
    us = [r for r in out if r.get("ok") and r.get("usable")]
    J["expected_power_A1"] = dict(claims=len(out), usable=len(us), exceptions=sum(not r["ok"] for r in out),
                                  same_unusable=all(r.get("same_usable", True) for r in out if r.get("ok") and not r.get("usable")),
                                  max_abs_dp=float(max([r["max_abs_dp"] for r in us] or [0])),
                                  all_other_fields_identical=all(r["identical_other_fields"] for r in us),
                                  claims_with_routed_chunks=sum(1 for r in us if r["routed"]),
                                  binary=sum(1 for r in us if r["binary"]), with_log_scale=sum(1 for r in us if r["has_log"]),
                                  verify_max_dp=float(max([r["verify"] for r in us] or [0])), draws=a.draws)
    L.append(f"(1) expected_power_A1.expected_power vs nr_power.power_claim (yardstick marginal, chunk permutation, grid "
             f"0.25-1.5, seed 20261121, {a.draws} draws), F-R2 claims of rehearsal_D_q38_r2: {json.dumps(J['expected_power_A1'])}")
    # (2) the stored SR-3 development run (3 claims, grid 0 ... 0.25, seed 20261121)
    st = N.read_jsonl(N.OUT / "SR_lowgrid_devsmoke" / "power_lowgrid.jsonl")
    sr_grid = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
    d2 = []
    for s in st:
        i = next(k for k, c in enumerate(rc.CLAIMS) if c["claim_id"] == s["claim_id"])
        c = rc.CLAIMS[i]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_ = N.power_claim(c["rec"], rc.DF, list(c["sources"]), grid=sr_grid, n_draws=1000, seed=rc.SEED,
                               thresholds=tuple(float(t) for t in s["P"]))
        for tt, v in s["P"].items():
            d2.append(max(abs(x - r_["R2"][N.rlab(g)]["p"][float(tt)]) for x, g in zip(v, sr_grid)))
    J["SR_devsmoke"] = dict(claims=len(st), max_abs_dp=float(max(d2)) if d2 else None)
    L.append(f"(2) stored SR-3 development run (results/posthoc/SR_lowgrid_devsmoke): {json.dumps(J['SR_devsmoke'])}")
    # (3) bootstrap: nr_power.boot (linear) vs expected_power_A1.bootstrap_rstar on the stored D rehearsal P
    stp = N.stored_power("rehearsal_D_q38_r2", a1=False)
    paper_of = {cid: r["paper_id"] for cid, r in res.items()}
    P, O, papers, cids, miss = N.assemble(fam["F-R2"], stp, paper_of, fam["F-R2"]["t_depth"])
    b1 = ep1.bootstrap_rstar(P, O, papers, B=N.B, seed=N.BOOT_SEED, grid=N.OLD_GRID)
    b2 = N.boot(P, O, papers, N.OLD_GRID, method="linear")
    J["bootstrap"] = dict(identical=bool(b1["point"] == b2["point"] and b1["ci95"] == b2["ci95"]
                                         and b1["share_below"] == b2["share_below"]), claims=len(cids))
    # PCHIP: equals linear interpolation on a curve that is linear between grid points
    Pl = np.outer(np.ones(10), np.array(N.NR_GRID) * 0.3)
    sl, sp_ = ep1.solve_rstar(Pl, np.array([1.0]), N.NR_GRID), N.solve_pchip(Pl, np.array([1.0]), N.NR_GRID)
    J["pchip_on_linear_curve"] = dict(linear=sl["rstar"], pchip=sp_["rstar"])
    L.append(f"(3) cluster bootstrap nr_power.boot vs expected_power_A1.bootstrap_rstar (stored D rehearsal P): "
             f"{json.dumps(J['bootstrap'])}; PCHIP on a linear curve: {json.dumps(J['pchip_on_linear_curve'])}")
    # (4) stored M1 banks (ensemble_v1 on D): P bank and observed bank at r = 0.5 for the first claims
    N.setup(["D"], "ensemble_v1")
    m1idx, meta = N.m1_claims()
    z = np.load(N.M1_DIR / "banks_clean.npz")
    k_sel = list(range(min(a.m1n, len(m1idx))))
    with Pool(min(a.workers, len(k_sel))) as pool:
        out4 = pool.map(_m1repro_job, [(k, m1idx[k]) for k in k_sel], chunksize=1)
    # the stored banks were computed on other nodes: compared with a relative tolerance and by the decisions e >= t
    dP = N.bank_diff(np.stack([P_[0] for _, P_, _, _, _ in out4]), np.stack([z["P"][k, 2, :] for k, _, _, _, _ in out4]))
    dO = N.bank_diff(np.stack([O_[0] for _, _, O_, _, _ in out4]), np.stack([z["obs"][k, 2, :] for k, _, _, _, _ in out4]))
    dme = max(abs(me - meta["claims"][k]["me_obs"]) / abs(meta["claims"][k]["me_obs"]) for k, _, _, me, _ in out4)
    J["M1_banks"] = dict(claims=len(out4), P_bank=dP, observed_bank=dO, max_rel_diff_me=dme,
                         cond_over_marg=[round(mc["iv"] / me, 4) if (mc and mc["iv"] is not None and me) else None
                                         for _, _, _, me, mc in out4])
    L.append(f"(4) stored M1 banks (results/methods/banks_clean.npz, r = 0.5): {json.dumps(J['M1_banks'])}")
    passed = (J["expected_power_A1"]["max_abs_dp"] == 0 and J["expected_power_A1"]["all_other_fields_identical"]
              and J["expected_power_A1"]["exceptions"] == 0 and J["SR_devsmoke"]["max_abs_dp"] == 0
              and J["bootstrap"]["identical"] and dP["max_rel_diff"] <= 1e-9 and dO["max_rel_diff"] <= 1e-9
              and dP["decision_changes"] == 0 and dO["decision_changes"] == 0 and dme <= 1e-9
              and abs(J["pchip_on_linear_curve"]["linear"] - J["pchip_on_linear_curve"]["pchip"]) < 1e-9)
    J["passed"] = bool(passed)
    L.append(f"ALL REPRODUCTION CHECKS PASSED: {passed}")
    (od / "dev_repro.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "dev_repro.json", "w"), indent=1, default=float)
    print("\n".join(L))


BANK = {}


def _bank_job(i):
    c = rc.CLAIMS[i]
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if BANK["kind"] == "condP":
                res = N.power_claim(c["rec"], rc.DF, c["sources"], grid=N.NR_GRID, n_draws=N.NR_DRAWS, seed=N.NR_SEED,
                                    thresholds=(10.0,), yardstick="conditional", keep_draws=True)
                if not res.get("R2") or res.get("me_std") is None:
                    return dict(claim_id=c["claim_id"], ok=False, error="no yardstick / eligible chunk")
                e = np.array([res["R2"][N.rlab(r)]["e"] for r in N.NR_GRID])
                return dict(claim_id=c["claim_id"], ok=True, e=e, me=res["me_std"], me_marginal=res["me_marginal"],
                            size=[res["R2"][N.rlab(r)]["size"] for r in N.NR_GRID],
                            mean_b_std=[res["R2"][N.rlab(r)]["mean_b_std"] for r in N.NR_GRID],
                            verify=res["verify_max_dp"], sec=time.time() - t0)
            e, me = N.bank_claim(c["rec"], rc.DF, c["sources"], [0.5, 1.0], 300,
                                 lambda r: N.bank_rng("obscond", r, c["claim_id"], seed=N.NR_SEED), yardstick="conditional")
            if e is None:
                return dict(claim_id=c["claim_id"], ok=False, error="no yardstick / eligible chunk")
            return dict(claim_id=c["claim_id"], ok=True, e=e, me=me, sec=time.time() - t0)
    except Exception as ex:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(ex).__name__}: {str(ex)[:200]}")


def cmd_dev_bank(a):
    od = dev_setup("ensemble_v1")
    idx, meta = N.m1_claims()
    if a.limit:
        idx = idx[:a.limit]
    BANK.clear()
    BANK["kind"] = a.kind
    t0 = time.time()
    with Pool(a.workers) as pool:
        out = pool.map(_bank_job, idx, chunksize=1)
    ok = [r for r in out if r["ok"]]
    stem = f"bank_{a.kind}" + (f"_limit{a.limit}" if a.limit else "")
    np.savez_compressed(od / f"{stem}.npz", e=np.stack([r["e"] for r in ok]))
    info = dict(kind=a.kind, claims=[r["claim_id"] for r in ok], me=[r["me"] for r in ok], failed=len(out) - len(ok),
                errors=sorted({r["error"] for r in out if not r["ok"]}), wall_s=round(time.time() - t0, 1))
    if a.kind == "condP":
        info.update(me_marginal=[r["me_marginal"] for r in ok], size=[r["size"] for r in ok],
                    mean_b_std=[r["mean_b_std"] for r in ok], verify_max_dp=float(max(r["verify"] for r in ok)))
    json.dump(info, open(od / f"{stem}_meta.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in info.items() if k in ("kind", "failed", "errors", "wall_s", "verify_max_dp")},
                     indent=1, default=float))


# ---- modifier misclassification (D only)
FLIP = {"on": False, "idx": None}
_ORIG_INDICATOR = pc.ec.indicator


def _indicator(df, base, value):
    """exec_core.indicator with amyloid status flipped for the rows in FLIP['idx'] while FLIP['on'] (D only)."""
    s = _ORIG_INDICATOR(df, base, value)
    if FLIP["on"] and base == "amyloid_positive" and FLIP["idx"] is not None:
        hit = s.index.isin(FLIP["idx"]) & s.notna().to_numpy()
        if hit.any():
            s = s.copy()
            s[hit] = 1.0 - s[hit]
    return s


def uses_amyloid_status(rec):
    for fam in ("R2", "ME"):
        for sp in rec["readings"].get(fam, []):
            for mod in (sp.get("mod"), sp.get("frame")):
                if mod and mod.get("base") == "amyloid_positive":
                    return True
            if sp["x"][0] == "grp" and sp["x"][1] == "amyloid_positive":
                return True
    return False


def _mis_job(i):
    """observed banks at r = 0.5 and 1 (truth planted with the true status, size r x |ME(true)|, analysed with the flipped
    status) and the P bank on the flipped data (r = 0.25 ... 1.5, size r x |ME(flipped)|); M1 generators."""
    c = rc.CLAIMS[i]
    rec, src, cid = c["rec"], c["sources"], c["claim_id"]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            FLIP["on"] = False
            me_t = ep1.own_me(rec, rc.DF, src)
            gen = ep1.prepare(rec, rc.DF, src, "R2")
            FLIP["on"] = True
            ev_groups, lost = [], 0
            for G in gen:
                ch = []
                for C in G["chunks"]:
                    Ce = None
                    try:
                        if pc.sample(G["raw"], C.g)["eligible"]:
                            Ce = ep1.ChunkData(G["raw"], C.g, "R2")
                            Ce.sp_log = G["log"]
                            if not Ce.idx.equals(C.idx):
                                Ce = None
                    except Exception:  # noqa: BLE001
                        Ce = None
                    lost += Ce is None
                    ch.append(Ce)
                ev_groups.append(dict(G, chunks=ch))
            obs = np.empty((2, 300))
            for k, r in enumerate((0.5, 1.0)):
                E, _, _ = N.claim_e(gen, r * abs(me_t), 300, N.bank_rng("obs", r, cid), eval_groups=ev_groups)
                obs[k] = E.min(axis=0)
            me_f = ep1.own_me(rec, rc.DF, src)
            gf = ep1.prepare(rec, rc.DF, src, "R2")
            P = np.empty((len(N.M1_RBANK) - 1, 1000))
            for k, r in enumerate(N.M1_RBANK[1:]):
                E, _, _ = N.claim_e(gf, r * abs(me_f), 1000, N.bank_rng("P", r, cid))
                P[k] = E.min(axis=0)
            FLIP["on"] = False
        return dict(claim_id=cid, ok=True, obs=obs, P=P, me_true=me_t, me_flipped=me_f, chunks_lost=lost,
                    chunks=sum(len(G["chunks"]) for G in gen))
    except Exception as e:  # noqa: BLE001
        FLIP["on"] = False
        return dict(claim_id=cid, ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


def cmd_dev_mis(a):
    od = dev_setup("ensemble_v1")
    idx, meta = N.m1_claims()
    df = rc.DF
    comp = pd.to_numeric(df["amyloid_cortical_composite_suvr"], errors="coerce")
    key = df["amyloid_tracer"].astype(str)
    ck = df["cohort"] + ":" + key
    key = pd.Series(np.where(ck.isin(pc.ec.CUTS), ck, key), index=df.index)
    cut = key.map(pc.ec.CUTS).astype(float)
    near = comp.notna() & cut.notna() & ((comp - cut).abs() <= 0.05)
    u = np.random.default_rng([N.NR_SEED, 77]).random(len(df))         # one draw per row: nested flips for p = 0.1 / 0.2
    flip = near.to_numpy() & (u < a.p)
    FLIP["idx"] = df.index[flip]
    pc.ec.indicator = _indicator
    aff = [i for i in idx if uses_amyloid_status(rc.CLAIMS[i]["rec"])]
    if a.limit:
        aff = aff[:a.limit]
    t0 = time.time()
    with Pool(a.workers) as pool:
        out = pool.map(_mis_job, aff, chunksize=1)
    ok = [r for r in out if r["ok"]]
    stem = f"bank_mis_p{a.p:g}" + (f"_limit{a.limit}" if a.limit else "")
    np.savez_compressed(od / f"{stem}.npz", obs=np.stack([r["obs"] for r in ok]), P=np.stack([r["P"] for r in ok]))
    info = dict(p=a.p, near_threshold=int(near.sum()), flipped=int(flip.sum()),
                with_status=int(pc.ec.indicator(df, "amyloid_positive", None).notna().sum()),
                affected_claims=len(aff), banked=len(ok), errors=sorted({r["error"] for r in out if not r["ok"]}),
                claims=[r["claim_id"] for r in ok], chunks=int(sum(r["chunks"] for r in ok)),
                chunks_lost_under_flip=int(sum(r["chunks_lost"] for r in ok)),
                me_true=[r["me_true"] for r in ok], me_flipped=[r["me_flipped"] for r in ok], wall_s=round(time.time() - t0, 1))
    if a.p == 0:
        z = np.load(N.M1_DIR / "banks_clean.npz")
        pos = {c["claim_id"]: k for k, c in enumerate(meta["claims"])}
        info["p0_vs_stored_M1"] = dict(
            obs=N.bank_diff(np.stack([r["obs"] for r in ok]), np.stack([z["obs"][pos[r["claim_id"]], [2, 4], :] for r in ok])),
            P=N.bank_diff(np.stack([r["P"] for r in ok]), np.stack([z["P"][pos[r["claim_id"]], 1:, :] for r in ok])))
    json.dump(info, open(od / f"{stem}_meta.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in info.items() if k not in ("claims", "me_true", "me_flipped")}, indent=1, default=float))


M1 = None


def _m1_job(args):
    kind, key = args
    S = M1
    if kind == "cond":
        obs, Pb, papers, true_idx, grid, target = S["cond"][key]
    else:
        obs, Pb, papers, true_idx, grid, target = S["mis"][key]
    recs = N.m1_run(obs, Pb, papers, true_idx, grid, reps=S["reps"], Bb=S["B"], seed=1000, method="linear")
    return kind, key, N.m1_summ(recs, target, grid)


def cmd_dev_m1(a):
    """(i) planted sizes recovered with the conditional yardstick (H50 / H100 in units of ME_cond; conditional P bank on
    the NR grid); (ii) bias of r* under amyloid-status misclassification (M1 H50 / H100, prespecified grid, M1 seeds)."""
    global M1
    od = N.OUT / "NR_2_dev"
    z = np.load(N.M1_DIR / "banks_clean.npz")
    meta = json.load(open(N.M1_DIR / "banks_clean_meta.json"))
    ids = [c["claim_id"] for c in meta["claims"]]
    papers_all = np.array([c["paper_id"] for c in meta["claims"]])
    L = ["NR-2 development checks (D only)", ""]
    J = {}
    # (i) conditional yardstick
    cp_ = np.load(od / "bank_condP.npz")["e"]
    cpm = json.load(open(od / "bank_condP_meta.json"))
    co = np.load(od / "bank_condobs.npz")["e"]
    com = json.load(open(od / "bank_condobs_meta.json"))
    common = [c for c in cpm["claims"] if c in set(com["claims"])]
    ip = [cpm["claims"].index(c) for c in common]
    io = [com["claims"].index(c) for c in common]
    pap = np.array([papers_all[ids.index(c)] for c in common])
    cond_cases = {"H50c": (co[io], cp_[ip], pap, np.zeros(len(common), int), N.NR_GRID, 0.5),
                  "H100c": (co[io], cp_[ip], pap, np.ones(len(common), int), N.NR_GRID, 1.0)}
    # planted sizes: mean planted standardised interaction (first option) against r x |ME_cond|, r > 0
    rel = []
    for s_, b_ in zip(cpm["size"], cpm["mean_b_std"]):
        for k, r in enumerate(N.NR_GRID):
            if r >= 0.25 and b_[k] is not None and s_[k] > 0:
                rel.append(b_[k] / s_[k])
    rel = np.array(rel)
    ratio = np.array([abs(x) / abs(y) for x, y in zip(cpm["me"], cpm["me_marginal"]) if y])
    J["planted_size"] = dict(claim_sizes=len(rel), median_ratio_planted_to_target=float(np.median(rel)),
                             iqr=[float(np.percentile(rel, 25)), float(np.percentile(rel, 75))],
                             mean_ratio=float(np.mean(rel)), cond_over_marginal_median=float(np.median(ratio)),
                             cond_over_marginal_iqr=[float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
                             verify_max_dp=cpm["verify_max_dp"], claims=len(common))
    # (ii) misclassification
    mis_cases = {}
    for p in (0.0, 0.1, 0.2):
        f = od / f"bank_mis_p{p:g}.npz"
        if not f.exists():
            continue
        mz = np.load(f)
        mm = json.load(open(od / f"bank_mis_p{p:g}_meta.json"))
        obs = z["obs"].copy()
        Pb = z["P"][:, 1:, :].copy()
        for k, c in enumerate(mm["claims"]):
            j = ids.index(c)
            obs[j, 2, :], obs[j, 4, :] = mz["obs"][k, 0], mz["obs"][k, 1]
            Pb[j] = mz["P"][k]
        for s, ri, tg in (("H50", 2, 0.5), ("H100", 4, 1.0)):
            mis_cases[(p, s)] = (obs, Pb, papers_all, np.full(len(ids), ri), N.OLD_GRID, tg)
        J[f"mis_p{p:g}_meta"] = {k: mm[k] for k in ("near_threshold", "flipped", "with_status", "affected_claims", "banked",
                                                    "chunks", "chunks_lost_under_flip")}
    M1 = dict(cond=cond_cases, mis=mis_cases, reps=a.reps, B=a.B)
    jobs = [("cond", k) for k in cond_cases] + [("mis", k) for k in mis_cases]
    with Pool(a.workers) as pool:
        out = pool.map(_m1_job, jobs, chunksize=1)
    m1 = json.load(open(N.M1_DIR / "m12_results.json"))
    L.append(f"(i) conditional yardstick, planted sizes: mean planted standardised interaction / (r x |ME_cond|) over "
             f"{J['planted_size']['claim_sizes']} claim-sizes (r >= 0.25): median {J['planted_size']['median_ratio_planted_to_target']:.3f} "
             f"[IQR {J['planted_size']['iqr'][0]:.3f}, {J['planted_size']['iqr'][1]:.3f}]; |ME_cond| / |ME| median "
             f"{J['planted_size']['cond_over_marginal_median']:.3f}; verify max |dp| {J['planted_size']['verify_max_dp']:.1e}")
    for kind, key, d in sorted(out, key=lambda x: (x[0], str(x[1]))):
        if kind == "cond":
            J[f"cond_{key}"] = d
            L.append(f"    {key} (planted r x |ME_cond| in every claim; conditional P on the NR grid): r*_cond median "
                     f"{d['median']:.3f} (bias {d['bias']:+.3f}); coverage {d['coverage']:.2f}; mean R {d['mean_R']:.1f}")
    L.append("(ii) amyloid status flipped with probability p within 0.05 SUVR of the threshold (truth planted with the true "
             "status; analysis and P_i(r) on the flipped data); M1 H50 / H100, prespecified grid, M1 seeds")
    for kind, key, d in sorted(out, key=lambda x: (x[0], str(x[1]))):
        if kind == "mis":
            p, s = key
            J[f"mis_p{p:g}_{s}"] = d
            ref = m1[s]
            L.append(f"    p {p:.1f} {s:4s}: r* median {d['median']:.3f} (bias {d['bias']:+.3f}); coverage {d['coverage']:.2f}; "
                     f"mean R {d['mean_R']:.1f}  (M1 as stored: median {ref['median']:.3f}, coverage {ref['coverage']:.2f})")
    for p in (0.0, 0.1, 0.2):
        if f"mis_p{p:g}_meta" in J:
            m_ = J[f"mis_p{p:g}_meta"]
            L.append(f"    p {p:.1f}: participants near the threshold {m_['near_threshold']}, flipped {m_['flipped']} (of "
                     f"{m_['with_status']} with a status); claims using amyloid status {m_['affected_claims']}; chunks "
                     f"ineligible after flipping {m_['chunks_lost_under_flip']} of {m_['chunks']}")
    (od / "dev_m1.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "dev_m1.json", "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["power", "analyze", "dev-repro", "dev-bank", "dev-mis", "dev-m1"])
    ap.add_argument("--roles")
    ap.add_argument("--claims")
    ap.add_argument("--name")
    ap.add_argument("--tag")
    ap.add_argument("--tags")
    ap.add_argument("--kind", choices=["condP", "condobs"])
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--draws", type=int, default=N.NR_DRAWS)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--m1n", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dev-stored", action="store_true", help="analyze: stored P from SEALED (development rehearsals)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        {"power": cmd_power, "analyze": cmd_analyze, "dev-repro": cmd_dev_repro, "dev-bank": cmd_dev_bank,
         "dev-mis": cmd_dev_mis, "dev-m1": cmd_dev_m1}[a.cmd](a)


if __name__ == "__main__":
    main()
