#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan PC step 2 (provenance/posthoc_PC_rstar_calibration_20261122.txt). Confirmation data.
Runs only after step 1 (results/methods/pc_step1.json) is MET; refuses otherwise.
  power: the run_power_A1 power stage (same claims = sealed F-R2 family, thresholds, 1,000 draws, seed) with Remedy A:
         every option / chunk of a claim permutes residuals by the rank of participant keys u1[k, p] shared across its
         options (binary: u2[k, p] < p_i); keys seed [20261128, k]. -> results/posthoc/PC_<tag>/power_joint.jsonl
  de:    sealed r* (as analyze_main_A1.e1), r*_joint (power_override), and Remedy B: OBSERVED banks at r_hat = r*_joint
         (300 draws; claim-specific keys [20261131, k, crc32(claim)] vs keys shared across claims [20261132, k]);
         literature k -> e-BH (q 0.10) -> O, t -> P_i(t) from power_joint -> r*_k; f = SD(shared) / SD(claim keys);
         CI_B = r_hat + f (CI - r_hat). -> results/posthoc/PC_<tag>/pc.txt / pc.json (aggregates only)
usage: pc_confirm.py power --roles C1,C2,E --claims ensemble_v1 --name confirm_ensemble_v1 --tag ens
       pc_confirm.py de    --roles C1,C2,E --claims ensemble_v1 --name confirm_ensemble_v1 --tag ens"""
import argparse
import json
import os
import sys
import time
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import run_confirm as rc  # noqa: E402
import expected_power_A1 as ep1  # noqa: E402
import run_power_A1 as RP  # noqa: E402
import analyze_main_A1 as AM  # noqa: E402

ev = rc.ev
Q = 0.10
KEYS = None
SHARED = None
N_OBS = 300


def make_keys(n, nr, prefix):
    K = {"u1": np.empty((n, nr), np.float32), "u2": np.empty((n, nr), np.float32)}
    for k in range(n):
        rk = np.random.default_rng(list(prefix[:1]) + [k] + list(prefix[1:]))
        K["u1"][k], K["u2"][k] = rk.random(nr), rk.random(nr)
    return K


def key_draw(C, c, k):
    pos = getattr(C, "_pos", None)
    if pos is None:
        pos = C._pos = rc.DF.index.get_indexer(C.idx)
        assert (pos >= 0).all()
    if C.binary:
        return (KEYS["u2"][k, pos] < 1 / (1 + np.exp(-(C.lin + c * C.v)))).astype(float)
    order = np.argsort(KEYS["u1"][k, pos], kind="stable")
    return C.mu + C.res[order] + c * C.v


# Remedy A: the draw counter restarts whenever coef() is called (expected_power calls coef once per chunk and size,
# then draws i = 0..n-1 in order), so draw i of every option / chunk of a claim uses key row i.
_orig_coef = ep1.ChunkData.coef


def _coef_joint(self, size):
    self._k = 0
    return _orig_coef(self, size)


def _draw_joint(self, rng, c):
    k = self._k
    self._k += 1
    return key_draw(self, c, k)


def setup(a):
    roles = a.roles.split(",")
    rc.gate(roles)
    rc.DF, _ = rc.load_tables(roles)
    rc.CLAIMS, integ = rc.load_claims(a.claims, "primary", list(rc.DF.columns))
    assert integ["record_mismatch_vs_stored"] == 0 and integ["recompile_failed"] == 0, integ
    fam = json.load(open(MAIN / "confirm" / a.name / "SEALED" / "families_verdicts.json"))["families"]
    return fam


def step1_met():
    j = json.load(open(MAIN / "results/methods/pc_step1.json"))
    if not j.get("met"):
        raise SystemExit("plan PC: step 1 is NOT MET -> step 2 is not run")
    return j


def cmd_power(a, od):
    global KEYS
    fam = setup(a)
    ids = set(fam["F-R2"]["discovered"])
    thr = sorted(set(rc.THR_GRID + [round(fam["F-R2"]["t_depth"], 6)] if fam["F-R2"]["t_depth"] else rc.THR_GRID))
    idx = [i for i, c in enumerate(rc.CLAIMS) if c["claim_id"] in ids]
    KEYS = make_keys(1000, len(rc.DF), [20261128])
    ep1.ChunkData.coef, ep1.ChunkData.draw = _coef_joint, _draw_joint
    t0 = time.time()
    with Pool(a.workers) as pool:
        pw = pool.map(RP._power_one_A1, [(i, thr, 1000, False) for i in idx], chunksize=1)
    with open(od / "power_joint.jsonl", "w") as f:
        for r in pw:
            f.write(json.dumps(r, default=float) + "\n")
    ok = [r for r in pw if r["ok"]]
    vmax = float(max([r.get("verify_max_dp", 0) for r in ok] or [0]))
    s = dict(claims=len(idx), exceptions=sum(not r["ok"] for r in pw), usable=sum(1 for r in ok if r.get("usable")),
             verify_max_dp=vmax, self_check_pass=bool(vmax <= RP.SELF_CHECK_MAX), thresholds=len(thr), wall_sec=time.time() - t0)
    json.dump(s, open(od / "power_joint_log.json", "w"), indent=1)
    print(json.dumps(s))


def _bank_one(args):
    """OBSERVED claim-level e-values at size r_hat x |ME| for one claim, under claim keys and under shared keys."""
    global KEYS
    i, rhat, me = args
    c = rc.CLAIMS[i]
    try:
        groups = ep1.prepare(c["rec"], rc.DF, list(c["sources"]), "R2")
        if not groups:
            return dict(claim_id=c["claim_id"], ok=False, error="no eligible R2 chunk")
        out = {}
        for lab in ("claimkeys", "shared"):
            KEYS = make_keys(N_OBS, len(rc.DF), [20261131, zlib.crc32(c["claim_id"].encode())]) if lab == "claimkeys" else SHARED
            E = np.ones((len(groups), N_OBS))
            for gi, G in enumerate(groups):
                orient, haslog = G["raw"]["h1"], G["log"] is not None
                eraw, elog = np.ones(N_OBS), np.ones(N_OBS)
                for C in G["chunks"]:
                    cc = C.coef(rhat * abs(me) * orient)
                    for k in range(N_OBS):
                        p, plog, _ = C.pvals(key_draw(C, cc, k), orient, haslog)
                        if p is None:
                            continue
                        eraw[k] *= ev.e_mixlr(p, C.n)
                        if plog is not None:
                            elog[k] *= ev.e_mixlr(plog, C.n_log)
                E[gi] = np.minimum(eraw, elog) if haslog else eraw
            out[lab] = E.min(axis=0).tolist()
        return dict(claim_id=c["claim_id"], ok=True, **out)
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


def literature_rstar(E, Pd):
    """E: (claims, draws) e-values; Pd: per-claim power dict {threshold: [P(r) on grid]} -> r* per draw."""
    m = E.shape[0]
    rs = []
    for k in range(E.shape[1]):
        O = ev.ebh(E[:, k], Q).astype(float)
        t = m / (Q * max(int(O.sum()), 1))
        P = np.array([AM.interp_P(p, t) for p in Pd])
        rs.append(ep1._rnum(ep1.solve_rstar(P, O)))
    return np.array(rs, float)


def cmd_de(a, od):
    j1 = step1_met()
    fam = setup(a)
    D = AM.load(a.name)
    pj = {r["claim_id"]: r for r in map(json.loads, open(od / "power_joint.jsonl")) if r.get("ok") and r.get("usable")}
    bs0, n0, miss0 = AM.e1(D)
    bsj, nj, missj = AM.e1(D, power_override=pj)
    rhat = ep1._rnum(bsj["point"])
    L = [f"POST HOC PC step 2 (provenance/posthoc_PC_rstar_calibration_20261122.txt). Claims {a.claims}; {a.name}",
         f"step 1 (D) MET: f(H50) {j1['f']['H50']:.3f}, f(H100) {j1['f']['H100']:.3f}", "",
         f"  sealed r* (prespecified): {AM.fmt_r(bs0)}; claims {n0} (no usable P {miss0})",
         f"  r*_joint (Remedy A):      {AM.fmt_r(bsj)}; claims {nj} (no usable P {missj})"]
    J = dict(sealed=dict(point=ep1._rnum(bs0["point"]), ci=bs0["ci95"], n=n0), joint=dict(point=rhat, ci=bsj["ci95"], n=nj))
    if not np.isfinite(rhat):
        L.append("  r*_joint outside the grid: Remedy B not computed")
    else:
        ids = [cid for cid in fam["F-R2"]["discovered"] if cid in pj]
        pos = {c["claim_id"]: i for i, c in enumerate(rc.CLAIMS)}
        global SHARED
        SHARED = make_keys(N_OBS, len(rc.DF), [20261132])      # set BEFORE forking; inherited by the workers
        with Pool(a.workers) as pool:
            res = pool.map(_bank_one, [(pos[cid], rhat, pj[cid]["me_std"]) for cid in ids], chunksize=1)
        ok = [r for r in res if r["ok"]]
        Pd = [pj[r["claim_id"]]["P"] for r in ok]
        r_ck = literature_rstar(np.array([r["claimkeys"] for r in ok]), Pd)
        r_sh = literature_rstar(np.array([r["shared"] for r in ok]), Pd)
        sd_ck, sd_sh = float(np.std(r_ck[np.isfinite(r_ck)])), float(np.std(r_sh[np.isfinite(r_sh)]))
        f = sd_sh / sd_ck
        ciB = lambda r, ci: [r + f * (ci[0] - r) if np.isfinite(ci[0]) else ci[0], r + f * (ci[1] - r) if np.isfinite(ci[1]) else ci[1]]  # noqa: E731
        J.update(f=f, sd_claimkeys=sd_ck, sd_shared=sd_sh, banked=len(ok), bank_failed=len(res) - len(ok),
                 joint_ciB=ciB(rhat, bsj["ci95"]),
                 sealed_ciB=ciB(J["sealed"]["point"], bs0["ci95"]) if np.isfinite(J["sealed"]["point"]) else None,
                 sim_median_claimkeys=float(np.median(r_ck[np.isfinite(r_ck)])), sim_median_shared=float(np.median(r_sh[np.isfinite(r_sh)])))
        L += [f"  Remedy B at r_hat {rhat:.3f}: claims banked {len(ok)} (failed {len(res) - len(ok)}); SD r* shared {sd_sh:.4f} vs "
              f"claim keys {sd_ck:.4f} -> f = {f:.3f}; simulated median r* {J['sim_median_shared']:.3f} / {J['sim_median_claimkeys']:.3f}",
              f"  r*_joint {rhat:.3f}  CI_B [{J['joint_ciB'][0]:.3f}, {J['joint_ciB'][1]:.3f}]  (cluster CI [{bsj['ci95'][0]:.3f}, {bsj['ci95'][1]:.3f}])"]
        if J["sealed_ciB"]:
            L.append(f"  sealed r* {J['sealed']['point']:.3f}  CI_B [{J['sealed_ciB'][0]:.3f}, {J['sealed_ciB'][1]:.3f}]")
    L.append("  reading (fixed in the plan): headline = r*_joint with CI_B; sealed value shown alongside as prespecified")
    (od / "pc.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "pc.json", "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["power", "de"])
    ap.add_argument("--roles", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    od = MAIN / "results/posthoc" / f"PC_{a.tag}"
    od.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if a.cmd == "power":
            step1_met()
            cmd_power(a, od)
        else:
            cmd_de(a, od)


if __name__ == "__main__":
    main()
