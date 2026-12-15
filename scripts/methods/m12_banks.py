#!/usr/bin/env python3
"""Methods validation M1 / M2 (provenance/methods_validation_M_plan_20261121.txt). DEVELOPMENT DATA (role D) ONLY.
Per claim and per true relative size r, banks of claim-level R2 e-values from planted worlds (expected_power_A1.ChunkData:
the D7 generator with A1 routing; product over chunks, minimum over options and scales, as the executor):
  OBSERVED bank (300 draws): planted on the observation base (clean D; the 50% subsample for 'half'); for the noise
                             conditions, classical noise is added to each draw's outcome AFTER planting (truth on the
                             noise-free scale: size r x |ME_i(clean)|).
  P bank (1,000 draws):      what the analysis itself would compute. Planted on the analysis base (clean D; the subsample;
                             or D with one fixed noise realization in the outcome columns), size r x |ME_i(analysis base)|.
Conditions: clean | half | noise70 | noise50.  Claims: ensemble_v1 testable M-sub / M-cont with R2 and ME readings.
Writes results/methods/banks_<condition>.npz + _meta.json (no person-level data; claim-level e-values only).
usage: m12_banks.py --condition clean [--workers 32] [--limit N]"""
import argparse
import json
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
import run_confirm as RC  # noqa: E402  (frozen; tables, claims, engine paths)
import expected_power_A1 as ep  # noqa: E402

ev = RC.ev
R_BANK = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
N_OBS, N_P = 300, 1000
SEED = 20261124
COND = {"clean": dict(half=False, rho=None), "half": dict(half=True, rho=None),
        "noise70": dict(half=False, rho=0.7), "noise50": dict(half=False, rho=0.5),
        # amendment M-3: the P bank adds the fixed noise realization to the claim's OWN outcome column(s) only, so that
        # the analysis base differs from the observation base in the outcome alone (as the observed bank does)
        "noise70own": dict(half=False, rho=0.7, own=True), "noise50own": dict(half=False, rho=0.5, own=True),
        # amendment M-4 (M1-S): OBSERVED draws share participant-level keys across claims; no P bank (the clean one is used)
        "shared": dict(half=False, rho=None, keys="obs", keyseed=20261127),
        # plan PC step 1 (provenance/posthoc_PC_rstar_calibration_20261122.txt):
        #   joint     P bank only, Remedy A (one key set shared by all options / chunks of a claim; seed [20261128, k])
        #   claimkeys OBSERVED bank only, keys specific to each claim (options joint, claims independent)
        #   shared2   OBSERVED bank only, keys shared across claims (fresh replica of "shared", for f only)
        "joint": dict(half=False, rho=None, keys="P", keyseed=20261128),
        "claimkeys": dict(half=False, rho=None, keys="obs_claim", keyseed=20261129),
        "shared2": dict(half=False, rho=None, keys="obs", keyseed=20261130)}
OBS_DF = P_DF = None
NOISE_SD = {}
NOISY_COL = {}
OWN = False
KEYS = None
KEYMODE = None
KEYSEED = None
CL = None


def make_keys(n, nr, seed_prefix):
    K = {"u1": np.empty((n, nr), np.float32), "u2": np.empty((n, nr), np.float32)}
    for k in range(n):
        rk = np.random.default_rng(list(seed_prefix[:1]) + [k] + list(seed_prefix[1:]))
        K["u1"][k], K["u2"][k] = rk.random(nr), rk.random(nr)
    return K


def shared_draw(C, c, k):
    """M-4 / PC: draw k with participant keys (residual permutation by key rank; binary: u2 < p)."""
    pos = getattr(C, "_pos", None)
    if pos is None:
        pos = C._pos = OBS_DF.index.get_indexer(C.idx)
        assert (pos >= 0).all()
    if C.binary:
        return (KEYS["u2"][k, pos] < 1 / (1 + np.exp(-(C.lin + c * C.v)))).astype(float)
    order = np.argsort(KEYS["u1"][k, pos], kind="stable")
    return C.mu + C.res[order] + c * C.v


def claim_e_bank(groups, size, n, rng, noise_sd=None, shared=False):
    """n claim-level e-values: min over options (and min(raw, log) within an option) of the product over chunks."""
    E = np.ones((len(groups), n))
    for gi, G in enumerate(groups):
        orient = G["raw"]["h1"]
        haslog = G["log"] is not None
        eraw, elog = np.ones(n), np.ones(n)
        sd = (noise_sd or {}).get(G["raw"]["y"])
        for C in G["chunks"]:
            c = C.coef(size * orient)
            for i in range(n):
                ys = shared_draw(C, c, i) if shared else C.draw(rng, c)
                if sd:
                    ys = ys + rng.normal(0.0, sd, len(ys))
                p, plog, _ = C.pvals(ys, orient, haslog)
                if p is None:
                    continue
                eraw[i] *= ev.e_mixlr(p, C.n)
                if plog is not None:
                    elog[i] *= ev.e_mixlr(plog, C.n_log)
        E[gi] = np.minimum(eraw, elog) if haslog else eraw
    return E.min(axis=0)


def work(i):
    global KEYS
    c = CL[i]
    rec, src = c["rec"], c["sources"]
    t0 = time.time()
    try:
        noisy = bool(NOISE_SD)
        if noisy and rec["readings"]["R2"][0]["y_mode"] == "binary":
            return dict(claim_id=c["claim_id"], ok=True, skipped="binary outcome (noise condition)")
        pdf = P_DF
        if OWN:                                     # M-3: noise in this claim's own outcome column(s) only
            own = {sp["y"] for fam in ("R2", "ME") for sp in rec["readings"][fam]} & set(NOISY_COL)
            pdf = OBS_DF.assign(**{col: NOISY_COL[col] for col in own}) if own else OBS_DF
        me_obs = ep.own_me(rec, OBS_DF, src)
        me_p = ep.own_me(rec, pdf, src) if pdf is not OBS_DF else me_obs
        if me_obs is None or me_p is None:
            return dict(claim_id=c["claim_id"], ok=True, skipped="no own ME")
        g_obs = ep.prepare(rec, OBS_DF, src, "R2")
        g_p = ep.prepare(rec, pdf, src, "R2") if pdf is not OBS_DF else g_obs
        if not g_obs or not g_p:
            return dict(claim_id=c["claim_id"], ok=True, skipped="no eligible R2 chunk")
        if KEYMODE == "obs_claim":                  # PC: keys specific to this claim, seed [KEYSEED, k, crc32(claim)]
            KEYS = make_keys(N_OBS, len(OBS_DF), [KEYSEED, zlib.crc32(c["claim_id"].encode())])
        obs, P = [], []
        for r in R_BANK:
            if KEYMODE != "P":
                rng = np.random.default_rng([SEED, zlib.crc32(f"obs|{r}|{c['claim_id']}".encode())])
                obs.append(claim_e_bank(g_obs, r * abs(me_obs), N_OBS, rng, NOISE_SD if noisy else None,
                                        shared=KEYMODE in ("obs", "obs_claim")))
            if KEYMODE in ("obs", "obs_claim"):
                continue                            # M-4 / PC: OBSERVED only; the clean (or joint) P bank is used
            rng = np.random.default_rng([SEED, zlib.crc32(f"P|{r}|{c['claim_id']}".encode())])
            P.append(claim_e_bank(g_p, r * abs(me_p), N_P, rng, shared=KEYMODE == "P"))
        return dict(claim_id=c["claim_id"], ok=True, obs=np.array(obs), P=np.array(P), me_obs=me_obs, me_p=me_p,
                    chunks=sum(len(G["chunks"]) for G in g_obs), sec=time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


def main():
    global OBS_DF, P_DF, NOISE_SD, NOISY_COL, OWN, KEYS, KEYMODE, KEYSEED, CL
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=list(COND))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = COND[a.condition]
    assert RC.gate(["D"]) == "rehearsal"
    DF, _ = RC.load_tables(["D"])
    RC.DF = DF
    claims, integ = RC.load_claims("ensemble_v1", "primary", list(DF.columns))
    CL = [c for c in claims if c["form"] in ("M-sub", "M-cont") and c["rec"]["readings"].get("R2")
          and c["rec"]["readings"].get("ME")]
    if a.limit:
        CL = CL[:a.limit]
    base = DF
    if cfg["half"]:
        ids = DF.index.to_numpy()
        keep = np.random.default_rng(SEED).random(len(ids)) < 0.5
        base = DF.loc[ids[keep]].copy()
    OBS_DF = base
    P_DF = base
    if cfg["rho"]:
        k = np.sqrt((1 - cfg["rho"]) / cfg["rho"])
        ycols = sorted({sp["y"] for c in CL for sp in c["rec"]["readings"]["R2"] if sp["y_mode"] != "binary"})
        NOISE_SD = {}
        noisy = DF.copy()
        rng = np.random.default_rng([SEED, 7])
        for col in ycols:
            v = RC.pc._num(DF[col]) if col in DF else None
            if v is None or v.notna().sum() < 30:
                continue
            sd = float(v.std(ddof=1)) * k
            NOISE_SD[col] = sd
            noisy[col] = v + rng.normal(0.0, sd, len(v))
            NOISY_COL[col] = noisy[col]
        P_DF = noisy
        OWN = bool(cfg.get("own"))
    KEYMODE, KEYSEED = cfg.get("keys"), cfg.get("keyseed")
    if KEYMODE == "obs":                            # seed [KEYSEED, k] (M-4 "shared": KEYSEED 20261127, as run)
        KEYS = make_keys(N_OBS, len(OBS_DF), [KEYSEED])
    elif KEYMODE == "P":
        KEYS = make_keys(N_P, len(OBS_DF), [KEYSEED])
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(work, range(len(CL)), chunksize=1)
    ok = [r for r in res if r.get("ok") and "obs" in r]
    out = MAIN / "results/methods"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"banks_{a.condition}.npz",
                        obs=np.stack([r["obs"] for r in ok]) if KEYMODE != "P" else np.zeros(0),
                        P=np.stack([r["P"] for r in ok]) if KEYMODE not in ("obs", "obs_claim") else np.zeros(0))
    meta = dict(condition=a.condition, cfg=cfg, r_bank=R_BANK, n_obs=N_OBS, n_p=N_P, seed=SEED, compile=integ,
                claims=[dict(claim_id=r["claim_id"], paper_id=next(c["paper_id"] for c in CL if c["claim_id"] == r["claim_id"]),
                             family=next(c["family"] for c in CL if c["claim_id"] == r["claim_id"]),
                             me_obs=r["me_obs"], me_p=r["me_p"], chunks=r["chunks"]) for r in ok],
                skipped={k: sum(1 for r in res if r.get("skipped") == k) for k in {r.get("skipped") for r in res} if k},
                errors=[r["error"] for r in res if not r.get("ok")][:20], n_errors=sum(1 for r in res if not r.get("ok")),
                noise_columns=len(NOISE_SD), wall_sec=time.time() - t0)
    json.dump(meta, open(out / f"banks_{a.condition}_meta.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in meta.items() if k != "claims"}, default=float))
    print("claims banked", len(ok), "of", len(CL))


if __name__ == "__main__":
    main()
