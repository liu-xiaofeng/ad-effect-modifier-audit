#!/usr/bin/env python3
"""P4 confirmation pipeline (WP5, 2026-11-21; prespecified_P4_main sections 4-6, rehearsal section 9).

  run_confirm.py --roles D --claims full_q38_v1.1 --label rehearsal_D_q38            (rehearsal: D only, no gate)
  run_confirm.py --roles C1,C2,E --claims full_claude_relay_v1.1 --label confirm_relay (refused unless the P4 freeze verifies)

Stages (each timed; wall time and peak RSS of the process and its workers are logged in stage_log.json):
  0 gate + load   confirmation roles need freeze_p4.verify(required = the builder's FROZEN_REQUIRED + this pipeline's
                  files); tables via p4ext.merge_base_ext (+ <cohort>_p4ext2.csv when present); registry sha256 check.
  1 compile       testable claims of claims/<run>/claims.jsonl are RE-COMPILED from their annotation (grammar of the
                  claim list: primary or proxy; variant settings) and, for the primary variant, compared with the
                  stored record (integrity count).
  2 execute       p4_core.evaluate on each claim's eligible non-source chunks: R2 / R1 / ME (+ EQ / R2pm for M-null);
                  chunk-level p / n / standardised estimates are kept (aggregates; no person-level data).
  3 e-BH          q = 0.10 within F-R2 (M-sub / M-cont, R2), F-ME (their paired MEs), F-null (M-null, R2pm);
                  verdicts (p4_core.verdicts: D5 / D6 / D9 / D10 / D18 / D19); e-BH depth thresholds t = m / (q R).
  4 power         expected_power P_i(r) on the r grid (>= 1,000 draws; D22a) for every F-R2 claim, at a threshold
                  grid (log-spaced) plus t_R2 and 10; first-option P too (D24f sensitivity); for vascular claims with
                  ADNI chunks also without ADNI (D15 sensitivity).
  5 F4            paired main effects only (D26.4), on the race-contrast rows (X, Y, race observed; D26.5), strata
                  NH_White / NH_Black / Hispanic in HABS_HD, ADNI, SCAN (non-source; >= 30 per stratum chunk):
                  F4a within-G vs within-NH_White discovery, the LARGER stratum subsampled to the smaller one's n per
                  chunk (200 subsamples, seed 20261121; e-BH per G family and per subsample; D26.1, 7); F4b R2pm with
                  race as M (G vs NH_White), e-BH per G, entropy-balancing reweighting of NH_White to G (age, sex,
                  education, APOE e4, diagnosis) for continuous outcomes (binary: "not reweighted", D26.6); F4c (tau outcomes): F4b with / without tau_choroid_plexus_suvr as an
                  adjustment covariate, PI-2620 chunks primary, MK-6240 / flortaucipir chunks descriptive.
Outputs main/confirm/<label>/: stage_log.json (timing, memory, error / exception counts, eligibility counts,
integrity; NO results) and, for the rehearsal, every result file under SEALED/ (not to be opened before the freeze).
Variants: --variant primary | modelbased (D1 sensitivity) | adjusted (D3 sensitivity).
"""
import argparse
import json
import math
import os
import resource
import sys
import time
import traceback
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
P4 = MAIN.parent
sys.path.insert(0, str(MAIN / "engine"))
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine/fig3/scripts/harmonise"))
import p4_core as pc  # noqa: E402
import expected_power as ep  # noqa: E402
import common as cm  # noqa: E402
import p4ext  # noqa: E402

ev = pc.ev
INTERNAL = ["A4LEARN", "ADNI", "ADNI_DOD", "HABS", "HABS_HD", "MCSA", "POINTER", "SCAN"]
E_COHORTS = ["OASIS", "AIBL"]
F4_COHORTS = ["HABS_HD", "ADNI", "SCAN"]
F4_GROUPS = ["NH_Black", "Hispanic"]
F4_REF = "NH_White"
F4_MIN = 30
F4_SUBSAMPLES = 200
SEED = 20261121
Q = 0.10
THR_GRID = [10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1e3, 2e3, 5e3, 1e4, 1e5, 1e6]
EB_COVS = ["age", "female", "education_years", "apoe4_carrier", "dx_mci", "dx_dementia"]
PIPELINE_FILES = ["main/scripts/run_confirm.py", "main/scripts/analyze_main.py", "main/scripts/compile_corpus.py",
                  "main/scripts/expected_power.py", "main/engine/p4_core.py", "main/grammar/concept_columns_P4.json",
                  "main/grammar/polarity_P4.json"]
DF = None          # tables (set before forking the workers)
CLAIMS = None
OPTS = None
LOG = {}


# ================================================================================================ gate and load
def gate(roles):
    """Rehearsal (D only) needs no freeze; confirmation roles reuse the WP4 builder's freeze gate."""
    if set(roles) == {"D"}:
        return "rehearsal"
    if "D" in roles:
        raise SystemExit("role D cannot be mixed with confirmation roles")
    if not set(roles) <= {"C1", "C2", "E"}:
        raise SystemExit(f"unknown roles {roles}")
    import build_tables_p4 as bt                        # its FROZEN_REQUIRED list and freeze_p4.verify
    import freeze_p4
    freeze_p4.verify(required=list(bt.FROZEN_REQUIRED) + PIPELINE_FILES)
    return "confirmation"


def load_tables(roles):
    cm.check_registry()
    parts, counts = [], {}
    for role in roles:
        for c in (E_COHORTS if role == "E" else INTERNAL):
            d = cm.DATA / role
            base, ext, ext2 = d / f"{c}.csv", d / f"{c}_p4ext.csv", d / f"{c}_p4ext2.csv"
            if not base.exists() or not ext.exists():
                raise SystemExit(f"missing table {base.name} / {ext.name} for role {role}")
            t = p4ext.merge_base_ext(pd.read_csv(base, low_memory=False), pd.read_csv(ext, low_memory=False),
                                     pd.read_csv(ext2, low_memory=False) if ext2.exists() else None)
            t["_role"] = role
            parts.append(t)
            counts[f"{role}:{c}"] = int(len(t))
    df = pd.concat(parts, ignore_index=True, sort=False)
    # covariates used only by F4b entropy balancing (derived, not new data)
    df["female"] = np.where(df["sex"].notna(), df["sex"].eq("Female").astype(float), np.nan)
    df["dx_mci"] = np.where(df["diagnosis"].notna(), df["diagnosis"].eq("MCI").astype(float), np.nan)
    df["dx_dementia"] = np.where(df["diagnosis"].notna(), df["diagnosis"].eq("Dementia").astype(float), np.nan)
    return df, counts


# ================================================================================================ stage 1: compile
def set_variant(variant, grammar_file):
    pc.load_grammar(MAIN / "grammar" / grammar_file if grammar_file else None)
    pc.CONFIG["cov"] = "nonrobust" if variant == "modelbased" else "HC3"
    pc.CONFIG["adjust"] = pc.ADJUST_SENS if variant == "adjusted" else ()


def load_claims(run, variant, columns):
    cdir = MAIN / "claims" / run
    summ = json.load(open(cdir / "summary.json"))
    set_variant(variant, summ.get("grammar_file"))
    out, mism, fails = [], 0, 0
    for line in open(cdir / "claims.jsonl"):
        c = json.loads(line)
        if not c.get("testable"):
            continue
        rec = pc.compile_claim(c["annotation"], columns)
        if rec["status"] != "ok":
            fails += 1
            continue
        if variant == "primary":
            stored = json.dumps(c["record"]["readings"], sort_keys=True, default=list)
            mism += stored != json.dumps(rec["readings"], sort_keys=True, default=list)
        rec["id"] = c["claim_id"]
        out.append(dict(claim_id=c["claim_id"], paper_id=c["paper_id"], family=c["family"], form=c["form"],
                        evidence=c["evidence"], sources=c["sources"], instrument_equivalent=c.get("instrument_equivalent"),
                        x_code=c["annotation"].get("exposure"), y_code=c["annotation"].get("outcome"), rec=rec))
    return out, dict(testable=len(out), recompile_failed=fails, record_mismatch_vs_stored=mism,
                     grammar=summ.get("grammar_file"), claims_sha256=summ.get("claims_sha256"))


# ================================================================================================ stage 2: execute
def _slim(evo):
    """evaluate() output without the full specs (kept: option key, x / y, scale, e, pooled std, chunk rows)."""
    out = {}
    for fam, f in evo.items():
        opts = []
        for o in f["options"]:
            sp = o["spec"]
            opts.append(dict(x=sp["x"], y=sp["y"], scale=sp["scale"], h1=sp.get("h1"), e=o["e"], std=o["std"],
                             n_failed=o.get("n_failed", 0),
                             chunks=[{k: r.get(k) for k in ("chunk", "failed", "p", "n", "b_std", "se_std", "logit_std", "conv_std")}
                                     for r in o["chunks"]]))
        out[fam] = dict(options=opts, e=f["e"], **({k: f[k] for k in ("e_plus", "e_minus") if k in f}))
    return out


def _exec_one(i):
    c = CLAIMS[i]
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            evo = pc.evaluate(c["rec"], DF, exclude_cohorts=c["sources"], families=("R2", "R1", "ME"))
        # named-group share in each chunk of the first R2 option (for the "larger group" sensitivity)
        share = {}
        r2 = c["rec"]["readings"].get("R2")
        if r2 and r2[0].get("mod") and r2[0]["mod"]["kind"] != "continuous":
            sp = r2[0]
            d = DF[~DF["cohort"].isin(set(c["sources"]))]
            for ch, g in d.groupby(pc.chunk(sp, d)):
                if pc.sample(sp, g)["eligible"]:
                    m = pc.table(sp, g)["m"]
                    share[ch] = dict(n=int(len(m)), named_share=float(m.mean() if sp["side"] == 1 else 1 - m.mean()))
        nch = {fam: max((sum(1 for r in o["chunks"] if not r["failed"]) for o in f["options"]), default=0)
               for fam, f in evo.items()}
        cohorts = sorted({r["chunk"].split("|")[0] for f in evo.values() for o in f["options"] for r in o["chunks"]})
        return dict(claim_id=c["claim_id"], ok=True, ev=_slim(evo), group_share=share, n_chunks=nch,
                    cohorts_tested=cohorts, sec=time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}", sec=time.time() - t0)


# ================================================================================================ stage 3: e-BH + verdicts
def families(claims, results):
    R = {r["claim_id"]: r for r in results}
    fam = {"F-R2": [], "F-ME": [], "F-null": []}
    for c in claims:
        r = R.get(c["claim_id"])
        if not r or not r["ok"]:
            continue
        e = r["ev"]
        if c["form"] in ("M-sub", "M-cont"):
            if e.get("R2", {}).get("e") is not None:
                fam["F-R2"].append((c["claim_id"], e["R2"]["e"]))
            if e.get("ME", {}).get("e") is not None:
                fam["F-ME"].append((c["claim_id"], e["ME"]["e"]))
        elif c["form"] == "M-null" and e.get("R2pm", {}).get("e") is not None:
            fam["F-null"].append((c["claim_id"], e["R2pm"]["e"]))
    out = {}
    for k, lst in fam.items():
        es = [x[1] for x in lst]
        rej = ev.ebh(es, Q) if es else []
        R_ = int(np.sum(rej))
        out[k] = dict(m=len(lst), discoveries=R_, t_depth=(len(lst) / (Q * max(R_, 1)) if lst else None),
                      discovered={cid: bool(r_) for (cid, _), r_ in zip(lst, rej)})
    return out


def verdicts_all(claims, results, fam):
    R = {r["claim_id"]: r for r in results}
    out = {}
    for c in claims:
        r = R.get(c["claim_id"])
        if not r or not r["ok"]:
            continue
        evo = _unslim(r["ev"])
        disc = {"R2": fam["F-R2"]["discovered"].get(c["claim_id"]), "ME": fam["F-ME"]["discovered"].get(c["claim_id"]),
                "R2pm": fam["F-null"]["discovered"].get(c["claim_id"])}
        out[c["claim_id"]] = pc.verdicts(evo, disc)
    return out


def _unslim(ev_slim):
    """slim results -> the structure pc.verdicts reads (options with 'spec' (y_mode for the margin), 'e', 'std')."""
    out = {}
    for fam, f in ev_slim.items():
        opts = [dict(spec=dict(y_mode=("binary" if any(ch.get("logit_std") for ch in o["chunks"]) else "numeric")),
                     e=o["e"], std=o["std"]) for o in f["options"]]
        out[fam] = dict(options=opts, e=f["e"])
    return out


# ================================================================================================ stage 4: power
def _power_one(args):
    i, thresholds, draws, no_adni = args
    c = CLAIMS[i]
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            excl = list(c["sources"]) + (["ADNI"] if no_adni else [])
            res = ep.expected_power(c["rec"], DF, exclude_cohorts=excl, fams=("R2",), n_draws=draws,
                                    thresholds=tuple(thresholds), size_sets=("rel",), seed=SEED, n_verify=2)
        r2 = res.get("R2")
        if not r2 or res.get("me_std") is None:
            return dict(claim_id=c["claim_id"], ok=True, usable=False, no_adni=no_adni, me_std=res.get("me_std"),
                        sec=time.time() - t0)
        P = {str(t): [r2[ep.rlabel(r)]["p"][t] for r in ep.R_GRID] for t in thresholds}
        Pp = {str(t): [r2[ep.rlabel(r)]["p_primary"][t] for r in ep.R_GRID] for t in thresholds}
        capped = sum(r2[ep.rlabel(r)].get("capped_chunks", 0) for r in ep.R_GRID)
        return dict(claim_id=c["claim_id"], ok=True, usable=True, no_adni=no_adni, me_std=res["me_std"], P=P, P_primary=Pp,
                    verify_max_dp=res["verify_max_dp"], capped=capped, sec=time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, no_adni=no_adni, error=f"{type(e).__name__}: {str(e)[:200]}",
                    sec=time.time() - t0)


# ================================================================================================ stage 5: F4
def _me_options(c):
    me = c["rec"]["readings"].get("ME") or []
    return me


def _fast_slope_e(t, s, logit, adjust=()):
    """ME reading on an analysis table t (x0, y) from pc.table (which already applies the log scale and drops
    non-positive values for a log reading): one-sided p in direction s, mixture-LR e. As p4_core.execute (HC3 /
    model-based per CONFIG; logistic for binary)."""
    y = t["y"].to_numpy(float)
    x = t["x0"].to_numpy(float)
    n = len(y)
    if n < pc.N_MIN or np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    xz = (x - x.mean()) / x.std(ddof=1)
    X = np.column_stack([np.ones(n), xz, ep._adj_matrix(t, list(adjust))])
    if not pc.full_rank(X):
        return None                                  # Amendment 7: not estimable
    if logit:
        import statsmodels.api as sm
        try:
            f = sm.Logit(y, X).fit(disp=0, maxiter=200)
            p = float(stats.norm.sf(f.params[1] / f.bse[1] * s))
        except Exception:  # noqa: BLE001
            return None
    else:
        p = pc.fast_ols(X, y, 1, s)[0]
    return float(ev.e_mixlr(p if math.isfinite(p) else 1.0, n))


def _f4a_one(args):
    """per claim (D26.1, 5, 7): paired-ME e-values within G and within NH_White on the race-contrast rows (X, Y and race
    observed; the claim's own modifier is not required). In every chunk the LARGER stratum is subsampled to the smaller
    one's n, F4_SUBSAMPLES times; both strata give one e-value per subsample (product over chunks, min over options)."""
    i, = args
    c = CLAIMS[i]
    try:
        opts = [dict(sp, frame=None) for sp in _me_options(c)]
        out = {"claim_id": c["claim_id"], "ok": True, "eligible": {}, "e_G": {}, "e_W": {}, "n_chunks": {},
               "subsampled": {"ref": 0, "G": 0, "equal": 0}}
        if not opts:
            return out
        d = DF[DF["cohort"].isin(F4_COHORTS) & ~DF["cohort"].isin(set(c["sources"]))]
        rng = np.random.default_rng([SEED, zlib.crc32(c["claim_id"].encode())])
        for G in F4_GROUPS:
            eG_opt, eW_opt, nch = [], [], 0
            for sp in opts:
                logit = sp["y_mode"] == "binary"
                eG, eW = np.ones(F4_SUBSAMPLES), np.ones(F4_SUBSAMPLES)
                used = 0
                for ch, g in d.groupby(pc.chunk(sp, d)):
                    gG = g[g["race_ethnicity"].eq(G)]
                    gW = g[g["race_ethnicity"].eq(F4_REF)]
                    if (len(gG) < F4_MIN or len(gW) < F4_MIN or not pc.sample(sp, gG)["eligible"]
                            or not pc.sample(sp, gW)["eligible"]):
                        continue
                    tG, tW = pc.table(sp, gG), pc.table(sp, gW)
                    n = min(len(tG), len(tW))
                    if n < F4_MIN:
                        continue
                    out["subsampled"]["ref" if len(tW) > n else ("G" if len(tG) > n else "equal")] += 1
                    used += 1
                    full_G = _fast_slope_e(tG, sp["s"], logit, sp["adjust"]) if len(tG) == n else None
                    full_W = _fast_slope_e(tW, sp["s"], logit, sp["adjust"]) if len(tW) == n else None
                    for k in range(F4_SUBSAMPLES):
                        eg = full_G if len(tG) == n else _fast_slope_e(tG.iloc[rng.choice(len(tG), n, replace=False)], sp["s"], logit, sp["adjust"])
                        ew = full_W if len(tW) == n else _fast_slope_e(tW.iloc[rng.choice(len(tW), n, replace=False)], sp["s"], logit, sp["adjust"])
                        eG[k] *= eg if eg is not None else 1.0
                        eW[k] *= ew if ew is not None else 1.0
                if used:
                    eG_opt.append(eG)
                    eW_opt.append(eW)
                    nch = max(nch, used)
            if eG_opt:
                out["eligible"][G] = True
                out["e_G"][G] = np.minimum.reduce(eG_opt).tolist()
                out["e_W"][G] = np.minimum.reduce(eW_opt).tolist()
                out["n_chunks"][G] = nch
        return out
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


def _race_spec(sp, G, side):
    mod = dict(kind="levels", column="race_ethnicity", inside=[G], versus=[F4_REF])
    return dict(kind="interaction", y=sp["y"], y_mode=sp["y_mode"], scale=sp["scale"], x=sp["x"], s=sp["s"], mod=mod,
                side=side, h1=int(sp["s"]) * side, pop=None, frame=None, adjust=list(sp["adjust"]))


def entropy_weights(Xw, target):
    """Entropy balancing (Hainmueller 2012), first moments: weights on the rows of Xw whose weighted mean equals target.
    Dual: minimise log sum exp((Xw - target) @ lam). Returns normalised weights (sum 1) or None if it fails."""
    Z = Xw - target
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Zs = Z / sd
    f = lambda lam: float(np.log(np.exp(Zs @ lam - (Zs @ lam).max()).sum()) + (Zs @ lam).max())  # noqa: E731

    def grad(lam):
        a = Zs @ lam
        w = np.exp(a - a.max())
        w /= w.sum()
        return Zs.T @ w
    r = optimize.minimize(f, np.zeros(Zs.shape[1]), jac=grad, method="BFGS", options=dict(gtol=1e-10, maxiter=500))
    a = Zs @ r.x
    w = np.exp(a - a.max())
    w /= w.sum()
    if np.max(np.abs(Zs.T @ w)) > 1e-4:
        return None
    return w


def _wls_slope(x, y, w=None, Z=None):
    """standardised (partial) slope of y on x, given covariates Z, and sandwich SE (HC0 with weights; HC3 unweighted)."""
    X = np.column_stack([np.ones(len(x)), x] + ([Z] if Z is not None and Z.shape[1] else []))
    if w is None:
        p, b, se = pc.fast_ols(X, y, 1, 1)
        return b, se
    W = w / w.mean()
    XtW = X.T * W
    inv = np.linalg.inv(XtW @ X)
    b = inv @ (XtW @ y)
    r = y - X @ b
    V = inv @ (X.T * (W ** 2 * r ** 2)) @ X @ inv
    return float(b[1]), float(math.sqrt(V[1, 1]))


def _f4b_one(args):
    """per claim: race-as-M R2pm e (each G) and, for later use, the reweighted difference of the paired-ME slopes."""
    i, = args
    c = CLAIMS[i]
    try:
        opts = _me_options(c)
        d = DF[DF["cohort"].isin(F4_COHORTS) & ~DF["cohort"].isin(set(c["sources"]))]
        out = {"claim_id": c["claim_id"], "ok": True, "e": {}, "reweight": {}, "eb_fail": 0}
        for G in F4_GROUPS:
            e_opt, rw_opt = [], []
            for sp in opts:
                ep_, em_ = 1.0, 1.0
                used, rows = 0, []
                for side in (1, -1):
                    rs = _race_spec(sp, G, side)
                    lab = pc.chunk(rs, d)
                    for ch, g in d.groupby(lab):
                        gg = g[g["race_ethnicity"].isin([G, F4_REF])]
                        if (gg["race_ethnicity"].eq(G).sum() < F4_MIN or gg["race_ethnicity"].eq(F4_REF).sum() < F4_MIN
                                or not pc.sample(rs, gg)["eligible"]):
                            continue
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                r = pc.execute(rs, gg)
                        except Exception:  # noqa: BLE001
                            continue
                        e_ = float(ev.e_mixlr(r["p"], r["n"]))
                        if side == 1:
                            ep_ *= e_
                            used += 1
                            rows.append((ch, gg))
                        else:
                            em_ *= e_
                if not used:
                    continue
                e_opt.append((ep_ + em_) / 2)
                # D26.6: reweighting for continuous outcomes only; binary outcomes are reported "not reweighted"
                rw_opt.append(_reweight(sp, rows, G, out) if sp["y_mode"] != "binary" else dict(not_reweighted=True))
            if e_opt:
                out["e"][G] = float(min(e_opt))
                out["reweight"][G] = rw_opt[int(np.argmin(e_opt))]
        return out
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


def _reweight(sp, rows, G, out, partial=()):
    """per chunk: slope_G - slope_W (unweighted) and slope_G - slope_W (entropy-balanced to G); pooled with D18 weights.
    partial: covariates the slopes are adjusted for (F4c: tau_choroid_plexus_suvr), z-scored within the chunk."""
    un, rw = [], []
    for ch, gg in rows:
        t = pc.table(dict(sp, frame=None, pop=None), gg)
        cov = gg.loc[t.index, EB_COVS + ["race_ethnicity"] + list(partial)].dropna()
        t = t.loc[cov.index]
        yv = t["y"].to_numpy(float)                # already on the reading's scale (pc.table)
        isG = cov["race_ethnicity"].eq(G).to_numpy()
        if isG.sum() < F4_MIN or (~isG).sum() < F4_MIN:
            continue
        x = t["x0"].to_numpy(float)
        xz, yz = (x - x.mean()) / x.std(ddof=1), (yv - yv.mean()) / yv.std(ddof=1)
        Z = None
        if partial:
            Zr = cov[list(partial)].to_numpy(float)
            Z = (Zr - Zr.mean(axis=0)) / np.where(Zr.std(axis=0, ddof=1) > 0, Zr.std(axis=0, ddof=1), 1.0)
        try:
            bG, sG = _wls_slope(xz[isG], yz[isG], None, None if Z is None else Z[isG])
            bW, sW = _wls_slope(xz[~isG], yz[~isG], None, None if Z is None else Z[~isG])
        except pc.NotEstimable:
            continue
        C = cov[EB_COVS].to_numpy(float)
        keep = C[:, C[isG].std(axis=0) + C[~isG].std(axis=0) > 0]
        w = entropy_weights(keep[~isG], keep[isG].mean(axis=0))
        if w is None:
            out["eb_fail"] += 1
            continue
        bWw, sWw = _wls_slope(xz[~isG], yz[~isG], w, None if Z is None else Z[~isG])
        n = int(len(yz))
        un.append(dict(b=(bG - bW) * sp["s"], se=math.hypot(sG, sW), n=n))
        rw.append(dict(b=(bG - bWw) * sp["s"], se=math.hypot(sG, sWw), n=n))
    pu, pr = pc.pool(un), pc.pool(rw)
    return dict(unweighted=dict(b=pu["b"], se=pu["se"]), reweighted=dict(b=pr["b"], se=pr["se"]), chunks=len(rw))


F4C_TRACERS = [("PI2620", "primary"), ("MK6240", "descriptive"), ("AV1451", "descriptive")]
CHOROID = "tau_choroid_plexus_suvr"


def _f4c_one(args):
    """F4c (tracer defeater; coordinator note 2026-11-21): for paired MEs with a tau outcome, F4b's race-as-M R2pm and
    reweighting within tau-tracer chunks of the F4 cohorts, without and with tau_choroid_plexus_suvr as an adjustment
    covariate. PI-2620 = primary; MK-6240 and flortaucipir (AV1451) = descriptive check."""
    i, = args
    c = CLAIMS[i]
    try:
        opts = [sp for sp in _me_options(c) if sp["y"].startswith("tau_") and sp["y_mode"] != "binary"]
        out = {"claim_id": c["claim_id"], "ok": True, "by_tracer": {}, "eb_fail": 0}
        if not opts:
            return out
        d0 = DF[DF["cohort"].isin(F4_COHORTS) & ~DF["cohort"].isin(set(c["sources"]))]
        for tracer, role in F4C_TRACERS:
            d = d0[d0["tau_tracer"].eq(tracer)]
            if d.empty:
                continue
            bt = {"role": role, "e": {}, "e_adj": {}, "reweight": {}, "reweight_adj": {}}
            for G in F4_GROUPS:
                cand = []
                for sp in opts:
                    res, rows_used = {}, {}
                    for tag, extra in (("un", []), ("ad", [CHOROID])):
                        ep_, em_, used, rows = 1.0, 1.0, 0, []
                        for side in (1, -1):
                            rs = dict(_race_spec(sp, G, side), adjust=list(sp["adjust"]) + extra)
                            for ch, g in d.groupby(pc.chunk(rs, d)):
                                gg = g[g["race_ethnicity"].isin([G, F4_REF])]
                                if (gg["race_ethnicity"].eq(G).sum() < F4_MIN or gg["race_ethnicity"].eq(F4_REF).sum() < F4_MIN
                                        or not pc.sample(rs, gg)["eligible"]):
                                    continue
                                try:
                                    with warnings.catch_warnings():
                                        warnings.simplefilter("ignore")
                                        r = pc.execute(rs, gg)
                                except Exception:  # noqa: BLE001
                                    continue
                                e_ = float(ev.e_mixlr(r["p"], r["n"]))
                                if side == 1:
                                    ep_ *= e_
                                    used += 1
                                    rows.append((ch, gg))
                                else:
                                    em_ *= e_
                        res[tag] = (ep_ + em_) / 2 if used else None
                        rows_used[tag] = rows
                    if res["un"] is not None and res["ad"] is not None:
                        cand.append((res["un"], res["ad"], sp, rows_used))
                if cand:
                    k = int(np.argmin([x[0] for x in cand]))
                    bt["e"][G] = float(min(x[0] for x in cand))
                    bt["e_adj"][G] = float(min(x[1] for x in cand))
                    un_, ad_, sp_, ru = cand[k]
                    bt["reweight"][G] = _reweight(sp_, ru["un"], G, out)
                    bt["reweight_adj"][G] = _reweight(sp_, ru["ad"], G, out, partial=[CHOROID])
            if bt["e"]:
                out["by_tracer"][tracer] = bt
        return out
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")


# ================================================================================================ driver
class Stage:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        LOG.setdefault("stages", {})[self.name] = dict(
            wall_s=round(time.time() - self.t0, 1),
            maxrss_self_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            maxrss_children_mb=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1))


def main():
    global DF, CLAIMS
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--variant", default="primary", choices=["primary", "modelbased", "adjusted"])
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--stages", default="exec,ebh,power,f4")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.draws < 1000 and not a.limit:
        raise SystemExit("D22a: P_i(r) needs >= 1,000 draws per r (use --limit for a smoke run)")
    roles = a.roles.split(",")
    mode = gate(roles)
    out = MAIN / "confirm" / a.label
    sealed = out / "SEALED" if mode == "rehearsal" else out
    sealed.mkdir(parents=True, exist_ok=True)
    LOG.update(label=a.label, roles=roles, mode=mode, claims=a.claims, variant=a.variant, draws=a.draws, workers=a.workers,
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    stages = set(a.stages.split(","))
    with Stage("0_load"):
        DF, counts = load_tables(roles)
        LOG["tables"] = dict(rows_per_role_cohort=counts, columns=int(DF.shape[1]),
                             ext2_choroid_rows_HABS_HD=int(DF.loc[DF["cohort"].eq("HABS_HD"), "tau_choroid_plexus_suvr"].notna().sum())
                             if "tau_choroid_plexus_suvr" in DF else 0)
    with Stage("1_compile"):
        CLAIMS, integ = load_claims(a.claims, a.variant, list(DF.columns))
        if a.limit:
            CLAIMS = CLAIMS[:a.limit]
        LOG["compile"] = integ
    res = []
    if "exec" in stages:
        with Stage("2_execute"), Pool(a.workers) as pool:
            res = pool.map(_exec_one, range(len(CLAIMS)), chunksize=1)
        okr = [r for r in res if r["ok"]]
        LOG["execute"] = dict(claims=len(res), exceptions=sum(not r["ok"] for r in res),
                              exception_kinds=dict(pd.Series([r["error"].split(":")[0] for r in res if not r["ok"]]).value_counts())
                              if any(not r["ok"] for r in res) else {},
                              failed_chunk_fits=int(sum(o["n_failed"] for r in okr for f in r["ev"].values() for o in f["options"])),
                              claims_with_eligible_R2=sum(1 for r in okr if r["n_chunks"].get("R2", 0) > 0),
                              claims_with_eligible_ME=sum(1 for r in okr if r["n_chunks"].get("ME", 0) > 0),
                              claims_with_eligible_EQ=sum(1 for r in okr if r["n_chunks"].get("EQ", 0) > 0),
                              chunks_per_claim_R2_median=float(np.median([r["n_chunks"].get("R2", 0) for r in okr if "R2" in r["n_chunks"]] or [0])),
                              cohorts_tested=dict(pd.Series([x for r in okr for x in r["cohorts_tested"]]).value_counts()),
                              sec_per_claim_median=float(np.median([r["sec"] for r in res])) if res else None)
        with open(sealed / "claims_results.jsonl", "w") as f:
            for c, r in zip(CLAIMS, res):
                f.write(json.dumps(dict(r, paper_id=c["paper_id"], family=c["family"], form=c["form"], evidence=c["evidence"],
                                        sources=c["sources"], instrument_equivalent=c["instrument_equivalent"],
                                        x_code=c["x_code"], y_code=c["y_code"]), default=float) + "\n")
    if "ebh" in stages:
        with Stage("3_ebh_verdicts"):
            fam = families(CLAIMS, res)
            ver = verdicts_all(CLAIMS, res, fam)
            json.dump(dict(families=fam, verdicts=ver), open(sealed / "families_verdicts.json", "w"), default=float)
            LOG["ebh"] = dict(family_sizes={k: v["m"] for k, v in fam.items()}, verdict_records=len(ver))
    if "power" in stages:
        with Stage("4_power"):
            fam = json.load(open(sealed / "families_verdicts.json"))["families"]
            ids = {cid for cid in fam["F-R2"]["discovered"]}
            thr = sorted(set(THR_GRID + [round(fam["F-R2"]["t_depth"], 6)] if fam["F-R2"]["t_depth"] else THR_GRID))
            idx = [i for i, c in enumerate(CLAIMS) if c["claim_id"] in ids]
            vasc = [i for i in idx if "vascular_metabolic" in (CLAIMS[i]["x_code"], CLAIMS[i]["y_code"])
                    and "ADNI" not in CLAIMS[i]["sources"]]
            jobs = [(i, thr, a.draws, False) for i in idx] + [(i, thr, a.draws, True) for i in vasc]
            with Pool(a.workers) as pool:
                pw = pool.map(_power_one, jobs, chunksize=1)
            with open(sealed / "power.jsonl", "w") as f:
                for r in pw:
                    f.write(json.dumps(r, default=float) + "\n")
            LOG["power"] = dict(jobs=len(jobs), claims=len(idx), vascular_noADNI=len(vasc), exceptions=sum(not r["ok"] for r in pw),
                                not_usable=sum(1 for r in pw if r["ok"] and not r["usable"]),
                                verify_max_dp=float(max([r.get("verify_max_dp", 0) for r in pw if r["ok"]] or [0])),
                                capped_chunk_sizes=int(sum(r.get("capped", 0) for r in pw if r["ok"])),
                                thresholds=len(thr), draws=a.draws,
                                sec_per_job_median=float(np.median([r["sec"] for r in pw])) if pw else None)
    if "f4" in stages:
        with Stage("5_f4"):
            idx = [i for i, c in enumerate(CLAIMS) if c["rec"]["readings"].get("ME")]
            choroid = LOG["tables"]["ext2_choroid_rows_HABS_HD"]
            with Pool(a.workers) as pool:
                f4a = pool.map(_f4a_one, [(i,) for i in idx], chunksize=1)
                f4b = pool.map(_f4b_one, [(i,) for i in idx], chunksize=1)
                f4c = pool.map(_f4c_one, [(i,) for i in idx], chunksize=1) if choroid else []
            json.dump(dict(f4a=f4a, f4b=f4b, f4c=f4c, groups=F4_GROUPS, ref=F4_REF, subsamples=F4_SUBSAMPLES),
                      open(sealed / "f4.json", "w"), default=float)
            LOG["f4"] = dict(claims=len(idx), f4a_exceptions=sum(not r["ok"] for r in f4a), f4b_exceptions=sum(not r["ok"] for r in f4b),
                             f4a_eligible={G: sum(1 for r in f4a if r["ok"] and r["eligible"].get(G)) for G in F4_GROUPS},
                             f4b_eligible={G: sum(1 for r in f4b if r["ok"] and G in r["e"]) for G in F4_GROUPS},
                             f4a_chunks_subsampled={k: int(sum(r.get("subsampled", {}).get(k, 0) for r in f4a if r["ok"]))
                                                    for k in ("ref", "G", "equal")},
                             f4b_binary_not_reweighted=int(sum(1 for r in f4b if r["ok"] for G in F4_GROUPS
                                                               if r.get("reweight", {}).get(G, {}).get("not_reweighted"))),
                             eb_failures=int(sum(r.get("eb_fail", 0) for r in f4b if r["ok"])),
                             f4c=(dict(eligible={f"{tr}:{G}": sum(1 for r in f4c if r["ok"] and G in r["by_tracer"].get(tr, {}).get("e", {}))
                                                 for tr, _ in F4C_TRACERS for G in F4_GROUPS},
                                       exceptions=sum(not r["ok"] for r in f4c), eb_failures=int(sum(r.get("eb_fail", 0) for r in f4c if r["ok"])),
                                       choroid_rows_HABS_HD=choroid)
                                  if choroid else "dropped: tau_choroid_plexus_suvr absent for HABS_HD (WP4 ext2 pending)"))
    LOG["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if (out / "stage_log.json").exists():                  # a stage-only re-run keeps the earlier stages' log
        old = json.load(open(out / "stage_log.json"))
        old.setdefault("history", []).append({k: old.get(k) for k in ("started", "finished", "workers")})
        old.setdefault("stages", {}).update(LOG.pop("stages", {}))
        old.update(LOG)
        LOG.clear()
        LOG.update(old)
    json.dump(LOG, open(out / "stage_log.json", "w"), indent=1, default=str)
    print(json.dumps({k: LOG[k] for k in LOG if k not in ("tables",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
