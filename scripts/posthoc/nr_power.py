"""Plan NR, parts NR-2, NR-4 and NR-1b (provenance/posthoc_NR_nature_review_20261207.txt): shared power-stage module.

POST HOC: planned after unsealing; every result is reported whatever it shows (Supplementary Note 3, rules common to all
plans). The A1 power stage (scripts/expected_power_A1.py) and the frozen pipeline (scripts/run_confirm.py,
engine/p4_core.py) are imported unchanged; before a confirmation run their sha256 are checked against the P4 freeze and the
A1 addendum, and the sha256 of every NR file against the part record.

power_claim() is expected_power_A1.expected_power() for the modification family (R2) and the relative size set, with:
  yardstick  'marginal'     as now: pooled standardised slope of Y on z(X) (first (X, Y) option, raw scale, inverse-variance
                            weights over the claim's eligible chunks; expected_power_A1.own_me)
             'conditional'  NR-2: coefficient of z(X) in z(Y) ~ z(X) + M (M coded as in the claim's frame: 0 / 1, or
                            z-scored when continuous; the reading's adjustment terms), same option, rows, chunks, pooling
  perm       'chunk'        as now: residuals of the fitted main-effects model permuted over the whole chunk
             'group'        NR-4: residuals permuted within modifier group x exposure tertile of each chunk, after centring
                            within each cell (amendment NR4-A1, provenance/posthoc_NR_record_20261207_NR4.txt)
  grid       values of r; r = 0 is the size-zero label 'null' (as SR-3), r > 0 the label expected_power_A1.rlabel(r)
  draws      1,000; seed 20261207 (one generator per size label, [seed, crc32('R2|<label>|<claim>')], as expected_power)
  exclude    cohorts left out in addition to the claim's source cohorts (NR-4, leave one cohort out)
  rows       NR-1b: the restricted rows are passed as the data; chunk labels are row-wise (exec_core.chunk), so the
             restriction applies to every chunk, to the R2 and the ME readings alike
With yardstick 'marginal', perm 'chunk', the grid 0.25 / 0.5 / 0.75 / 1 / 1.5 and seed 20261121 the result equals
expected_power_A1.expected_power() exactly (development test, NR-2 record).
Also: r* by linear interpolation (expected_power_A1.solve_rstar) or by monotone cubic (PCHIP) interpolation of the summed
curve S(r) = sum_i P_i(r); the cluster bootstrap over papers with the resampling stream of
expected_power_A1.bootstrap_rstar; e-BH helpers; row restrictions of NR-1b; gates for confirmation runs.
Claim-level aggregates only; no participant rows are written or printed.
"""
import hashlib
import json
import re
import sys
import time
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize
from scipy.interpolate import PchipInterpolator

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import run_confirm as rc  # noqa: E402  (frozen; imported, never modified)
import expected_power_A1 as ep1  # noqa: E402  (A1; imported, never modified)
import run_power_A1 as rp1  # noqa: E402  (A1 gate and hash records)
import analyze_main_A1 as AM  # noqa: E402  (interp_P, option_e, ebh_flags, cluster bootstrap of means)

pc = rc.pc
ev = rc.ev

NR_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.5, 0.75, 1.0, 1.5)
OLD_GRID = tuple(ep1.R_GRID)                 # the prespecified grid 0.25 / 0.5 / 0.75 / 1 / 1.5
NR_DRAWS, NR_SEED = 1000, 20261207
Q = 0.10
B, BOOT_SEED = AM.B, AM.SEED                 # 2,000 resamples, seed 20261121 (as the main analysis)
OUT = MAIN / "results" / "posthoc"
PROV = MAIN / "provenance"
ANN = {"ens": ("confirm_ensemble_v1", "ensemble_v1"), "q38": ("confirm_q38_r2", "full_q38_v1.1_r2")}
FAMILIES = ["amyloid", "apoe4", "clinical_stage", "age", "sex", "education_reserve", "race_ethnicity"]
FAMILY_LABEL = {"amyloid": "amyloid status", "apoe4": "APOE e4", "clinical_stage": "clinical stage", "age": "age",
                "sex": "sex", "education_reserve": "education or reserve", "race_ethnicity": "race or ethnicity"}


def rlab(r):
    """size label of a grid value: r = 0 -> 'null' (size zero, as SR-3); otherwise expected_power_A1.rlabel."""
    return "null" if r == 0 else ep1.rlabel(r)


# ================================================================================================ NR-2: conditional yardstick
def cond_fit(sp, g, cov=None):
    """Coefficient of z(X) in z(Y) ~ z(X) + M (+ the reading's adjustment terms) on the rows of the ME reading sp in one
    chunk. Rows: the ME reading's analysis table (its frame defines them); M coded as in the paired R2 reading (0 / 1, or
    z-scored if continuous). Binary Y: logistic (log-OR per SD of X), as the standardised ME. A modifier that does not
    vary in the chunk adds nothing to the model and is left out (the coefficient is then the marginal one)."""
    cov = cov or pc.CONFIG["cov"]
    mod = sp["frame"]
    t = pc.table(dict(sp, mod=mod, frame=None), g)
    for c in ("x0", "y"):
        if t[c].nunique() < 2:
            raise pc.NotEstimable(f"{c} constant")
    logit = sp["y_mode"] == "binary"
    X = pd.DataFrame(index=t.index)
    X["x0"] = pc._z(t["x0"])
    if t["m"].nunique() >= 2:
        X["m"] = pc._z(t["m"]) if mod["kind"] == "continuous" else t["m"]
    for a in sp["adjust"]:
        c = f"adj_{a}"
        if a in pc.tc.CATEGORICAL:
            dm = pd.get_dummies(t[c], prefix=c, drop_first=True, dtype=float)
            for k in dm:
                if dm[k].nunique() >= 2:
                    X[k] = dm[k]
        elif t[c].nunique() >= 2:
            X[c] = pc._z(t[c])
    X = sm.add_constant(X, has_constant="add")
    y = t["y"].astype(float)
    if not logit:
        y = pc._z(y)
    if not pc.full_rank(X.to_numpy(float)):
        raise pc.NotEstimable("rank-deficient design")
    if logit:
        fit = sm.Logit(y, X).fit(disp=0, maxiter=200)
    else:
        fit = sm.OLS(y, X).fit(cov_type="HC3") if cov == "HC3" else sm.OLS(y, X).fit()
    conv = bool(fit.mle_retvals.get("converged", True)) if logit else True
    return dict(b=float(fit.params["x0"]), se=float(fit.bse["x0"]), n=int(len(t)), logit=bool(logit), converged=conv)


def own_me_cond(rec, df, exclude_cohorts):
    """NR-2 yardstick: ME_cond pooled over the claim's eligible ME chunks (first (X, Y) option, raw scale), as
    expected_power_A1.own_me: inverse-variance weights ('iv', the yardstick); also the sample-size weighted pooling of
    p4_core.pool (D18, 'nw', the pooling of the direct estimate). Chunks whose fit fails are left out and counted."""
    gs = ep1._groups(rec, "ME")
    if not gs:
        return None
    sp = next(iter(gs.values()))["raw"]
    d = df[~df["cohort"].isin(set(exclude_cohorts))]
    rows, failed = [], 0
    for ch, g in d.groupby(pc.chunk(sp, d)):
        if not pc.sample(sp, g)["eligible"]:
            continue
        try:
            rows.append(dict(cond_fit(sp, g), chunk=ch))
        except Exception:  # noqa: BLE001
            failed += 1
    return dict(iv=pc.pool(rows, weights="iv")["b"], nw=pc.pool(rows)["b"], k=len(rows), failed=failed)


# ================================================================================================ NR-4: group permutation
def x_tertile(x):
    """exposure tertile within the chunk (cut at the 1/3 and 2/3 quantiles); an exposure with at most three distinct
    values uses its values."""
    u = np.unique(x)
    if len(u) <= 3:
        return np.searchsorted(u, x)
    return np.searchsorted(np.quantile(x, [1 / 3, 2 / 3]), x, side="left")


def set_cells(C, center=True):
    """NR-4 'group' permutation for one chunk (numeric / ordered outcome; a binary outcome is drawn from its fitted
    logistic model as now): cells = modifier group (0 / 1; a continuous modifier split at its chunk median, as the
    engine's median split) x exposure tertile. Residuals are centred within each cell (amendment NR4-A1), so every cell
    keeps its residual spread but not its mean; coef() then uses the centred residuals. center=False ('group_raw') is
    the uncentred variant, used only in the development check of the amendment."""
    if C.binary:
        return
    grp = (C.m >= np.median(C.m)).astype(int) if C.cont else np.rint(C.m).astype(int)
    cell = 3 * grp + x_tertile(C.x)
    uc, inv = np.unique(cell, return_inverse=True)
    if center:
        means = np.bincount(inv, weights=C.res) / np.bincount(inv)
        C.res = C.res - means[inv]
    C._cell = inv
    C._cellpos = np.argsort(inv, kind="stable")
    C.n_cells = int(len(uc))


def draw(C, rng, c, perm):
    """one planted outcome: 'chunk' = ChunkData.draw (as now); 'group' / 'group_raw' = cell-wise permutation of the
    (centred / uncentred) residuals."""
    if perm == "chunk" or C.binary:
        return C.draw(rng, c)
    order = np.lexsort((rng.random(C.n), C._cell))      # positions grouped by cell, random order within each cell
    res = np.empty(C.n)
    res[C._cellpos] = C.res[order]
    return C.mu + res + c * C.v


# ================================================================================================ power stage
def claim_e(groups, size, n_draws, rng, perm="chunk", eval_groups=None, verify=False, n_verify=2):
    """claim-level e-values of n_draws planted outcomes at one size, exactly as the inner loop of
    expected_power_A1.expected_power: per option, product over chunks of the mixture-LR chunk e-values (raw scale; the
    log scale where the option has it, min of the two); claim e = min over options. eval_groups (development checks only):
    the same chunks built on another copy of the data (e.g. a misclassified modifier); the outcome is drawn from `groups`
    and analysed with `eval_groups` (a None chunk = not eligible there: it leaves the product).
    -> (E options x draws, planted standardised estimates of the first option, max |p_fast - p_executor|)"""
    E = np.ones((len(groups), n_draws))
    bstd, vmax = [], 0.0
    for gi, G in enumerate(groups):
        orient = G["raw"]["h1"]
        haslog = G["log"] is not None
        H = eval_groups[gi] if eval_groups is not None else G
        eraw, elog = np.ones(n_draws), np.ones(n_draws)
        for C, Ce in zip(G["chunks"], H["chunks"]):
            c = C.coef(size * orient)
            for i in range(n_draws):
                ys = draw(C, rng, c, perm)
                if Ce is None:
                    continue
                p, plog, b = Ce.pvals(ys, orient, haslog)
                if p is None:
                    continue                          # ineligible draw: the chunk leaves the product (as evaluate)
                eraw[i] *= ev.e_mixlr(p, Ce.n)
                if plog is not None:
                    elog[i] *= ev.e_mixlr(plog, Ce.n_log)
                if gi == 0 and b is not None:
                    bstd.append(b * orient)
                if verify and i < n_verify:
                    vmax = max(vmax, ep1._verify(Ce, H, ys, p, plog))
        E[gi] = np.minimum(eraw, elog) if haslog else eraw
    return E, bstd, vmax


def power_claim(rec, df, exclude_cohorts=(), grid=NR_GRID, n_draws=NR_DRAWS, seed=NR_SEED, thresholds=(10.0,),
                yardstick="marginal", perm="chunk", n_verify=2, keep_draws=False, rng_for=None):
    """P_i(r) of one compiled claim on rows df (its eligible chunks outside exclude_cohorts): for every r of the grid,
    the planted standardised interaction r x |yardstick| in the claimed direction (the D7 / A1 generator); P = share of
    draws with claim e >= t for every threshold t. rng_for(label, r) replaces the default generator (development checks)."""
    if yardstick == "marginal":
        me, mc = ep1.own_me(rec, df, exclude_cohorts), None
    elif yardstick == "conditional":
        mc = own_me_cond(rec, df, exclude_cohorts)
        me = mc["iv"] if mc else None
    else:
        raise ValueError(yardstick)
    res = dict(me_std=me, yardstick=yardstick, perm=perm, grid=list(grid), verify_max_dp=0.0, routed_chunks=0,
               routed_log_draws=0, max_leverage=0.0, n_cells=None)
    if yardstick == "conditional":
        res.update(me_marginal=ep1.own_me(rec, df, exclude_cohorts), me_cond_nw=(mc or {}).get("nw"),
                   cond_chunks=(mc or {}).get("k"), cond_failed=(mc or {}).get("failed"))
    groups = ep1.prepare(rec, df, exclude_cohorts, "R2")
    if not groups:
        res["R2"] = None
        return res
    chunks = [C for G in groups for C in G["chunks"]]
    res["routed_chunks"] = sum(1 for C in chunks if C.route)
    res["max_leverage"] = max([0.0] + [C.lev_max for C in chunks if C.full_rank])
    if perm in ("group", "group_raw"):
        for C in chunks:
            set_cells(C, center=(perm == "group"))
        res["n_cells"] = [getattr(C, "n_cells", None) for C in chunks]
    elif perm != "chunk":
        raise ValueError(perm)
    res["R2"] = {}
    if me is None:
        return res
    for r in grid:
        label, size = rlab(r), r * abs(me)
        rng = (rng_for(label, r) if rng_for else
               np.random.default_rng([seed, zlib.crc32(f"R2|{label}|{rec.get('id', '')}".encode())]))
        for C in chunks:
            C.capped = 0
        E, bstd, vmax = claim_e(groups, size, n_draws, rng, perm, verify=(label == ep1.rlabel(1.0)), n_verify=n_verify)
        res["verify_max_dp"] = max(res["verify_max_dp"], vmax)
        ce = E.min(axis=0)
        res["routed_log_draws"] += sum(C.routed_log_draws for C in chunks)
        for C in chunks:
            C.routed_log_draws = 0
        res["R2"][label] = dict(size=size, p={t: float((ce >= t).mean()) for t in thresholds},
                                p_primary={t: float((E[0] >= t).mean()) for t in thresholds},
                                capped_chunks=sum(getattr(C, "capped", 0) for C in chunks),
                                mean_b_std=(float(np.mean(bstd)) if bstd else None), draws=n_draws, options=len(groups),
                                chunks=len(chunks))
        if keep_draws:
            res["R2"][label]["e"] = ce
    return res


def power_record(c, res, thresholds, grid, sec):
    """one jsonl line (the fields of run_power_A1._power_one_A1, plus grid, sizes, planted estimates and the NR fields)."""
    r2 = res.get("R2")
    extra = {k: res[k] for k in ("yardstick", "perm", "me_marginal", "me_cond_nw", "cond_chunks", "cond_failed",
                                 "max_leverage") if k in res}
    base = dict(claim_id=c["claim_id"], ok=True, me_std=res.get("me_std"), sec=sec, routed_chunks=res["routed_chunks"],
                routed_log_draws=res["routed_log_draws"], chunks=(next(iter(r2.values()))["chunks"] if r2 else 0), **extra)
    if res.get("n_cells"):
        base["cells_median"] = float(np.median([x for x in res["n_cells"] if x is not None] or [np.nan]))
    if not r2 or res.get("me_std") is None:
        return dict(base, usable=False)
    labs = [rlab(r) for r in grid]
    return dict(base, usable=True, grid=list(grid),
                P={str(t): [r2[lb]["p"][t] for lb in labs] for t in thresholds},
                P_primary={str(t): [r2[lb]["p_primary"][t] for lb in labs] for t in thresholds},
                verify_max_dp=res["verify_max_dp"], capped=int(sum(r2[lb]["capped_chunks"] for lb in labs)),
                size=[r2[lb]["size"] for lb in labs], mean_b_std=[r2[lb]["mean_b_std"] for lb in labs])


OPTS = {}          # options of the current power run (set before the workers fork)
ROWS = {}          # NR-1b: claim_id -> boolean mask over rc.DF rows (the claim's restriction)


def _power_job(i):
    c = rc.CLAIMS[i]
    o = OPTS
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = ROWS.get(c["claim_id"])
            df = rc.DF if m is None else rc.DF[m]
            res = power_claim(c["rec"], df, list(c["sources"]) + list(o.get("exclude", ())), grid=o["grid"],
                              n_draws=o["draws"], seed=o["seed"], thresholds=tuple(o["thr"]), yardstick=o["yardstick"],
                              perm=o["perm"])
        return power_record(c, res, o["thr"], o["grid"], time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}", sec=time.time() - t0)


def run_power(idx, opts, workers, rows=None):
    """P_i(r) for the claims rc.CLAIMS[idx] (one job per claim, as the power stage); opts: grid, draws, seed, thr,
    yardstick, perm, exclude."""
    OPTS.clear()
    OPTS.update(opts)
    ROWS.clear()
    ROWS.update(rows or {})
    with Pool(workers) as pool:
        return pool.map(_power_job, list(idx), chunksize=1)


def power_log(pw, **extra):
    ok = [r for r in pw if r["ok"]]
    vmax = float(max([r.get("verify_max_dp", 0) for r in ok] or [0]))
    return dict(extra, jobs=len(pw), exceptions=sum(not r["ok"] for r in pw),
                exception_kinds=sorted({r["error"].split(":")[0] for r in pw if not r["ok"]}),
                usable=sum(1 for r in ok if r["usable"]), not_usable=sum(1 for r in ok if not r["usable"]),
                verify_max_dp=vmax, self_check_pass=bool(vmax <= rp1.SELF_CHECK_MAX),
                capped_chunk_sizes=int(sum(r.get("capped", 0) for r in ok)),
                routed_chunks=int(sum(r.get("routed_chunks", 0) for r in ok)),
                routed_log_draws=int(sum(r.get("routed_log_draws", 0) for r in ok)),
                sec_per_job_median=float(np.median([r["sec"] for r in pw])) if pw else None)


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


def read_jsonl(path):
    return [json.loads(x) for x in open(path)]


def thresholds_for(t_depth):
    """the power stage's threshold grid plus the family's e-BH depth (run_confirm / run_power_A1)."""
    return sorted(set(rc.THR_GRID + [round(t_depth, 6)])) if t_depth else list(rc.THR_GRID)


# ================================================================================================ r*
def solve_pchip(P_matrix, O_vector, grid):
    """r* solving sum_i P_i(r) = sum_i O_i with the summed curve S(r) interpolated by a monotone cubic (PCHIP) through
    the grid values instead of a line; bounds, first crossing and the returned fields as expected_power_A1.solve_rstar."""
    P = np.atleast_2d(np.asarray(P_matrix, float))
    O = float(np.sum(O_vector))
    g = np.asarray(grid, float)
    S = P.sum(axis=0)
    out = dict(S=S.tolist(), O=O, non_monotone=bool(np.any(np.diff(S) < 0)), rstar=None, bound=None)
    if O < S[0]:
        out["bound"] = f"<{g[0]:g}"
        return out
    if O > S[-1]:
        out["bound"] = f">{g[-1]:g}"
        return out
    f = PchipInterpolator(g, S)
    for k in range(len(g) - 1):
        lo, hi = S[k], S[k + 1]
        if min(lo, hi) <= O <= max(lo, hi):
            if O == lo:
                out["rstar"] = float(g[k])
            elif O == hi:
                out["rstar"] = float(g[k + 1])
            else:
                out["rstar"] = float(optimize.brentq(lambda r: float(f(r)) - O, g[k], g[k + 1], xtol=1e-12))
            return out
    out["rstar"] = float(g[-1])
    return out


def solver(method):
    return ep1.solve_rstar if method == "linear" else solve_pchip


def boot(P, O, papers, grid, method="linear", B=B, seed=BOOT_SEED):
    """cluster bootstrap over papers with the resampling stream and percentiles of expected_power_A1.bootstrap_rstar
    (papers resampled with replacement, every claim of a drawn paper enters; P_i(r) not re-simulated)."""
    P, O, papers = np.asarray(P, float), np.asarray(O, float), np.asarray(papers)
    up = np.unique(papers)
    idx = {u: np.flatnonzero(papers == u) for u in up}
    rng = np.random.default_rng(seed)
    solve = solver(method)
    vals = []
    for _ in range(B):
        take = np.concatenate([idx[u] for u in rng.choice(up, len(up), replace=True)])
        vals.append(ep1._rnum(solve(P[take], O[take], grid)))
    v = np.array(vals)
    return dict(point=solve(P, O, grid), ci95=[ep1._q(v, 0.025, "lower"), ep1._q(v, 0.975, "higher")],
                share_below=float(np.mean(v == -np.inf)), share_above=float(np.mean(v == np.inf)), B=B, method=method)


def rnum(sol):
    return ep1._rnum(sol)


def fmt_v(v, grid):
    if v == -np.inf:
        return f"<{grid[0]:g}"
    if v == np.inf:
        return f">{grid[-1]:g}"
    return "undefined" if not np.isfinite(v) else f"{v:.3f}"


def fmt_r(bs, grid):
    pt = bs["point"]
    r = f"{pt['rstar']:.3f}" if pt["rstar"] is not None else pt["bound"]
    return f"{r} (95% CI {fmt_v(bs['ci95'][0], grid)} to {fmt_v(bs['ci95'][1], grid)}; sum O {pt['O']:.0f})"


def rjson(bs, grid, n=None):
    pt = bs["point"]
    return dict(rstar=pt["rstar"], bound=pt["bound"], ci=[float(x) for x in bs["ci95"]], O=pt["O"], S=pt["S"],
                non_monotone=pt["non_monotone"], share_below=bs.get("share_below"), share_above=bs.get("share_above"),
                grid=list(grid), claims=n, text=fmt_r(bs, grid))


def assemble(fam_R2, power_by_id, paper_of, t, subset=None, P_key="P"):
    """P (claims x grid) at threshold t (analyze_main_A1.interp_P), O and papers, for the F-R2 claims with a usable P,
    in the order of the family (as analyze_main_A1.e1). -> (P, O, papers, ids, n without usable P)"""
    P, O, papers, ids, miss = [], [], [], [], 0
    for cid, disc in fam_R2["discovered"].items():
        if subset is not None and cid not in subset:
            continue
        pw = power_by_id.get(cid)
        if not pw or not pw.get("ok") or not pw.get("usable"):
            miss += 1
            continue
        P.append(AM.interp_P(pw[P_key], t))
        O.append(float(disc))
        papers.append(paper_of[cid])
        ids.append(cid)
    return np.array(P), np.array(O), papers, ids, miss


# ================================================================================================ sealed inputs, e-BH
def sealed(name):
    """the sealed claim-level results of a run (read to compute; never printed): claims_results by claim, families."""
    d = MAIN / "confirm" / name / "SEALED"
    res = {r["claim_id"]: r for r in map(json.loads, open(d / "claims_results.jsonl"))}
    fv = json.load(open(d / "families_verdicts.json"))
    return res, fv["families"]


def stored_power(name, a1=True):
    """the stored P_i(r) of a run (A1 re-run: SEALED_A1/power.jsonl; development rehearsals: SEALED/power.jsonl)."""
    p = MAIN / "confirm" / name / ("SEALED_A1" if a1 else "SEALED") / "power.jsonl"
    return {r["claim_id"]: r for r in map(json.loads, open(p)) if not r.get("no_adni")}


def ebh_family(evals):
    """e-BH (q 0.10) over the claims with an e-value -> dict(m, discoveries, t_depth, discovered) (run_confirm.families)."""
    ids = [k for k, v in evals.items() if v is not None]
    rej = ev.ebh([evals[k] for k in ids], Q) if ids else []
    R_ = int(np.sum(rej))
    return dict(m=len(ids), discoveries=R_, t_depth=(len(ids) / (Q * max(R_, 1)) if ids else None),
                discovered={k: bool(r) for k, r in zip(ids, rej)})


def loco_family(claims_results, fam_R2, cohort):
    """F-R2 without one cohort: option e = product over the remaining non-failed chunks (analyze_main_A1.option_e),
    claim e = min over options with an e-value; e-BH re-run within the remaining family. cohort None = no cohort left
    out (must reproduce the sealed family)."""
    es = {}
    for cid in fam_R2["discovered"]:
        opts = claims_results[cid]["ev"]["R2"]["options"]
        v = [AM.option_e(o, (cohort,) if cohort else ()) for o in opts]
        v = [x for x in v if x is not None]
        if v:
            es[cid] = min(v)
    return ebh_family(es), es


# ================================================================================================ NR-1b restrictions
DX_LEVELS = {"CU": ("CN",), "MCI": ("MCI",), "DEM": ("Dementia",), "IMP": ("MCI", "Dementia"), "ND": ("CN", "MCI")}
CODE_RX = re.compile(r"^(CU|MCI|DEM|IMP|ND|APOS|ANEG|ALL|NONE|AGE>=\d{2})$")


def restriction_mask(df, code):
    """rows kept by a restriction code (NR-1b). Diagnosis codes use the harmonised diagnosis (CN / MCI / Dementia);
    APOS / ANEG the engine's amyloid status (cohort and tracer cut-offs, as the transport composition); AGE>=k the age
    column; ALL keeps every row. A row whose diagnosis, amyloid status or age is missing is not kept by a restriction on it."""
    if not CODE_RX.match(code) or code == "NONE":
        raise ValueError(f"not a restriction code: {code}")
    if code == "ALL":
        return np.ones(len(df), bool)
    if code in DX_LEVELS:
        return df["diagnosis"].isin(DX_LEVELS[code]).to_numpy()
    if code in ("APOS", "ANEG"):
        a = pc.ec.indicator(df, "amyloid_positive", None)
        return a.eq(1.0 if code == "APOS" else 0.0).to_numpy()
    k = float(code.split(">=")[1])
    return (pd.to_numeric(df["age"], errors="coerce") >= k).to_numpy()


def load_population_map(path):
    """the frozen NR-1b map: ordered rules (rule_id, code, pattern); first match wins; no match -> ALL (listed)."""
    rules = []
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith("#") or line.startswith("rule_id\t"):
            continue
        rid, code, pattern = line.rstrip("\n").split("\t")[:3]
        if not CODE_RX.match(code):
            raise SystemExit(f"population map: bad code {code} in rule {rid}")
        rules.append((rid, code, re.compile(pattern, flags=re.I)))
    return rules


def map_population(text, rules):
    for rid, code, rx in rules:
        if rx.search(text or ""):
            return code, rid
    return "ALL", "none (default ALL)"


# ================================================================================================ development checks (D only)
M1_SEED = 20261124                           # scripts/methods/m12_banks.py (M1 banks)
M1_RBANK = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
M1_DIR = MAIN / "results" / "methods"


def m1_claims():
    """the M1 claim set on D (scripts/methods/m12_banks.py): testable M-sub / M-cont claims of ensemble_v1 with R2 and ME
    readings, in the order of the stored clean banks; rc.DF / rc.CLAIMS must be the D tables / ensemble_v1."""
    meta = json.load(open(M1_DIR / "banks_clean_meta.json"))
    pos = {c["claim_id"]: i for i, c in enumerate(rc.CLAIMS)}
    return [pos[c["claim_id"]] for c in meta["claims"]], meta


def bank_rng(prefix, r, cid, seed=M1_SEED):
    """the generators of m12_banks.py: [seed, crc32('<prefix>|<r>|<claim>')] (prefix 'obs' or 'P')."""
    return np.random.default_rng([seed, zlib.crc32(f"{prefix}|{r}|{cid}".encode())])


def bank_claim(rec, df, src, rs, n, rng_of, yardstick="marginal", perm="chunk"):
    """claim-level e-value bank (m12_banks.claim_e_bank generalised): for each r, n draws planted at r x |yardstick| on
    df. -> (array len(rs) x n, yardstick) or (None, yardstick) if the claim has no yardstick / eligible R2 chunk."""
    me = ep1.own_me(rec, df, src) if yardstick == "marginal" else (own_me_cond(rec, df, src) or {}).get("iv")
    groups = ep1.prepare(rec, df, src, "R2")
    if me is None or not groups:
        return None, me
    if perm in ("group", "group_raw"):
        for G in groups:
            for C in G["chunks"]:
                set_cells(C, center=(perm == "group"))
    out = np.empty((len(rs), n))
    for k, r in enumerate(rs):
        E, _, _ = claim_e(groups, r * abs(me), n, rng_of(r), perm)
        out[k] = E.min(axis=0)
    return out, me


def bank_diff(a, b, thresholds=(10.0, 100.0, 1e3, 1e4, 1e5, 1e6)):
    """comparison of two e-value banks computed on different nodes (BLAS kernels may differ in the last bit): maximum
    relative difference, number of values not bitwise equal, and whether any decision e >= t changes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.size else 0.0
    flips = int(sum(int(np.sum((a >= t) != (b >= t))) for t in thresholds))
    return dict(max_rel_diff=rel, not_bitwise_equal=int(np.sum(a != b)), values=int(a.size), decision_changes=flips)


def m1_run(obs, Pb, papers, true_idx, grid, reps=200, Bb=300, seed=1000, method="linear"):
    """M1 literatures (scripts/methods/m12_analyze.run with a grid and an interpolation option): replicate k takes the
    observed draw k of every claim at its true size -> e-BH (q 0.10) -> O, t = m / (q max(R, 1)); P_i(r) = share of the
    claim's P bank (claims x grid x draws) with e >= t; r* and its cluster-bootstrap CI (B resamples, seed + k)."""
    m = obs.shape[0]
    out = []
    for k in range(reps):
        e = obs[np.arange(m), true_idx, k]
        O = ev.ebh(e, Q).astype(float)
        R_ = int(O.sum())
        t = m / (Q * max(R_, 1))
        P = (Pb >= t).mean(axis=2)
        bs = boot(P, O, papers, grid, method=method, B=Bb, seed=seed + k)
        out.append(dict(R=R_, t=t, rstar=rnum(bs["point"]), lo=bs["ci95"][0], hi=bs["ci95"][1], raw=float(O.mean())))
    return out


def m1_target(Pb_full, axis_full, true_r, t, grid, method="linear"):
    """power-equivalent size (m12_analyze.target_dagger): r solving sum_i P_i(r) = sum_i P_i(r_i) at depth t, with
    P_i(r_i) from the claim's P bank at its true size; Pb_full (claims x axis_full x draws) holds every true size, the
    analysis grid is a subset of axis_full."""
    full = (Pb_full >= t).mean(axis=2)
    ax = [float(x) for x in axis_full]
    expected = full[np.arange(len(true_r)), [ax.index(float(r)) for r in true_r]].sum()
    cols = [ax.index(float(g)) for g in grid]
    return rnum(solver(method)(full[:, cols], np.array([expected]), grid))


def m1_summ(recs, target, grid):
    """m12_analyze.summ with the grid edges of the analysis grid (r* beyond the grid counted at the edge for the median)."""
    r = np.array([x["rstar"] for x in recs])
    lo = np.array([x["lo"] for x in recs])
    hi = np.array([x["hi"] for x in recs])
    fin = np.isfinite(r)
    rr = np.where(fin, r, np.where(r < 0, grid[0], grid[-1]))
    return dict(median=float(np.median(rr)), iqr=[float(np.percentile(rr, 25)), float(np.percentile(rr, 75))],
                share_below_grid=float(np.mean(r == -np.inf)), share_above_grid=float(np.mean(r == np.inf)),
                coverage=float(np.mean((lo <= target) & (target <= hi))),
                bias=(float(np.median(rr)) - target if np.isfinite(target) else None), target=target,
                raw_rate=float(np.mean([x["raw"] for x in recs])), mean_R=float(np.mean([x["R"] for x in recs])),
                hi_below_05=float(np.mean(hi < 0.5)), t_median=float(np.median([x["t"] for x in recs])))


# ================================================================================================ gates
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def relpath(p):
    return str(Path(p).resolve().relative_to(MAIN.parent))


def record_path(part):
    return PROV / f"posthoc_NR_record_20261207_{part}.txt"


def gate(roles, part, files):
    """role D only: development (no gate). Confirmation roles: the P4 freeze (run_confirm.gate), paths.py and the A1
    files as recorded in the A1 addendum (run_power_A1.a1_gate), and the sha256 of every NR file (scripts and frozen
    tables) written in the part record before the run. -> (mode, {file: sha256})"""
    if set(roles) == {"D"}:
        return "rehearsal", {}
    mode, hashes = rp1.a1_gate(roles, None)
    rec = record_path(part)
    txt = rec.read_text() if rec.exists() else ""
    out = dict(hashes)
    for f in files:
        h = sha(f)
        if h not in txt:
            raise SystemExit(f"{relpath(f)}: sha256 {h} is not in {rec.name}; record it before the run")
        out[relpath(f)] = h
    return mode, out


def out_dir(part, tag, mode):
    """results/posthoc/NR_<part>_<tag>/; development runs (role D) write only to tags starting with 'dev'."""
    if mode == "rehearsal" and not tag.startswith("dev"):
        raise SystemExit("role D writes only to tags starting with 'dev'")
    if mode != "rehearsal" and tag not in ANN:
        raise SystemExit(f"confirmation tag must be one of {list(ANN)}")
    d = OUT / f"NR_{part}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def once(path):
    """outputs of a confirmation run are written once."""
    if Path(path).exists():
        raise SystemExit(f"{relpath(path)} exists: written once")
    return path


def setup(roles, claims, variant="primary"):
    """tables and compiled claims through the frozen pipeline (run_confirm.load_tables / load_claims; the variant sets
    the variance of the OLS readings: 'modelbased' = model-based errors)."""
    rc.DF, counts = rc.load_tables(roles)
    rc.CLAIMS, integ = rc.load_claims(claims, variant, list(rc.DF.columns))
    if variant == "primary" and (integ["record_mismatch_vs_stored"] or integ["recompile_failed"]):
        raise SystemExit(f"claim compilation differs from the stored records: {integ}")
    return integ
