#!/usr/bin/env python3
"""WP5 planted-truth gates on D (prespecification: main/provenance/prespecified_WP5_gates.txt).
Real exposure X, modifier M and cohort x tracer chunks of the D role; only the outcome is simulated. Specs come from
p4_core.compile_claim on fixed template annotations. Per draw the fixed design is solved directly (OLS), verified
against p4_core.execute on the first draws of every chunk (max |dp| reported). Only aggregate rates are written.
usage: p4_gates.py [workers] [--smoke] [--modelbased] [--g5only]   (env P4_D_SOURCE=04 run of record | ref development)
--g5only: Amendment 3 G5 re-run (new seed base SEED_G5, D18 pooling via p4_core.pool)."""
import json
import math
import sys
import time
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve()
MAIN = HERE.parents[1]
sys.path.insert(0, str(MAIN / "engine"))
import p4_core as pc  # noqa: E402

sys.path.insert(0, str(MAIN / "engine/fig3/scripts/harmonise"))
import common as cm  # noqa: E402  (snapshot; registry check only)

ev = pc.ev
OUT = MAIN / "results"
D04 = MAIN / "engine/fig3/data/D"
DREF = MAIN.parents[1] / "reference_build/data/D"     # read-only fallback (development)
SEED, ALPHA = 20261121, 0.10
N_W0, N_W2, N_POW, N_EQ = 1000, 1000, 400, 2000       # D8: 2,000 equivalence draws per sign per cell
N_POW_BIN = 200
SD_SIZES = (0.1, 0.2, 0.3)
REL_SIZES = (0.25, 0.5, 1.0)
LOGIT_SIZES = (0.2, 0.4, 0.6)
N_VERIFY = 10
SMOKE = "--smoke" in sys.argv
# D1 (decisions_design_20261121): HC3 is the primary variance of every OLS reading; --modelbased = sensitivity run.
# (--hc3 was the post-hoc diagnostic flag of amendment 2 and is now the default; it is accepted and ignored.)
COV = "nonrobust" if "--modelbased" in sys.argv else "HC3"
pc.CONFIG["cov"] = COV
SUF = ("_SMOKE" if SMOKE else "") + ("_MODELBASED" if COV == "nonrobust" else "") + \
    ("_DEVREF" if __import__("os").environ.get("P4_D_SOURCE", "04") == "ref" else "")


def A(x, xt, y, yt, mod, mt, st, d="harmful", mtype="subgroups", form="M-sub"):
    return dict(form=form, modifier=mod, modifier_text=mt, modifier_type=mtype, exposure=x, exposure_text=xt,
                outcome=y, outcome_text=yt, stronger_in=st, xy_direction=d, evidence="interaction_reported")


TEMPLATES = {
    "A": A("amyloid_pet", "global amyloid", "tau_pet", "temporal meta-ROI tau", "sex", "women vs men", "women"),
    "B": A("tau_pet", "temporal tau", "cog_global", "MMSE", "amyloid", "amyloid-positive vs negative", "amyloid-positive"),
    "C": A("amyloid_pet", "global amyloid", "cog_global_change", "CDR-SB change", "apoe4", "carriers vs non-carriers", "e4 carriers"),
    "D": A("amyloid_pet", "global amyloid", "mri_hippocampus", "hippocampal volume", "sex", "women vs men", "women"),
    "E": A("tau_pet", "temporal tau", "cog_global", "CDR-SB", "apoe4", "carriers vs non-carriers", "e4 carriers"),
    "F": A("amyloid_pet", "global amyloid", "progression", "progression", "sex", "women vs men", "women"),
    "G": A("amyloid_pet", "global amyloid", "tau_pet", "temporal meta-ROI tau", "age", "age", "older age", mtype="continuous", form="M-cont"),
    "H": A("tau_pet", "temporal tau", "cog_global", "CDR-SB", "education_reserve", "years of education", "lower education",
           mtype="continuous", form="M-cont"),
    "I": A("amyloid_pet", "global amyloid", "mri_hippocampus", "hippocampal volume", "clinical_stage", "cognitively unimpaired vs impaired",
           "cognitively impaired"),
    "J": A("amyloid_pet", "global amyloid", "tau_pet", "temporal meta-ROI tau", "clinical_stage", "dementia vs MCI", "dementia"),
    "K": A("sex", "sex", "tau_pet", "temporal meta-ROI tau", "amyloid", "A+ vs A-", "amyloid-positive", d="worse in women"),
    # WP4 columns (p4ext). Named placeholders: a template that does not compile on the tables used (column or mapping
    # absent) is reported as SKIPPED with its reason, never silently dropped.
    "L": A("amyloid_pet", "global amyloid", "tau_pet", "temporal meta-ROI tau", "race_ethnicity",
           "non-Hispanic Black vs non-Hispanic White", "non-Hispanic Black"),
    "M": A("tau_pet", "temporal tau", "cog_domain", "memory composite", "sex", "women vs men", "women"),
    "N": A("amyloid_pet", "global amyloid", "mri_wmh", "white matter hyperintensity volume", "apoe4", "carriers vs non-carriers",
           "e4 carriers"),
}
FIXED_ROI = {"mri_hippocampus": "hippocampus_icv_ratio", "mri_wmh": "wmh_tcv_pct"}   # one column per template
SKIPPED = {}
D = None
RATIO = None
SRC = None


def load():
    global D, RATIO, SRC
    if D is None:
        import os
        want = os.environ.get("P4_D_SOURCE", "04")                # run of record: "04"; development: "ref"
        SRC = src = DREF if want == "ref" else D04
        cohorts = ["A4LEARN", "ADNI", "ADNI_DOD", "HABS", "HABS_HD", "MCSA", "POINTER", "SCAN"]
        parts = []
        for c in cohorts:
            base = src / f"{c}.csv"
            if not base.exists():
                raise SystemExit(f"{base} missing: the D tables of {src} are incomplete")
            t = pd.read_csv(base, low_memory=False)
            ext = src / f"{c}_p4ext.csv"
            if src == D04:
                if not ext.exists():
                    raise SystemExit(f"{ext} missing: the WP4 extension tables are incomplete")
                e = pd.read_csv(ext, low_memory=False)
                assert e.person_code.is_unique and set(e.person_code) <= set(t.person_code), c
                t = t.merge(e, on="person_code", how="left", validate="one_to_one")
            parts.append(t)
        D = pd.concat(parts, ignore_index=True)
        reg = pd.read_csv(cm.REG)
        ct = pd.crosstab(reg.dataset, reg.role)
        RATIO = ((ct["C1"] + ct["C2"]) / ct["D"]).to_dict()
    return D


def compiles(tk):
    rec = pc.compile_claim(TEMPLATES[tk], list(load().columns))
    if rec["status"] != "ok":
        SKIPPED[tk] = rec["why"]
        return False
    return True


def specs(tk):
    rec = pc.compile_claim(TEMPLATES[tk], list(load().columns))
    assert rec["status"] == "ok", (tk, rec["why"])
    R = rec["readings"]
    pick = lambda L, sc: [s for s in L if s["scale"] == sc and s["y"] == (FIXED_ROI.get(TEMPLATES[tk]["outcome"], s["y"]))]  # noqa: E731
    out = dict(r2=pick(R["R2"], "raw")[0], r2log=(pick(R["R2"], "log") or [None])[0], me=pick(R["ME"], "raw")[0],
               melog=(pick(R["ME"], "log") or [None])[0])
    if "R1" in R:
        out["r1in"] = pick(R["R1"], "raw")[0]
        out["r1out"] = dict(out["r1in"], pop=[out["r1in"]["pop"][0], "outside" if out["r1in"]["pop"][1] == "inside" else "inside"])
    eqrec = pc.compile_claim(dict(TEMPLATES[tk], form="M-null", stronger_in=None), list(load().columns))
    out["eq"] = [s for s in eqrec["readings"]["EQ"] if s["y"] == out["r2"]["y"] and s["scale"] == "raw"][0]
    return out


# ------------------------------------------------------------------------------------------------ fast fits
def ols_p(X, y, col, orient):
    """p4_core.fast_ols with the run's variance (D1: HC3 primary); singular design -> no rejection."""
    try:
        return pc.fast_ols(X, y, col, orient, cov=COV)
    except (np.linalg.LinAlgError, pc.NotEstimable):
        return 1.0, np.nan, np.nan


LAST_LOGIT_CONVERGED = [True]


def logit_p(X, y, col, orient):
    """as p4_core.execute for a binary outcome; the convergence flag of the last fit is kept for D19."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = sm.Logit(y, X).fit(disp=0, maxiter=200)
        except Exception:  # noqa: BLE001
            LAST_LOGIT_CONVERGED[0] = False
            return 1.0, np.nan, np.nan
    LAST_LOGIT_CONVERGED[0] = bool(f.mle_retvals.get("converged", True))
    z = f.params[col] / f.bse[col] * orient
    p = float(stats.norm.sf(z))
    return (p if math.isfinite(p) else 1.0), float(f.params[col]), float(f.bse[col])


def z(v):
    return (v - v.mean()) / v.std(ddof=1)


class Chunk:
    """Fixed analysis rows of the R2 reading in one chunk; X, M, groups and the designs of every reading."""

    def __init__(self, tk, ch):
        S = self.S = specs(tk)
        df = load()
        g = df[pc.chunk(S["r2"], df) == ch]
        self.g = g
        t = pc.table(S["r2"], g)
        self.idx = t.index
        self.x, self.y, self.m = t["x0"].to_numpy(float), t["y"].to_numpy(float), t["m"].to_numpy(float)
        self.cont = S["r2"]["mod"]["kind"] == "continuous"
        self.binary = S["r2"]["y_mode"] == "binary"
        self.h1, self.s = S["r2"]["h1"], S["r2"]["s"]
        self.n = len(t)
        self.cohort = ch.split("|")[0]
        xz = z(self.x)
        mu_ = z(self.m) if self.cont else self.m
        Xm = np.column_stack([np.ones(self.n), xz, mu_])
        if self.binary:
            f = sm.Logit(self.y, Xm).fit(disp=0, maxiter=200)
            self.lin = Xm @ f.params
            self.beta = float(f.params[1])
        else:
            b = np.linalg.lstsq(Xm, self.y, rcond=None)[0]
            self.mu = Xm @ b
            self.res = self.y - self.mu
            self.sd = float(self.res.std(ddof=1))
            self.beta = float(b[1])
            self.pos = bool((self.y > 0).all())
            if S["r2log"] is not None and self.pos:
                bl = np.linalg.lstsq(Xm, np.log(self.y), rcond=None)[0]
                self.mul = Xm @ bl
                self.resl = np.log(self.y) - self.mul
        self.xz, self.mz = xz, mu_
        if self.cont:
            q = np.quantile(self.m, [1 / 3, 2 / 3])
            self.strata = np.digitize(self.m, q)
        else:
            self.strata = self.m.astype(int)

    # --- one draw of every reading on rows `sel` (None = all) with outcome ys
    def draw(self, ys, sel=None):
        x, m = (self.x, self.m) if sel is None else (self.x[sel], self.m[sel])
        y = ys if sel is None else ys[sel]
        n = len(y)
        out = dict(n=n, ok=True)
        if n < pc.N_MIN or (not self.cont and min((m == 1).sum(), (m == 0).sum()) < pc.CLASS_MIN) \
                or (self.binary and min((y == 1).sum(), (y == 0).sum()) < pc.CLASS_MIN):
            out["ok"] = False
            return out
        xz = z(x)
        mm = z(m) if self.cont else m
        X2 = np.column_stack([np.ones(n), xz, mm, xz * mm])
        X0 = np.column_stack([np.ones(n), xz])
        fit = logit_p if self.binary else ols_p
        out["r2"], b, se = fit(X2, y, 3, self.h1)
        out["eq_conv"] = LAST_LOGIT_CONVERGED[0] if self.binary else True
        sdy = 1.0 if self.binary else float(np.std(y, ddof=1))
        out["eq_b"], out["eq_se"] = b / sdy, se / sdy
        out["me"] = fit(X0, y, 1, self.s)[0]
        if not self.binary and self.S["r2log"] is not None:
            if (y > 0).all():
                ly = np.log(y)
                out["r2log"] = ols_p(X2, ly, 3, self.h1)[0]
                out["melog"] = ols_p(X0, ly, 1, self.s)[0]
            else:
                # Amendment 2: as the executor, the log reading drops rows with Y* <= 0 and re-standardises X (and a
                # continuous M) on the remaining rows. Previously p = 1 was assigned, which differed from p4_core.
                out["nonpos"] = True
                k_ = y > 0
                xk, mk, lyk = x[k_], m[k_], np.log(y[k_])
                if k_.sum() < 5 or len(np.unique(xk)) < 2 or (not self.cont and len(np.unique(mk)) < 2):
                    out["r2log"] = out["melog"] = 1.0         # the executor would raise NotEstimable -> no rejection
                else:
                    xzk = z(xk)
                    mmk = z(mk) if self.cont else mk
                    nk = int(k_.sum())
                    out["r2log"] = ols_p(np.column_stack([np.ones(nk), xzk, mmk, xzk * mmk]), lyk, 3, self.h1)[0]
                    out["melog"] = ols_p(np.column_stack([np.ones(nk), xzk]), lyk, 1, self.s)[0]
                out["n_log"] = int(k_.sum())
        if "r1in" in self.S:
            pin = self.S["r1in"]["pop"][1] == "inside"
            for k, grp in (("r1in", 1.0 if pin else 0.0), ("r1out", 0.0 if pin else 1.0)):
                kk = m == grp
                if kk.sum() < 3 or len(np.unique(x[kk])) < 2:   # as the executor: any estimable subgroup (papers report them)
                    out[k] = 1.0
                    continue
                Xg = np.column_stack([np.ones(kk.sum()), z(x[kk])])
                out[k] = fit(Xg, y[kk], 1, self.s)[0]
        return out

    def verify(self, ys):
        """max |p_fast - p_executor| over the readings, on the full chunk."""
        g2 = self.g.copy()
        g2.loc[self.idx, self.S["r2"]["y"]] = ys
        f = self.draw(ys)
        if not f["ok"]:                            # an ineligible draw (e.g. binary class < 10) is not compared
            return 0.0
        dif = []
        for k in ("r2", "r2log", "me", "melog", "r1in", "r1out"):
            sp = self.S.get(k)
            if sp is None or k not in f:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p = pc.execute(sp, g2, cov=COV)["p"]
            except Exception:  # noqa: BLE001
                p = 1.0
            dif.append(abs(p - f[k]))
        r = pc.execute(self.S["eq"], g2, cov=COV)  # M-null orientation of M is arbitrary: compare magnitudes
        dif.append(abs(abs(r["b"]) - abs(f["eq_b"])))
        return max(dif)


def eq_c(ch, target):
    """planted coefficient c (Y units) on z(X) x M so that the interaction on the z(Y) scale is `target`."""
    v = ch.xz * ch.mz * np.sign(target)
    V0 = np.var(ch.mu, ddof=1) + np.var(ch.res, ddof=1)
    cov = np.cov(ch.mu, v)[0, 1]
    vv = np.var(v, ddof=1)
    f = lambda c: c / math.sqrt(V0 + 2 * c * cov + c * c * vv) - abs(target)  # noqa: E731
    return float(optimize.brentq(f, 0, 50 * math.sqrt(V0))) * np.sign(target)


def run_chunk(args):
    tk, ch = args
    ch_ = Chunk(tk, ch)
    rng = np.random.default_rng([SEED, zlib.crc32(f"{tk}|{ch}".encode())])
    n = ch_.n
    ratio = RATIO.get(ch_.cohort, 0.66)
    nconf = int(round(n * ratio))
    nw0, nw2, npow, neq = (30, 30, 20, 20) if SMOKE else (N_W0, N_W2, N_POW if not ch_.binary else N_POW_BIN, N_EQ)
    res = {}
    vmax = 0.0

    def sim(world, gen, k, conf=False, verify=False):
        nonlocal vmax
        rows = []
        for i in range(k):
            ys = gen()
            sel = rng.choice(n, nconf, replace=False) if conf else None
            rows.append(ch_.draw(ys, sel))
            if verify and i < N_VERIFY:
                vmax = max(vmax, ch_.verify(ys))
        res[world] = rows

    if ch_.binary:
        bern = lambda lin: (rng.random(n) < 1 / (1 + np.exp(-lin))).astype(float)  # noqa: E731
        sim("W0", lambda: bern(ch_.lin), nw0, verify=True)
        for conf in (False, True):
            tag = "conf" if conf else "D"
            for dl in LOGIT_SIZES:
                sim(f"W1sd_{dl}_{tag}", lambda dl=dl: bern(ch_.lin + dl * ch_.h1 * ch_.xz * ch_.mz), npow, conf)
            for r in REL_SIZES:
                c = r * abs(ch_.beta)
                sim(f"W1rel_{r}_{tag}", lambda c=c: bern(ch_.lin + c * ch_.h1 * ch_.xz * ch_.mz), npow, conf)
        for sgn in (1, -1):
            c = sgn * pc.CONFIG["eq_margin_logor"]
            sim(f"EQ_{'+' if sgn > 0 else '-'}", lambda c=c: bern(ch_.lin + c * ch_.xz * ch_.mz), neq)
    else:
        mu, res_ = ch_.mu, ch_.res
        sim("W0", lambda: mu + rng.permutation(res_), nw0, verify=True)

        def within():
            r = res_.copy()
            for v in np.unique(ch_.strata):
                kk = ch_.strata == v
                r[kk] = rng.permutation(res_[kk])
            return mu + r
        sim("W0h", within, nw0)
        for conf in (False, True):
            tag = "conf" if conf else "D"
            for dl in SD_SIZES:
                c = dl * ch_.sd
                sim(f"W1sd_{dl}_{tag}", lambda c=c: mu + rng.permutation(res_) + c * ch_.h1 * ch_.xz * ch_.mz, npow, conf,
                    verify=(dl == 0.3 and not conf))
            for r in REL_SIZES:
                c = r * abs(ch_.beta)
                sim(f"W1rel_{r}_{tag}", lambda c=c: mu + rng.permutation(res_) + c * ch_.h1 * ch_.xz * ch_.mz, npow, conf)
        if ch_.S["r2log"] is not None and ch_.pos:
            ml, rl = ch_.mul, ch_.resl
            for kf in (1, 3):
                sim(f"W2_k{kf}", lambda kf=kf: np.exp(ml.mean() + kf * (ml - ml.mean()) + rng.permutation(rl)), nw2)
        for sgn in (1, -1):
            c = eq_c(ch_, sgn * pc.CONFIG["eq_margin_sd"])
            sim(f"EQ_{'+' if sgn > 0 else '-'}", lambda c=c: mu + rng.permutation(res_) + c * ch_.xz * ch_.mz, neq)
    meta = dict(template=tk, chunk=ch, n=n, n_conf=nconf, n_in=int((ch_.m == 1).sum()) if not ch_.cont else None,
                beta_main=ch_.beta, sd_res=(None if ch_.binary else ch_.sd), verify_max_abs_diff=vmax,
                haslog=bool(ch_.S["r2log"] is not None and not ch_.binary and ch_.pos))
    return meta, res


# ------------------------------------------------------------------------------------------------ summaries
def e_of(rows, key):
    """per-draw chunk e-value (1 for an ineligible draw: the chunk drops out of the product). A log reading with dropped
    non-positive rows uses its own n, as p4_core.evaluate does."""
    nk = lambda r: r.get("n_log", r["n"]) if key in ("r2log", "melog") else r["n"]  # noqa: E731
    return np.array([ev.e_mixlr(r[key], nk(r)) if r["ok"] and key in r else 1.0 for r in rows], float)


def rate(rows, key):
    v = [r[key] < ALPHA for r in rows if r["ok"] and key in r]
    return float(np.mean(v)) if v else float("nan")


def main():
    workers = int(next((a for a in sys.argv[1:] if a.isdigit()), 8))
    t0 = time.time()
    L = [f"registry sha256 ok: {cm.check_registry()[:16]}"]
    df = load()
    L.append(f"D tables: {SRC} ({len(df)} people){'  [SMOKE RUN]' if SMOKE else ''}")
    jobs = []
    for tk in TEMPLATES:
        if not compiles(tk):
            continue
        S = specs(tk)
        lab = pc.chunk(S["r2"], df)
        for ch, g in df.groupby(lab):
            if pc.sample(S["r2"], g)["eligible"]:
                jobs.append((tk, ch))
    if SMOKE:
        jobs = [next(j for j in jobs if j[0] == tk) for tk in TEMPLATES if any(j[0] == tk for j in jobs)]
    L.append(f"variance of OLS readings: {COV} ({'primary, D1' if COV == 'HC3' else 'SENSITIVITY run'}); logistic: model-based")
    L.append(f"eligible (template, chunk) pairs: {len(jobs)}  " +
             ", ".join(f"{tk} {sum(j[0] == tk for j in jobs)}" for tk in TEMPLATES if tk not in SKIPPED))
    for tk, why in SKIPPED.items():
        L.append(f"  SKIPPED template {tk}: does not compile on these tables ({why})")
    L.append("  templates with no eligible chunk: " + (", ".join(tk for tk in TEMPLATES if tk not in SKIPPED
                                                                and not any(j[0] == tk for j in jobs)) or "none"))
    with Pool(workers) as pool:
        out = pool.map(run_chunk, jobs, chunksize=1)
    # chunk-level table
    rows = []
    for meta, res in out:
        for w, R in res.items():
            d = dict(meta, world=w, sims=len(R), eligible_draws=int(sum(r["ok"] for r in R)),
                     nonpos_draws=int(sum(bool(r.get("nonpos")) for r in R)))
            for k in ("r2", "r2log", "me", "melog", "r1in", "r1out"):
                d[k] = rate(R, k)
            ok = [r for r in R if r["ok"] and "r1in" in r]
            d["contrast_in"] = float(np.mean([(r["r1in"] < ALPHA) and (r["r1out"] >= ALPHA) for r in ok])) if ok else np.nan
            d["exactly_one"] = float(np.mean([(r["r1in"] < ALPHA) != (r["r1out"] < ALPHA) for r in ok])) if ok else np.nan
            okl = [r for r in R if r["ok"] and "r2log" in r]
            d["r2_both"] = float(np.mean([(r["r2"] < ALPHA) and (r["r2log"] < ALPHA) for r in okl])) if okl else np.nan
            rows.append(d)
    C = pd.DataFrame(rows)
    C.to_csv(OUT / f"WP5_gates_chunks{SUF}.csv", index=False)
    L.append(f"max |p_fast - p_executor| over verified draws: {C.verify_max_abs_diff.max():.2e}")
    npd = ", ".join(f"{tk} {int(C[C.template == tk].nonpos_draws.sum())}" for tk in TEMPLATES
                    if tk in set(C.template) and C[C.template == tk].nonpos_draws.sum() > 0)
    L.append("draws whose simulated Y* had values <= 0 (log reading on the positive rows, as the executor): " + (npd or "none"))
    # claim-level (product over chunks per draw index) and pooled equivalence
    claim = []
    for tk in TEMPLATES:
        T = [(meta, res) for meta, res in out if meta["template"] == tk]
        if not T:
            continue
        worlds = sorted(set.intersection(*[set(res) for _, res in T]))
        for w in worlds:
            K = min(len(res[w]) for _, res in T)
            prod = lambda key: np.prod(np.vstack([e_of(res[w][:K], key) for _, res in T]), axis=0)  # noqa: E731
            d = dict(template=tk, world=w, chunks=len(T), draws=K)
            e2 = prod("r2")
            d["claim_r2_e10"] = float((e2 >= 10).mean())
            d["claim_r2_e100"] = float((e2 >= 100).mean())
            if all(meta["haslog"] for meta, _ in T):
                e2s = np.minimum(e2, prod("r2log"))
                d["claim_r2scale_e10"] = float((e2s >= 10).mean())
                d["claim_r2scale_e100"] = float((e2s >= 100).mean())
                ems = np.minimum(prod("me"), prod("melog"))
            else:
                d["claim_r2scale_e10"] = d["claim_r2_e10"]
                d["claim_r2scale_e100"] = d["claim_r2_e100"]
                ems = prod("me")
            d["claim_me_e10"] = float((ems >= 10).mean())
            d["claim_me_e100"] = float((ems >= 100).mean())
            if w.startswith("EQ") or w == "W0":
                bs = np.vstack([[r.get("eq_b", np.nan) if r["ok"] else np.nan for r in res[w][:K]] for _, res in T])
                ss = np.vstack([[r.get("eq_se", np.nan) if r["ok"] else np.nan for r in res[w][:K]] for _, res in T])
                wgt = np.where(np.isfinite(ss), 1 / ss ** 2, 0)
                bh = np.nansum(wgt * np.nan_to_num(bs), 0) / wgt.sum(0)
                sh = 1 / np.sqrt(wgt.sum(0))
                binary = TEMPLATES[tk]["outcome"] == "progression"
                dl = pc.CONFIG["eq_margin_logor"] if binary else pc.CONFIG["eq_margin_sd"]
                peq = np.maximum(stats.norm.sf((bh + dl) / sh), stats.norm.sf((dl - bh) / sh))
                d["eq_supported"] = float((peq < pc.CONFIG["eq_alpha"]).mean())
                d["eq_mean_b"] = float(np.mean(bh))
                d["eq_mean_se"] = float(np.mean(sh))
                # POST-HOC DIAGNOSTIC (amendment 2; not a gate): weights from n, not from the estimated SEs, so the
                # weights cannot correlate with the estimates; b = sum(n b) / sum(n), se = sqrt(sum(n^2 se^2)) / sum(n)
                ns = np.vstack([[r["n"] if r["ok"] else 0 for r in res[w][:K]] for _, res in T]).astype(float)
                ns = np.where(np.isfinite(ss) & np.isfinite(bs), ns, 0)
                bn = np.nansum(ns * np.nan_to_num(bs), 0) / ns.sum(0)
                sn = np.sqrt(np.nansum(ns ** 2 * np.nan_to_num(ss) ** 2, 0)) / ns.sum(0)
                pn = np.maximum(stats.norm.sf((bn + dl) / sn), stats.norm.sf((dl - bn) / sn))
                d["eq_supported_nw"] = float((pn < pc.CONFIG["eq_alpha"]).mean())
                d["eq_mean_b_nw"] = float(np.mean(bn))
            claim.append(d)
    Q = pd.DataFrame(claim)
    Q.to_csv(OUT / f"WP5_gates_claim{SUF}.csv", index=False)
    # ---------------- report
    L.append("")
    L.append("G1  R2 size, no interaction (chunk-pooled rejection at alpha 0.10; claim-level = product over chunks, e >= 10)")
    gate = []
    for tk in TEMPLATES:
        for w in ("W0", "W0h"):
            g = C[(C.template == tk) & (C.world == w)]
            q = Q[(Q.template == tk) & (Q.world == w)]
            if g.empty:
                continue
            r2, cl, cls = g.r2.mean(), float(q.claim_r2_e10.iloc[0]), float(q.claim_r2scale_e10.iloc[0])
            ok = 0.05 <= r2 <= 0.15 and cl <= 0.10 and cls <= 0.10
            gate.append(ok)
            L.append(f"  {tk} {w:4s} chunks {len(g):2d} n(med) {g.n.median():5.0f}  R2 {r2:.3f} [{g.r2.min():.3f}-{g.r2.max():.3f}]"
                     f"  claim e>=10 {cl:.3f} (with scale reading {cls:.3f})  -> {'pass' if ok else 'FAIL'}")
    L.append(f"  G1 overall: {'PASS' if all(gate) else 'FAIL'}")
    L.append("")
    L.append("G2  scale artefact (log-scale main effects tested on the raw scale): chunk-pooled rates")
    g2ok = []
    for tk in TEMPLATES:
        for w in ("W2_k1", "W2_k3"):
            g = C[(C.template == tk) & (C.world == w)]
            if g.empty:
                continue
            q = Q[(Q.template == tk) & (Q.world == w)]
            if w == "W2_k1":
                g2ok.append(g.r2_both.mean() <= 0.15)
            L.append(f"  {tk} {w}: raw R2 {g.r2.mean():.3f}; log R2 {g.r2log.mean():.3f}; both scales {g.r2_both.mean():.3f}"
                     f"  | claim e>=10 raw {float(q.claim_r2_e10.iloc[0]):.3f}, with scale reading {float(q.claim_r2scale_e10.iloc[0]):.3f}")
    L.append(f"  G2 (k = 1, both scales <= 0.15): {'PASS' if all(g2ok) else 'FAIL'}")
    L.append("")
    L.append("G3  R1 pattern under no interaction (descriptive): 'significant in the named group, not in the other'")
    for tk in TEMPLATES:
        for w in ("W0", "W0h"):
            g = C[(C.template == tk) & (C.world == w)]
            if g.empty or g.contrast_in.isna().all():
                continue
            L.append(f"  {tk} {w:4s}: contrast {g.contrast_in.mean():.3f} [{g.contrast_in.min():.3f}-{g.contrast_in.max():.3f}]; "
                     f"either group {g.exactly_one.mean():.3f}; R1-in {g.r1in.mean():.3f}, R1-out {g.r1out.mean():.3f}")
    L.append("")
    L.append("G4  power (descriptive): chunk-mean R2 | claim-level R2 with scale reading e>=10 / e>=100 | paired ME claim-level e>=10")
    for tk in TEMPLATES:
        for kind, sizes in (("W1sd", LOGIT_SIZES if TEMPLATES[tk]["outcome"] == "progression" else SD_SIZES), ("W1rel", REL_SIZES)):
            for s in sizes:
                parts = []
                for tag in ("D", "conf"):
                    w = f"{kind}_{s}_{tag}"
                    g = C[(C.template == tk) & (C.world == w)]
                    q = Q[(Q.template == tk) & (Q.world == w)]
                    if g.empty:
                        continue
                    parts.append(f"{tag}: {g.r2.mean():.2f} | {float(q.claim_r2scale_e10.iloc[0]):.2f} / {float(q.claim_r2scale_e100.iloc[0]):.2f}"
                                 f" | ME {float(q.claim_me_e10.iloc[0]):.2f}")
                if parts:
                    L.append(f"  {tk} {kind} {s}: " + "   ".join(parts))
    L.append("")
    L.append(f"G5  equivalence (pooled TOST, margin {pc.CONFIG['eq_margin_sd']} SD / log-OR {pc.CONFIG['eq_margin_logor']:.3f}):"
             " share 'no modification supported'")
    cells = []
    for tk in TEMPLATES:
        q = Q[(Q.template == tk) & Q.world.isin(["EQ_+", "EQ_-", "W0"])].set_index("world")
        if q.empty:
            continue
        a, b, c0 = q.loc["EQ_+", "eq_supported"], q.loc["EQ_-", "eq_supported"], q.loc["W0", "eq_supported"]
        cells += [a, b]
        L.append(f"  {tk}: at +delta {a:.4f} (mean b {q.loc['EQ_+', 'eq_mean_b']:.3f}), at -delta {b:.4f}"
                 f"  [draws {int(q.loc['EQ_+', 'draws'])}]; at 0 (power) {c0:.3f} (pooled SE {q.loc['W0', 'eq_mean_se']:.3f})"
                 f"{'  cell > 0.08' if max(a, b) > 0.08 else ''}")
    g5 = bool(cells) and float(np.mean(cells)) <= 0.06 and max(cells) <= 0.08
    L.append("  post-hoc diagnostic (amendment 2, not a gate): sample-size-weighted pooling, rate at +delta / -delta (mean b at +delta): " +
             "; ".join(f"{tk} {Q[(Q.template == tk) & (Q.world == 'EQ_+')].eq_supported_nw.iloc[0]:.4f} / "
                       f"{Q[(Q.template == tk) & (Q.world == 'EQ_-')].eq_supported_nw.iloc[0]:.4f} "
                       f"({Q[(Q.template == tk) & (Q.world == 'EQ_+')].eq_mean_b_nw.iloc[0]:.3f})"
                       for tk in TEMPLATES if not Q[(Q.template == tk) & (Q.world == 'EQ_+')].empty))
    L.append(f"  G5 (D8: mean over {len(cells)} cells <= 0.06 and every cell <= 0.08): mean {np.mean(cells):.4f}, "
             f"max {max(cells):.4f} -> {'PASS' if g5 else 'FAIL'}")
    L.append("")
    L.append(f"runtime {time.time() - t0:.0f} s")
    name = f"WP5_gates{SUF}.txt"
    (OUT / name).write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ================================================================================================ G5 re-run (Amendment 3)
SEED_G5 = 20261122            # NEW base seed (Amendment 3): the 34087024 draws were used to choose the D18 fix
for _a in sys.argv:           # Amendment 4: --seed-base=20261123 for the binary-template re-run (D19)
    if _a.startswith("--seed-base="):
        SEED_G5 = int(_a.split("=", 1)[1])
BINARY_ONLY = "--binary-only" in sys.argv
G5_DRAWS = 2000


def run_chunk_g5(args):
    tk, ch = args
    ch_ = Chunk(tk, ch)
    rng = np.random.default_rng([SEED_G5, zlib.crc32(f"G5|{tk}|{ch}".encode())])
    n = ch_.n
    nconf = int(round(n * RATIO.get(ch_.cohort, 0.66)))
    k = 30 if SMOKE else G5_DRAWS
    res, vmax = {}, 0.0
    dl = pc.CONFIG["eq_margin_logor"] if ch_.binary else pc.CONFIG["eq_margin_sd"]
    if ch_.binary:
        gen = {s: (lambda c=s * dl: (rng.random(n) < 1 / (1 + np.exp(-(ch_.lin + c * ch_.xz * ch_.mz)))).astype(float))
               for s in (1, -1, 0)}
    else:
        cs = {s: (eq_c(ch_, s * dl) if s else 0.0) for s in (1, -1, 0)}
        gen = {s: (lambda c=cs[s]: ch_.mu + rng.permutation(ch_.res) + c * ch_.xz * ch_.mz) for s in (1, -1, 0)}
    for world, s, conf in (("EQ_+", 1, False), ("EQ_-", -1, False), ("EQ_0_D", 0, False), ("EQ_0_conf", 0, True)):
        rows = []
        for i in range(k):
            ys = gen[s]()
            sel = rng.choice(n, nconf, replace=False) if conf else None
            r = ch_.draw(ys, sel)
            rows.append(dict(ok=r["ok"], b=r.get("eq_b"), se=r.get("eq_se"), n=r["n"], logit=ch_.binary,
                             converged=r.get("eq_conv", True), chunk=ch))
            if world == "EQ_+" and i < N_VERIFY and r["ok"]:
                g2 = ch_.g.copy()
                g2.loc[ch_.idx, ch_.S["r2"]["y"]] = ys
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    e = pc.execute(ch_.S["eq"], g2, cov=COV)
                vmax = max(vmax, abs(abs(e["b"]) - abs(r["eq_b"])), abs(e["se"] - r["eq_se"]))
        res[world] = rows
    return dict(template=tk, chunk=ch, n=n, n_conf=nconf, verify=vmax, binary=ch_.binary), res


def main_g5(workers):
    t0 = time.time()
    L = [f"registry sha256 ok: {cm.check_registry()[:16]}"]
    df = load()
    L.append(f"G5 RE-RUN OF RECORD (Amendment 3, D18 pooling)  D tables: {SRC} ({len(df)} people){'  [SMOKE RUN]' if SMOKE else ''}")
    L.append(f"variance of OLS readings: {COV} ({'primary, D1' if COV == 'HC3' else 'SENSITIVITY run'}); seed base {SEED_G5}; "
             f"draws per world per chunk {30 if SMOKE else G5_DRAWS}")
    jobs = []
    for tk in TEMPLATES:
        if not compiles(tk):
            continue
        S = specs(tk)
        if BINARY_ONLY and S["r2"]["y_mode"] != "binary":
            continue
        lab = pc.chunk(S["r2"], df)
        for ch, g in df.groupby(lab):
            if pc.sample(S["r2"], g)["eligible"]:
                jobs.append((tk, ch))
    if SMOKE:
        jobs = [next(j for j in jobs if j[0] == tk) for tk in TEMPLATES if any(j[0] == tk for j in jobs)]
    if BINARY_ONLY:
        L.append("BINARY-OUTCOME TEMPLATES ONLY (Amendment 4, D19)")
    L.append(f"eligible (template, chunk) pairs: {len(jobs)}  " + ", ".join(f"{tk} {sum(j[0] == tk for j in jobs)}"
                                                                          for tk in TEMPLATES if any(j[0] == tk for j in jobs)))
    for tk, why in SKIPPED.items():
        L.append(f"  SKIPPED template {tk}: {why}")
    with Pool(workers) as pool_:
        out = pool_.map(run_chunk_g5, jobs, chunksize=1)
    L.append(f"max |fast - executor| (|b| and se of the standardised interaction, first {N_VERIFY} draws at +delta per chunk): "
             f"{max(m['verify'] for m, _ in out):.2e}")
    rows = []
    for tk in TEMPLATES:
        T = [(m, r) for m, r in out if m["template"] == tk]
        if not T:
            continue
        binary = T[0][0]["binary"]
        dl = pc.CONFIG["eq_margin_logor"] if binary else pc.CONFIG["eq_margin_sd"]
        z = stats.norm.isf(pc.CONFIG["eq_alpha"])
        for w in ("EQ_+", "EQ_-", "EQ_0_D", "EQ_0_conf"):
            K = min(len(r[w]) for _, r in T)
            d = dict(template=tk, world=w, chunks=len(T), draws=K)
            for wt in ("n", "iv"):
                sup, bs, ses, nex = [], [], [], []
                for i in range(K):
                    pr = pc.pool([r[w][i] for _, r in T if r[w][i]["ok"]], weights=wt)   # exactly p4_core.pool (D18, D19)
                    nex.append(pr.get("n_excluded", 0))
                    if pr["b"] is None:
                        sup.append(False)
                        continue
                    sup.append(-dl < pr["lo90"] and pr["hi90"] < dl)
                    bs.append(pr["b"])
                    ses.append(pr["se"])
                d[f"supported_{wt}"] = float(np.mean(sup))
                d[f"excl_mean_{wt}"] = float(np.mean(nex))
                d[f"excl_anydraw_{wt}"] = float(np.mean(np.array(nex) > 0))
                d[f"excl_max_{wt}"] = int(np.max(nex)) if nex else 0
                d[f"mean_b_{wt}"] = float(np.mean(bs)) if bs else np.nan
                d[f"mean_se_{wt}"] = float(np.mean(ses)) if ses else np.nan
            _ = z
            rows.append(d)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"WP5_G5_rerun{('_D19_seed' + str(SEED_G5)) if BINARY_ONLY else ''}{SUF}.csv", index=False)
    L.append("")
    L.append("G5 (D18 pooling = sample-size weights; gate on these). Rate of 'no modification supported' (90% CI within "
             "+-delta) | recovered planted size (mean pooled b) | old inverse-variance weights on the same draws")
    cells = []
    for tk in TEMPLATES:
        q = R[R.template == tk].set_index("world")
        if q.empty:
            continue
        a, b = q.loc["EQ_+", "supported_n"], q.loc["EQ_-", "supported_n"]
        cells += [a, b]
        L.append(f"  {tk}: +delta {a:.4f}  -delta {b:.4f}  | b at +delta {q.loc['EQ_+', 'mean_b_n']:.3f}, at -delta "
                 f"{q.loc['EQ_-', 'mean_b_n']:.3f}  | old weights {q.loc['EQ_+', 'supported_iv']:.4f} / {q.loc['EQ_-', 'supported_iv']:.4f}"
                 f" (b {q.loc['EQ_+', 'mean_b_iv']:.3f}){'   cell > 0.08' if max(a, b) > 0.08 else ''}")
    g5 = bool(cells) and float(np.mean(cells)) <= 0.06 and max(cells) <= 0.08
    L.append(f"  G5 (mean over {len(cells)} cells <= 0.06 and every cell <= 0.08): mean {np.mean(cells):.4f}, max {max(cells):.4f}"
             f" -> {'PASS' if g5 else 'FAIL'}")
    L.append("")
    L.append("Equivalence power at b = 0 ('no modification supported' when no interaction exists), D18 weights vs old "
             "inverse-variance weights; mean pooled SE")
    for tk in TEMPLATES:
        q = R[R.template == tk].set_index("world")
        if q.empty:
            continue
        L.append(f"  {tk}: D size {q.loc['EQ_0_D', 'supported_n']:.3f} (old {q.loc['EQ_0_D', 'supported_iv']:.3f}; SE "
                 f"{q.loc['EQ_0_D', 'mean_se_n']:.3f} vs {q.loc['EQ_0_D', 'mean_se_iv']:.3f})   confirmation size "
                 f"{q.loc['EQ_0_conf', 'supported_n']:.3f} (old {q.loc['EQ_0_conf', 'supported_iv']:.3f}; SE "
                 f"{q.loc['EQ_0_conf', 'mean_se_n']:.3f} vs {q.loc['EQ_0_conf', 'mean_se_iv']:.3f})")
    if R.template.isin([tk for tk in TEMPLATES if TEMPLATES[tk]["outcome"] == "progression"]).any():
        L.append("")
        L.append("D19 exclusions (binary templates): chunks left out of the pooling per draw - mean, share of draws with >= 1, max")
        for tk in TEMPLATES:
            q = R[R.template == tk].set_index("world")
            if q.empty or "excl_mean_n" not in q or TEMPLATES[tk]["outcome"] != "progression":
                continue
            for w in ("EQ_+", "EQ_-", "EQ_0_D", "EQ_0_conf"):
                L.append(f"  {tk} {w:9s}: mean {q.loc[w, 'excl_mean_n']:.3f}, draws with >= 1 {q.loc[w, 'excl_anydraw_n']:.3f},"
                         f" max {int(q.loc[w, 'excl_max_n'])} of {int(q.loc[w, 'chunks'])} chunks")
    L.append("")
    L.append(f"runtime {time.time() - t0:.0f} s")
    tag = (f"_D19_seed{SEED_G5}" if BINARY_ONLY else "")
    (OUT / f"WP5_G5_rerun{tag}{SUF}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--g5only" in sys.argv:
        main_g5(int(next((a for a in sys.argv[1:] if a.isdigit()), 8)))
    else:
        main()
