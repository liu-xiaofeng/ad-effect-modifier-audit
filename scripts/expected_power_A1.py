#!/usr/bin/env python3
"""ADDENDUM A1 VERSION (post-freeze, pre-unsealing; provenance/addendum_A1_post_freeze.txt, A1.1). Identical to the frozen
scripts/expected_power.py except: every chunk whose design matrix (intercept, X, M, X x M, adjustment terms) has maximum
leverage >= LEV_ROUTE (0.99) evaluates EVERY planted draw with the executor (p4_core.execute) instead of the fast path,
so P_i keeps the executor's semantics where HC3 is numerically unstable (leverage from the design only, never Y). A log
reading whose dropped-row subset design reaches that leverage is routed the same way, draw by draw. Routed chunks and
routed draws are counted in the result ('routed_chunks', 'routed_log_draws').

D7 (decisions_design_20261121): claim-specific expected replication probability, by planted truth in the claim's
OWN data (its eligible chunks outside its source cohorts, the same readings, the same e-value rule).

For one compiled claim (p4_core.compile_claim) and rows df:
  R2  (modification): every eligible chunk of every (X, Y) option keeps its real X, M and fitted main-effects model
      Y ~ 1 + z(X) + M (z(M) for a continuous M); Y* = fitted + permuted residuals + c h1 z(X) M, with c solved per
      chunk so that the STANDARDISED interaction (coefficient of z(X) x M on z(Y*), the D5 / D6 scale) equals the size.
  ME  (paired main effect): on the same rows, Y* = mean + permuted (Y - mean) + c s z(X) (intercept-only base: the
      real X effect, and any X -> Y path through M, is removed), c solved so that the standardised slope equals the size.
  Sizes: 0.1 / 0.2 / 0.3 SD, and 50% / 100% of the claim's own pooled standardised ME estimate in the same data.
  Binary Y: the same on the logit scale (Bernoulli draws); SD sizes converted to log-OR by x pi / sqrt(3) (Chinn 2000);
  relative sizes use the pooled ME log-OR.
  Per draw, each option's reading e-value = product over chunks of the mixture-LR chunk e-values (HC3 OLS, as p4_core);
  the log-scale reading of the same planted Y* is included where the claim has it; claim e = min over options.
  Replication = claim e >= threshold.

e-BH DEPTH APPROXIMATION. In the real analysis a claim is an e-BH discovery iff e >= m / (q k*), with k* the final
number of discoveries. Here the threshold is t = m / (q R), where m = testable claims in the family and R = number of
e-BH discoveries observed in that family (R >= 1). The other claims' e-values are held at their observed values. The
approximation is exact when this claim's own status does not change k*; otherwise it is off by one discovery.
Before the confirmation data exist, planning thresholds (t = 10, 100) are reported instead.

Options are simulated independently of each other (different outcome columns share people in reality), so the min
over options is slightly pessimistic for multi-option claims. An ordered outcome (diagnosis 0 / 1 / 2) is planted on its
coded scale (linear approximation). Only aggregates are returned or printed.
usage (smoke, D only): expected_power.py --smoke [draws]  |  expected_power.py --smoke-rstar [--workers=16]
D21 (Fig 3 primary endpoint): r grid 0.25 / 0.5 / 0.75 / 1.0 / 1.5 x own ME; solve_rstar(); bootstrap_rstar()
(cluster bootstrap over papers; P_i(r) not re-simulated).
"""
import json
import math
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "engine"))
import p4_core as pc  # noqa: E402

ev = pc.ev
SD_SIZES = (0.1, 0.2, 0.3)
REL_SIZES = (0.25, 0.5, 0.75, 1.0, 1.5)     # D21 r grid (multiples of the claim's own ME)
R_GRID = REL_SIZES
LOGOR_PER_SD = math.pi / math.sqrt(3)
SEED = 20261121
LEV_ROUTE = 0.99            # A1.1


def max_leverage(X):
    """maximum leverage diag(X pinv(X) pinv(X)' X') of a design (as statsmodels' HC3); depends on the design only."""
    X = np.asarray(X, float)
    P = np.linalg.pinv(X, rcond=1e-15)
    return float(np.max(np.einsum("ij,jk,ik->i", X, P @ P.T, X))) if X.size else 0.0


def _z(v):
    return (v - v.mean()) / v.std(ddof=1)


def _groups(rec, fam):
    """(X, Y) option -> {'raw': spec, 'log': spec|None}"""
    g = {}
    for sp in rec["readings"].get(fam, []):
        k = json.dumps([sp["x"], sp["y"]], default=list)
        g.setdefault(k, {"raw": None, "log": None})[sp["scale"]] = sp
    return {k: v for k, v in g.items() if v["raw"] is not None}


def _adj_matrix(t, adjust, rows=None):
    """adjustment design columns as p4_core.design: numeric z-scored, categorical -> dummies (drop first); constant
    columns dropped (the executor drops them too). Column space, hence every p-value, equals the executor's."""
    cols = []
    tt = t if rows is None else t.iloc[np.flatnonzero(rows)]
    for a in adjust:
        v = tt[f"adj_{a}"]
        if a in pc.tc.CATEGORICAL:
            lv = sorted(v.dropna().unique())
            for L in lv[1:]:
                d = (v == L).to_numpy(float)
                if d.std() > 0:
                    cols.append(d)
        else:
            x = v.to_numpy(float)
            if x.std() > 0:
                cols.append((x - x.mean()) / x.std(ddof=1))
    n = len(tt)
    return np.column_stack(cols) if cols else np.zeros((n, 0))


class ChunkData:
    """One eligible chunk of one (X, Y) option: the executor's analysis table (pc.table: same rows, same M, same
    adjustment columns), the fitted base model of the planted world, and fast per-draw p-values (verified against
    p4_core.execute). Run-of-record repair after the D rehearsal (2026-11-21, Note 6 of the WP5 record):
    M taken from the table (median split over the chunk rows, as the executor); adjustment covariates supported;
    a log reading whose planted Y* drops rows is held to evaluate()'s eligibility rule (n >= 30, >= 10 per group),
    otherwise the chunk leaves that reading's product, as in evaluate()."""

    def __init__(self, sp, g, fam):
        t = pc.table(sp, g)
        self.idx, self.g, self.sp, self.t = t.index, g, sp, t
        self.x = t["x0"].to_numpy(float)
        self.y = t["y"].to_numpy(float)
        mod = sp.get("mod") or sp.get("frame")
        if "m" in t:                                        # R2: M exactly as the executor's table
            self.m = t["m"].to_numpy(float)
        else:                                               # ME: M only defines the rows; not in the model
            m, keep = pc._mod_values(mod, g.loc[t.index])
            self.m = m.to_numpy(float)
        self.cont = mod["kind"] == "continuous"
        self.binary = sp["y_mode"] == "binary"
        self.n = len(self.y)
        self.adjust = list(sp.get("adjust") or [])
        self.A = _adj_matrix(t, self.adjust)
        self.xz = _z(self.x)
        self.mz = _z(self.m) if self.cont else self.m
        self.fam = fam
        # R2 world keeps the fitted main effects of X and M (and the adjustment covariates); the ME world keeps only the
        # covariates (intercept-only without adjustment): the ME reading is the slope of X given the covariates, and an
        # M -> Y term would leak an X -> Y association through cor(X, M).
        one = np.ones((self.n, 1))
        base = np.column_stack([one, self.xz, self.mz, self.A]) if fam == "R2" else np.column_stack([one, self.A])
        if self.binary:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    f = sm.Logit(self.y, base).fit(disp=0, maxiter=200)
                    self.lin = base @ f.params
                except Exception:  # noqa: BLE001  (a rank-deficient chunk; marked not estimable below)
                    self.lin = np.zeros(self.n)
        else:
            b = np.linalg.lstsq(base, self.y, rcond=None)[0]
            self.mu = base @ b
            self.res = self.y - self.mu
        self.v = self.xz * self.mz if fam == "R2" else self.xz
        self.full_rank = pc.full_rank(self._X(self.xz, self.mz, self.A))    # Amendment 7 (evaluate drops such a chunk)
        # A1.1: design-only routing of high-leverage chunks to the executor
        self.lev_max = max_leverage(self._X(self.xz, self.mz, self.A)) if self.full_rank else float("nan")
        self.route = bool(self.full_rank and self.lev_max >= LEV_ROUTE)
        self.routed_log_draws = 0
        self._gmut = None

    def coef(self, size):
        """planted coefficient on v so that the standardised effect equals `size` (signed)."""
        if size == 0:
            return 0.0
        if self.binary:
            return size
        V0 = np.var(self.mu, ddof=1) + np.var(self.res, ddof=1)
        vs = self.v * np.sign(size)
        cov = np.cov(self.mu, vs)[0, 1]
        vv = np.var(vs, ddof=1)
        f = lambda c: c / math.sqrt(max(V0 + 2 * c * cov + c * c * vv, 1e-12)) - abs(size)  # noqa: E731
        hi = 100 * math.sqrt(V0)
        while f(hi) < 0 and hi < 1e8 * math.sqrt(V0):
            hi *= 10
        if f(hi) < 0:
            # target above the largest achievable standardised effect (sup = 1 / sd(v)): cap at 0.99 of it, counted
            self.capped = getattr(self, "capped", 0) + 1
            sup = 1 / math.sqrt(vv)
            f2 = lambda c: c / math.sqrt(max(V0 + 2 * c * cov + c * c * vv, 1e-12)) - 0.99 * sup  # noqa: E731
            hi2 = 100 * math.sqrt(V0)
            while f2(hi2) < 0:
                hi2 *= 10
            return float(optimize.brentq(f2, 0, hi2)) * np.sign(size)
        return float(optimize.brentq(f, 0, hi)) * np.sign(size)

    def draw(self, rng, c):
        if self.binary:
            return (rng.random(self.n) < 1 / (1 + np.exp(-(self.lin + c * self.v)))).astype(float)
        return self.mu + rng.permutation(self.res) + c * self.v

    def _X(self, xz, mz, A):
        one = np.ones((len(xz), 1))
        if self.fam == "R2":
            return np.column_stack([one, xz, mz, xz * mz, A])
        return np.column_stack([one, xz, A])

    def _planted_frame(self, ys):
        """the chunk's rows with the planted Y* written in (ordered outcome: a numeric copy column, as _verify)."""
        if self._gmut is None:
            self._gmut = self.g.copy()
            if self.sp["y_mode"] == "ordered":
                self._gmut["_planted_y"] = np.nan
        if self.sp["y_mode"] == "ordered":
            self._gmut.loc[self.idx, "_planted_y"] = ys
        else:
            self._gmut.loc[self.idx, self.sp["y"]] = ys
        return self._gmut

    def _specs_exec(self):
        """the executor specs of this option: raw = the chunk's spec; log = the option's log spec (prepare() attaches it).
        An ordered outcome is read from the numeric copy column, as _verify does."""
        raw, log = dict(self.sp), (dict(self.sp_log) if getattr(self, "sp_log", None) else None)
        if raw["y_mode"] == "ordered":
            raw = dict(raw, y="_planted_y", y_mode="numeric")
            log = dict(log, y="_planted_y", y_mode="numeric") if log else None
        return raw, log

    def _exec_p(self, spec, g):
        """evaluate()'s rule for one reading of one chunk: not eligible -> None; fit fails -> None (the chunk leaves
        that reading's product)."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if not pc.sample(spec, g)["eligible"]:
                    return None
                return pc.execute(spec, g)
        except Exception:  # noqa: BLE001
            return None

    def _pvals_exec(self, ys, haslog):
        """A1.1: every reading of this draw by the executor on the chunk's rows with Y* written in (evaluate()'s
        eligibility and failure rules, for the raw and the log reading alike)."""
        g = self._planted_frame(ys)
        raw, log = self._specs_exec()
        self.n_log = self.n
        r = self._exec_p(raw, g)
        if r is None:
            return None, None, None
        plog = None
        if haslog and log is not None:
            rl = self._exec_p(log, g)
            plog, self.n_log = (rl["p"], rl["n"]) if rl else (None, self.n)
            self.log_status = "routed" if rl else "routed_ineligible_or_failed"
        b = r["b"] if self.binary else r["b"] / np.std(ys, ddof=1)
        return r["p"], plog, b

    def pvals(self, ys, orient, haslog):
        """one-sided p of the reading on raw and (if present) log scale; HC3 OLS / logistic as p4_core.
        plog None = the log reading is not estimable / not eligible on this draw (the chunk leaves its product).
        A1.1: a high-leverage chunk is evaluated by the executor."""
        X = self._X(self.xz, self.mz, self.A)
        col = 3 if self.fam == "R2" else 1
        self.log_status = None
        if not self.full_rank:
            return None, None, None                 # not estimable: the chunk leaves the product (as evaluate)
        if self.route:
            return self._pvals_exec(ys, haslog)
        if self.binary:
            if min((ys == 1).sum(), (ys == 0).sum()) < pc.CLASS_MIN:
                return None, None, None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    f = sm.Logit(ys, X).fit(disp=0, maxiter=200)
                    z = f.params[col] / f.bse[col] * orient
                    p = float(pc.stats.norm.sf(z))
                except Exception:  # noqa: BLE001
                    p = 1.0
            return p, None, float(f.params[col]) if p < 1 else None
        p, b, se = pc.fast_ols(X, ys, col, orient)
        plog = None
        self.n_log = self.n
        if haslog:
            if (ys > 0).all():
                plog = pc.fast_ols(X, np.log(ys), col, orient)[0]
                self.log_status = "all_rows"
            else:                                  # as evaluate(): drop Y* <= 0; eligibility; re-standardise
                k = ys > 0
                self.n_log = int(k.sum())
                xk, mk = self.x[k], self.m[k]
                grp_ok = self.fam != "R2" or self.cont or (min((mk == 1).sum(), (mk == 0).sum()) >= pc.CLASS_MIN)
                if self.n_log < pc.N_MIN or len(np.unique(xk)) < 2 or not grp_ok:
                    plog, self.log_status = None, "ineligible"
                else:
                    xz = _z(xk)
                    mz = _z(mk) if self.cont else mk
                    Ak = _adj_matrix(self.t, self.adjust, rows=k)
                    Xk = self._X(xz, mz, Ak)
                    if pc.full_rank(Xk) and max_leverage(Xk) >= LEV_ROUTE:        # A1.1, draw-level routing
                        self.routed_log_draws += 1
                        rl = self._exec_p(self._specs_exec()[1], self._planted_frame(ys))
                        plog, self.n_log = (rl["p"], rl["n"]) if rl else (None, self.n_log)
                        self.log_status = "dropped_rows_routed"
                    elif pc.full_rank(Xk):
                        plog = pc.fast_ols(Xk, np.log(ys[k]), col, orient)[0]
                        self.log_status = "dropped_rows"
                    else:
                        plog, self.log_status = None, "rank_deficient"
        return p, plog, b / np.std(ys, ddof=1)


def prepare(rec, df, exclude_cohorts, fam):
    d = df[~df["cohort"].isin(set(exclude_cohorts))]
    out = []
    for key, gs in _groups(rec, fam).items():
        sp = gs["raw"]
        lab = pc.chunk(sp, d)
        chunks = [ChunkData(sp, g, fam) for ch, g in d.groupby(lab) if pc.sample(sp, g)["eligible"]]
        for C in chunks:
            C.sp_log = gs["log"]                    # A1.1: the routed path executes the option's own log spec
        if chunks:
            out.append(dict(key=key, raw=sp, log=gs["log"], chunks=chunks))
    return out


def own_me(rec, df, exclude_cohorts):
    """pooled standardised ME estimate of the claim (first (X, Y) option, raw scale), same rows and variance."""
    gs = _groups(rec, "ME")
    if not gs:
        return None
    sp = pc.std_spec(next(iter(gs.values()))["raw"])
    d = df[~df["cohort"].isin(set(exclude_cohorts))]
    rows = []
    for ch, g in d.groupby(pc.chunk(sp, d)):
        if pc.sample(sp, g)["eligible"]:
            try:
                rows.append(pc.execute(sp, g))
            except Exception:  # noqa: BLE001
                pass
    return pc.pool(rows, weights="iv")["b"]          # D7 reference size: unchanged by D18 (inverse-variance)


def rlabel(r):
    return f"{int(round(r * 100))}%ME"


def expected_power(rec, df, exclude_cohorts=(), fams=("R2", "ME"), n_draws=200, thresholds=(10.0, 100.0), seed=SEED,
                   n_verify=3, size_sets=("null", "sd", "rel")):
    """-> {fam: {size label: {'p': {threshold: P(claim e >= t)}, 'mean_b_std': planted estimate, ...}}, 'me_std': ...}
    size_sets: 'null' (0), 'sd' (0.1 / 0.2 / 0.3 SD), 'rel' (D21 r grid x own ME; labels rlabel(r))."""
    me = own_me(rec, df, exclude_cohorts)
    res = {"me_std": me, "verify_max_dp": 0.0, "routed_chunks": 0, "routed_log_draws": 0, "max_leverage": 0.0}
    for fam in fams:
        groups = prepare(rec, df, exclude_cohorts, fam)
        if not groups:
            res[fam] = None
            continue
        binary = groups[0]["raw"]["y_mode"] == "binary"
        res["routed_chunks"] += sum(1 for G in groups for C in G["chunks"] if C.route)            # A1.1 (structural)
        res["max_leverage"] = max([res["max_leverage"]] + [C.lev_max for G in groups for C in G["chunks"] if C.full_rank])
        sizes = [("null", 0.0)] if "null" in size_sets else []
        if "sd" in size_sets:
            sizes += [(f"{s}SD", s * (LOGOR_PER_SD if binary else 1.0)) for s in SD_SIZES]
        if me is not None and "rel" in size_sets:
            sizes += [(rlabel(r), r * abs(me)) for r in REL_SIZES]
        res[fam] = {}
        for label, size in sizes:
            rng = np.random.default_rng([seed, zlib.crc32(f"{fam}|{label}|{rec.get('id', '')}".encode())])
            for G in groups:
                for C in G["chunks"]:
                    C.capped = 0
            E = np.ones((len(groups), n_draws))
            bstd = []
            for gi, G in enumerate(groups):
                orient_g = G["raw"]["h1"] if fam == "R2" else G["raw"]["s"]
                elog = np.ones(n_draws)
                eraw = np.ones(n_draws)
                for C in G["chunks"]:
                    c = C.coef(size * orient_g)
                    for i in range(n_draws):
                        ys = C.draw(rng, c)
                        p, plog, b = C.pvals(ys, orient_g, G["log"] is not None)
                        if p is None:
                            continue                       # ineligible draw: chunk drops out of the product
                        eraw[i] *= ev.e_mixlr(p, C.n)
                        if plog is not None:
                            elog[i] *= ev.e_mixlr(plog, C.n_log)
                        if gi == 0 and b is not None:
                            bstd.append(b * orient_g)
                        if label in ("0.3SD", rlabel(1.0)) and i < n_verify:
                            res["verify_max_dp"] = max(res["verify_max_dp"], _verify(C, G, ys, p, plog))
                E[gi] = np.minimum(eraw, elog) if G["log"] is not None else eraw
            claim_e = E.min(axis=0)
            res["routed_log_draws"] += sum(C.routed_log_draws for G in groups for C in G["chunks"])
            for G in groups:
                for C in G["chunks"]:
                    C.routed_log_draws = 0
            res[fam][label] = dict(size=size, p={t: float((claim_e >= t).mean()) for t in thresholds},
                                   p_primary={t: float((E[0] >= t).mean()) for t in thresholds},   # first (X, Y) option only (D24f sensitivity)
                                   capped_chunks=sum(getattr(C, "capped", 0) for G in groups for C in G["chunks"]),
                                   mean_b_std=(float(np.mean(bstd)) if bstd else None), draws=n_draws,
                                   options=len(groups), chunks=sum(len(G["chunks"]) for G in groups))
    return res


def _verify(C, G, ys, p, plog):
    """|p_fast - p4_core.execute| on the same planted Y*. An ordered outcome (diagnosis codes 0 / 1 / 2) is written to a
    numeric copy column and verified with y_mode 'numeric' (the executor fits OLS on the same codes)."""
    g2 = C.g.copy()
    raw, log = G["raw"], G["log"]
    if raw["y_mode"] == "ordered":
        g2["_planted_y"] = np.nan
        g2.loc[C.idx, "_planted_y"] = ys
        raw = dict(raw, y="_planted_y", y_mode="numeric")
    else:
        g2.loc[C.idx, C.sp["y"]] = ys
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = abs(pc.execute(raw, g2)["p"] - p)
        if plog is not None and log is not None:
            d = max(d, abs(pc.execute(log, g2)["p"] - plog))
    return d


# ================================================================================================ D21: implied r*
def p_curve(res, threshold, fam="R2", grid=R_GRID):
    """P_i(r) on the r grid from an expected_power() result (None if the claim has no own ME / no eligible chunk)."""
    if not res.get(fam) or res.get("me_std") is None:
        return None
    return np.array([res[fam][rlabel(r)]["p"][threshold] for r in grid], float)


def solve_rstar(P_matrix, O_vector, grid=R_GRID):
    """D21 E1: r* solving sum_i P_i(r) = sum_i O_i, with P linear between grid points (so the sum is too).
    Returns dict(rstar, bound, S, O, non_monotone):
      bound '<0.25' if sum O < S(0.25) (r* below the grid), '>1.5' if sum O > S(1.5); rstar None in both cases.
    S(r) should be non-decreasing; with Monte Carlo noise it may dip. The FIRST crossing is taken, and non_monotone
    reports the dip."""
    P = np.atleast_2d(np.asarray(P_matrix, float))
    O = float(np.sum(O_vector))
    g = np.asarray(grid, float)
    S = P.sum(axis=0)
    nm = bool(np.any(np.diff(S) < 0))
    out = dict(S=S.tolist(), O=O, non_monotone=nm, rstar=None, bound=None)
    if O < S[0]:
        out["bound"] = f"<{g[0]:g}"
        return out
    if O > S[-1]:
        out["bound"] = f">{g[-1]:g}"
        return out
    for k in range(len(g) - 1):
        lo, hi = S[k], S[k + 1]
        if min(lo, hi) <= O <= max(lo, hi):
            out["rstar"] = float(g[k] if hi == lo else g[k] + (O - lo) / (hi - lo) * (g[k + 1] - g[k]))
            return out
    out["rstar"] = float(g[-1])                     # O == S[-1] exactly
    return out


def _rnum(sol, grid=R_GRID):
    """r* as a number for percentile CIs: below-grid -> -inf, above-grid -> +inf."""
    if sol["rstar"] is not None:
        return sol["rstar"]
    return -np.inf if sol["bound"].startswith("<") else np.inf


def _q(v, q, method):
    """percentile without interpolation, ignoring NaN (undefined resamples); +-inf kept as bounds beyond the grid."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return float(np.quantile(v, q, method=method)) if v.size else float("nan")


def bootstrap_rstar(P_matrix, O_vector, papers, B=2000, seed=20261121, grid=R_GRID, groups=None):
    """D21: cluster bootstrap over papers. Papers are resampled with replacement and every claim of a drawn paper
    enters, with multiplicity. r* is re-solved in each resample; P_i(r) are NOT re-simulated.
    groups (optional; D21 E2): label per claim; returns r* per group and the difference (first - second label).
    -> dict(point, ci95 (values can be +-inf = beyond the grid), share_below, share_above, [groups])"""
    P = np.asarray(P_matrix, float)
    O = np.asarray(O_vector, float)
    papers = np.asarray(papers)
    up = np.unique(papers)
    idx = {u: np.flatnonzero(papers == u) for u in up}
    rng = np.random.default_rng(seed)
    point = solve_rstar(P, O, grid)
    vals = []
    gl = None if groups is None else list(dict.fromkeys(groups))
    gvals = {k: [] for k in (gl or [])}
    diffs = []
    groups = None if groups is None else np.asarray(groups)
    for _ in range(B):
        take = np.concatenate([idx[u] for u in rng.choice(up, len(up), replace=True)])
        vals.append(_rnum(solve_rstar(P[take], O[take], grid)))
        if groups is not None:
            gv = {}
            for k in gl:
                tk = take[groups[take] == k]
                gv[k] = _rnum(solve_rstar(P[tk], O[tk], grid)) if len(tk) else np.nan
                gvals[k].append(gv[k])
            if len(gl) == 2:
                a, b = gv[gl[0]], gv[gl[1]]
                diffs.append(a - b if np.isfinite(a) and np.isfinite(b) else np.nan)
    v = np.array(vals)
    # order-statistic percentiles (no interpolation): resamples beyond the grid are +-inf, and interpolating between two
    # infinities gives NaN (D rehearsal, Note 8)
    out = dict(point=point, ci95=[_q(v, 0.025, "lower"), _q(v, 0.975, "higher")],
               share_below=float(np.mean(v == -np.inf)), share_above=float(np.mean(v == np.inf)), B=B)
    if groups is not None:
        out["groups"] = {}
        for k in gl:
            gv = np.array(gvals[k], float)
            out["groups"][k] = dict(point=solve_rstar(P[groups == k], O[groups == k], grid),
                                    ci95=[_q(gv, 0.025, "lower"), _q(gv, 0.975, "higher")])
        if len(gl) == 2:
            d = np.array(diffs, float)
            out["difference"] = dict(labels=gl, ci95=[_q(d, 0.025, "lower"), _q(d, 0.975, "higher")],
                                     share_undefined=float(np.mean(~np.isfinite(d))))
    return out


def plant_dataset(rec, df, r, me, rng, exclude_cohorts=()):
    """A copy of df in which claim rec's outcome (first (X, Y) option) is replaced, in every eligible non-source chunk,
    by a draw from the R2 world with standardised interaction r x |me| in the claimed direction (the D7 generator).
    Used only for the D-only smoke test of the r* pipeline (observed O_i comes from p4_core.evaluate on this copy)."""
    groups = prepare(rec, df, exclude_cohorts, "R2")
    G = groups[0]
    orient = G["raw"]["h1"]
    out = df.copy()
    for C in G["chunks"]:
        ys = C.draw(rng, C.coef(r * abs(me) * orient))
        out.loc[C.idx, G["raw"]["y"]] = ys
    return out


def _rstar_template(args):
    """one D template: P_i(r) on the grid (expected_power, fast path) and `reps` observed O from planted copies
    evaluated by p4_core.evaluate (the executor) - the end-to-end check of D21."""
    tk, r_true, reps, draws, threshold = args
    import os
    os.environ.setdefault("P4_D_SOURCE", "04")
    sys.path.insert(0, str(MAIN / "scripts"))
    import p4_gates as G_
    df = G_.load()
    rec = pc.compile_claim(G_.TEMPLATES[tk], list(df.columns))
    if rec["status"] != "ok":
        return tk, None
    rec["id"] = tk
    keep = G_.FIXED_ROI.get(G_.TEMPLATES[tk]["outcome"])
    for fam in ("R2", "ME"):
        rec["readings"][fam] = [x for x in rec["readings"][fam] if keep is None or x["y"] == keep]
    y0 = rec["readings"]["R2"][0]["y"]
    rec["readings"]["R2"] = [x for x in rec["readings"]["R2"] if x["y"] == y0]
    res = expected_power(rec, df, fams=("R2",), n_draws=draws, thresholds=(threshold,), size_sets=("rel",))
    P = p_curve(res, threshold)
    if P is None:
        return tk, None
    rng = np.random.default_rng([SEED, 21, zlib.crc32(tk.encode())])
    O = []
    for _ in range(reps):
        dp = plant_dataset(rec, df, r_true, res["me_std"], rng)
        e = pc.evaluate(rec, dp, families=("R2",))["R2"]["e"]
        O.append(1.0 if (e is not None and e >= threshold) else 0.0)
    return tk, dict(P=P.tolist(), O=O, me=res["me_std"], verify=res["verify_max_dp"])


def smoke_rstar(r_true=0.5, reps=20, draws=200, threshold=10.0, workers=8):
    """D21 smoke on D ONLY: every D template is a pseudo-claim; r = r_true is planted into the D data `reps` times; each
    planted copy is evaluated by the executor (O); P_i(r) come from the fast path; r* is solved and bootstrapped with
    the template as the 'paper'. Only aggregates are printed."""
    from multiprocessing import Pool as _Pool
    sys.path.insert(0, str(MAIN / "scripts"))
    import p4_gates as G_
    tks = list(G_.TEMPLATES)
    with _Pool(workers) as pool_:
        out = dict(pool_.map(_rstar_template, [(tk, r_true, reps, draws, threshold) for tk in tks], chunksize=1))
    Ps, Os, papers = [], [], []
    lines = [f"D21 r* smoke on D only (04 D tables; no confirmation data): planted r = {r_true}, {reps} planted copies per "
             f"template, P_i(r) from {draws} fast-path draws, claim-level threshold e >= {threshold:g}"]
    for tk in tks:
        v = out.get(tk)
        if v is None:
            lines.append(f"  {tk}: not usable (no compile / no own ME)")
            continue
        lines.append(f"  {tk}: own ME {v['me']:+.3f}  P(r) " + " ".join(f"{x:.2f}" for x in v["P"]) +
                     f"  | observed {int(sum(v['O']))}/{reps}  | expected at r_true {np.interp(r_true, R_GRID, v['P']) * reps:.1f}"
                     f"  | verify {v['verify']:.1e}")
        for o in v["O"]:
            Ps.append(v["P"])
            Os.append(o)
            papers.append(tk)
    bs = bootstrap_rstar(np.array(Ps), np.array(Os), papers, B=2000)
    pt = bs["point"]
    lines.append(f"r* = {pt['rstar'] if pt['rstar'] is not None else pt['bound']}  (sum O {pt['O']:.0f}; S(r) on grid "
                 + " ".join(f"{x:.1f}" for x in pt["S"]) + f"; non-monotone {pt['non_monotone']})")
    lines.append(f"cluster bootstrap over templates (B 2000): 95% CI {bs['ci95'][0]:.3f} - {bs['ci95'][1]:.3f}; "
                 f"share below grid {bs['share_below']:.3f}, above grid {bs['share_above']:.3f}")
    txt = "\n".join(lines)
    (MAIN / "results" / f"WP5_rstar_smoke_D_r{r_true:g}_reps{reps}_draws{draws}.txt").write_text(txt + "\n")
    print(txt)


def smoke(draws=200):
    """3 templates (p4_gates A, D, E) on the reference D tables (read-only), ADNI treated as the source cohort."""
    sys.path.insert(0, str(MAIN / "scripts"))
    import os
    os.environ.setdefault("P4_D_SOURCE", "03")
    import p4_gates as G
    df = G.load()
    print(f"D tables: {G.SRC} ({len(df)} people); source cohort excluded: ADNI; draws {draws}; thresholds e>=10 / e>=100")
    for tk in ("A", "D", "E"):
        rec = pc.compile_claim(G.TEMPLATES[tk], list(df.columns))
        rec["id"] = tk
        # one outcome column per template, as in the gates
        for fam in ("R2", "ME"):
            rec["readings"][fam] = [s for s in rec["readings"][fam]
                                    if s["y"] == G.FIXED_ROI.get(G.TEMPLATES[tk]["outcome"], s["y"])]
        r = expected_power(rec, df, exclude_cohorts=("ADNI",), n_draws=draws)
        print(f"template {tk}: own pooled standardised ME {r['me_std']:.3f}; verify max |dp| {r['verify_max_dp']:.1e}")
        for fam in ("R2", "ME"):
            if not r[fam]:
                continue
            for lab, v in r[fam].items():
                mb = f"{v['mean_b_std']:.3f}" if v["mean_b_std"] is not None else "-"
                print(f"   {fam:2s} {lab:7s} size {v['size']:.3f}  P(e>=10) {v['p'][10.0]:.3f}  P(e>=100) {v['p'][100.0]:.3f}"
                      f"  mean planted estimate {mb}  chunks {v['chunks']}")


if __name__ == "__main__":
    if "--smoke-rstar" in sys.argv:
        arg = lambda k, d: type(d)(next((a.split("=")[1] for a in sys.argv if a.startswith(f"--{k}=")), d))  # noqa: E731
        smoke_rstar(r_true=arg("r", 0.5), reps=arg("reps", 20), draws=arg("draws", 200), workers=arg("workers", 8))
    elif "--smoke" in sys.argv:
        n = next((int(a) for a in sys.argv[1:] if a.isdigit()), 200)
        smoke(n)
