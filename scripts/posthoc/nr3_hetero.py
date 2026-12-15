"""POST HOC NR-3 (provenance/posthoc_NR_nature_review_20261207.txt, sha256 5ab345a0..., approved by the author and hashed
on 2026-12-07 before any NR code existed). Planned after unsealing, in answer to a review that saw the primary results.
What r* averages when modifications differ between claims; existing claim-level results only (no new test).
Data: per F-R2 claim the pooled standardized estimates of the first option of the modification (R2) and of the paired
main effect (ME, same columns), oriented by the claimed signs (h1 for R2, s for ME), with their standard errors; the row
logic of plan PH-B (scripts/posthoc/ph_fig3_highlights.py), checked claim by claim against
paper/figures/figdata_claims.build; numeric or ordered outcomes for the model; P_i(r) from SEALED_A1/power.jsonl.
Model (errors in variables): b_R2,i ~ N(r_i xi_i, se_R2,i^2), b_ME,i ~ N(xi_i, se_ME,i^2), xi_i the true main effect.
  Distribution G of r_i: (a) a point mass at 0 plus a normal component; (b) nonparametric (NPMLE) on the grid
  -1, -0.99, ..., 2. Maximum likelihood.
  Operational choices not spelled out in the plan: r_i is independent of xi_i, and the xi_i are drawn from an
  unrestricted distribution H estimated jointly with G (NPMLE on a grid of step 0.005 spanning the observed main
  effects); the likelihood of claim i is the double integral of the two normal densities over G and H. Fitted by block
  coordinate ascent (each block a convex NPMLE, or for (a) a bounded quasi-Newton maximisation over (pi0, mu, tau)
  from several starts) until the mean log likelihood gains less than 1e-10; the NPMLE blocks use a primal-dual
  interior-point method and stop at a KKT gap below 1e-7. In (a), only |mu| = 5 and tau = 5 are artificial limits.
Reported under (a) and (b): mean r_i, share |r_i| < 0.1, share r_i >= 0.5, share r_i >= 1, with 95% CIs from a
  cluster bootstrap over papers (2,000 resamples, seed 20261121; percentiles as analyze_main_A1.cluster_boot_mean),
  widened by the plan-PC design factor f: CI_B = est + f (CI - est) (results/posthoc/PC_<tag>/pc.json; shares clipped
  to [0, 1]).
Posterior-predictive check of the common-size model at the sealed r*: r_i = r* for every claim, xi_i from its
  posterior given the claim's two estimates (flat prior), 10,000 replicate literatures (seed 20261207). Statistics as
  observed: e-BH replications (sum of Bernoulli(P_i(r*)) over the claims with usable P_i; expected = sum P_i(r*), equal
  to the observed count by the definition of r*), share of modification estimates in the claimed direction, counts of
  90% CIs entirely in and entirely against the claimed direction (all claims with both estimates), and the direct
  ratio sum b_R2 / sum b_ME (numeric outcomes).
Aggregates only.
usage:
  nr3_hetero.py check                               reproduces sealed numbers; fits nothing on confirmation results
  nr3_hetero.py synth --out DIR                     planted synthetic claim-level data
  nr3_hetero.py dev --label L --claims C --f F --out DIR   full pipeline on a development (role D) rehearsal label
  nr3_hetero.py run                                 single run on the confirmation results (refuses unless the
                                                    script's SHA-256 is in the NR-3 record)"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"          # one BLAS thread per process (set before numpy loads; the bootstrap uses processes)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
sys.path.insert(0, str(MAIN / "paper/figures"))
import analyze_main_A1 as A  # noqa: E402
import figdata_claims as FC  # noqa: E402

ep = A.ep
RECORD = MAIN / "provenance/posthoc_NR_record_20261207_NR3.txt"
ANN = {"ens": ("confirm_ensemble_v1", "ensemble_v1"), "q38": ("confirm_q38_r2", "full_q38_v1.1_r2")}
PHB = {"ens": "PH_B_ensemble_v1", "q38": "PH_B_q38_r2"}
NB, SEED, SEED_PPC, NPPC = 2000, 20261121, 20261207, 10000
GR = np.round(np.linspace(-1.0, 2.0, 301), 10)            # (b) grid
DXI = 0.005                                                # step of the grid of H
BND = [(0.0, 1.0), (-5.0, 5.0), (0.0, 5.0)]                # (a): pi0, mu, tau
STARTS = [(p, m, t) for p in (0.1, 0.5, 0.9) for m in (0.1, 0.4, 1.0) for t in (0.05, 0.3)]
STARTS_BOOT = [(0.5, 0.3, 0.1), (0.2, 0.2, 0.3), (0.8, 0.8, 0.2)]
TOL_KKT, TOL_LL = 1e-7, 1e-10
FUN = ("mean", "small", "ge05", "ge1")
FUN_LAB = {"mean": "mean r_i", "small": "share |r_i| < 0.1", "ge05": "share r_i >= 0.5", "ge1": "share r_i >= 1"}
G = {}                                                     # model data, set before the workers fork


# ================================================================================================ data
def key(o):
    return json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)


def rows(label, claims):
    """per F-R2 claim: R2 (oriented by h1) and paired ME (same columns, oriented by s) of the first option, with SE and
    90% CI (plan PH-B rows)."""
    base = MAIN / "confirm" / label / "SEALED"
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "claims_results.jsonl"))}
    famR2 = json.load(open(base / "families_verdicts.json"))["families"]["F-R2"]
    recs = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / claims / "claims.jsonl")) if c.get("testable")}

    def orient(std, s):
        if std is None or std.get("b") is None:
            return None
        lo, hi = s * std["lo90"], s * std["hi90"]
        return dict(b=float(s * std["b"]), se=float(std["se"]), lo=float(min(lo, hi)), hi=float(max(lo, hi)))

    out = []
    for cid in famR2["discovered"]:
        r, c = res.get(cid), recs.get(cid)
        if not r or not r.get("ok") or c is None:
            continue
        r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
        r2s, mes = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
        if len(r2o) != len(r2s) or len(meo) != len(mes):
            continue
        o = r2o[0]
        j = next((k for k, m in enumerate(meo) if key(m) == key(o)), None)
        out.append(dict(cid=cid, paper=r["paper_id"], binary=r2s[0]["y_mode"] == "binary", r2=orient(o["std"], r2s[0]["h1"]),
                        me=orient(meo[j]["std"], mes[j]["s"]) if j is not None else None, O=bool(famR2["discovered"][cid])))
    return out


def observed(R):
    """the observed statistics of the check (all rows with both estimates; direct ratio on numeric outcomes)."""
    both = [r for r in R if r["r2"] is not None and r["me"] is not None]
    nz = [r for r in R if r["r2"] is not None and r["r2"]["b"] != 0]
    num = [r for r in both if not r["binary"]]
    return dict(n_both=len(both), n_numeric=len(num), share=sum(r["r2"]["b"] > 0 for r in nz) / len(nz), share_x=sum(r["r2"]["b"] > 0 for r in nz),
                share_n=len(nz), ci_in=sum(r["r2"]["lo"] > 0 for r in both), ci_against=sum(r["r2"]["hi"] < 0 for r in both),
                ratio=sum(r["r2"]["b"] for r in num) / sum(r["me"]["b"] for r in num),
                papers_numeric=len({r["paper"] for r in num}))


def rstar_inputs(D):
    """sealed r* (analyze_main_A1.e1) and P_i(r*) of the claims with usable P_i (P at the e-BH depth, linear in r)."""
    bs, n, miss = A.e1(D)
    rs = bs["point"]["rstar"]
    famR2 = D["fam"]["F-R2"]
    t = famR2["t_depth"]
    P, O = [], []
    for cid in famR2["discovered"]:
        pw = D["power"].get(cid)
        if not pw or not pw.get("ok") or not pw.get("usable"):
            continue
        P.append(float(np.interp(rs, ep.R_GRID, A.interp_P(pw["P"], t))))
        O.append(bool(famR2["discovered"][cid]))
    return dict(rstar=rs, ci=[float(x) for x in bs["ci95"]], claims=n, without_P=miss, P=np.array(P), O=int(sum(O)))


def checks(tag, label, claims, D):
    """reproduce the sealed numbers this part starts from (no NR-3 quantity)."""
    R = rows(label, claims)
    fc = {r["claim_id"]: r for r in FC.build(label, claims)}
    assert set(fc) == {r["cid"] for r in R}
    for r in R:
        for k in ("r2", "me"):
            a, b = r[k], fc[r["cid"]][k]
            assert (a is None) == (b is None) and (a is None or np.allclose([a["b"], a["lo"], a["hi"]], b, rtol=0, atol=1e-14)), (k,)
            if a is not None:
                assert abs((a["hi"] - a["lo"]) / (2 * a["se"]) - 1.6448536) < 1e-5     # 90% CI = b +- z se
    ob = observed(R)
    assert {r["cid"] for r in R if r["r2"] is not None and r["r2"]["b"] != 0} == \
        {r["cid"] for r in R if r["r2"] is not None and r["me"] is not None}, "share set = set of the predictive check"
    ph = json.load(open(MAIN / f"results/posthoc/{PHB[tag]}/ph_fig3.json"))
    sr = json.load(open(MAIN / "results/posthoc/SR/sr1.json"))[tag]
    assert (ob["share_x"], ob["share_n"]) == (ph["B1_r2"]["x"], ph["B1_r2"]["n"])
    assert ob["n_numeric"] == ph["B2_numeric"]["n"] and abs(ob["ratio"] - ph["B2_numeric"]["r_direct"]) < 1e-12
    assert (ob["n_both"], ob["ci_in"], ob["ci_against"]) == (sr["n"], sr["mod"], sr["mod_opposite"])
    ri = rstar_inputs(D)
    pc = json.load(open(MAIN / f"results/posthoc/PC_{tag}/pc.json"))
    assert abs(ri["rstar"] - pc["sealed"]["point"]) < 1e-12 and ri["claims"] == pc["sealed"]["n"]
    assert abs(ri["P"].sum() - ri["O"]) < 1e-9, (ri["P"].sum(), ri["O"])
    return R, ob, ri, float(pc["f"])


# ================================================================================================ model
def _step(v, dv):
    neg = dv < 0
    return 1.0 if not neg.any() else min(1.0, 0.995 * float(np.min(-v[neg] / dv[neg])))


def npmle(L, c, w0=None, tol=TOL_KKT, maxit=500):
    """max_w sum_i c_i log (L w)_i over the simplex (L >= 0). Solved as min_{w >= 0} -sum_i c~_i log (L w)_i + sum_k w_k
    (whose minimiser lies on the simplex) by a primal-dual interior-point method (Newton steps on the perturbed KKT
    conditions, centring 0.1, fraction to the boundary 0.995), as in Koenker and Mizera (2014). Stops when the KKT gap of
    the normalised weights, max_k d_k - 1 with d = L'(c~ / L w), is below tol: the mean log likelihood is then within
    log(1 + tol) of its maximum. Rows are scaled to a maximum of 1 (same maximiser). w0 is not used (cold start)."""
    keep = c > 0
    L, cn = L[keep], c[keep] / c[keep].sum()
    L = L / L.max(axis=1, keepdims=True)
    K = L.shape[1]
    w, z = np.full(K, 1.0 / K), np.ones(K)
    gap, it = np.inf, 0
    for it in range(1, maxit + 1):
        wt = w / w.sum()
        gap = float((L.T @ (cn / (L @ wt))).max() - 1.0)
        if gap < tol:
            break
        f = L @ w
        q = cn / f
        H = (L * (q / f)[:, None]).T @ L
        H[np.diag_indices(K)] += z / w
        mu = 0.1 * float(w @ z) / K
        rhs = L.T @ q - 1.0 + mu / w
        try:
            dw = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dw = np.linalg.lstsq(H, rhs, rcond=None)[0]
        dz = mu / w - z - (z / w) * dw
        a = min(_step(w, dw), _step(z, dz))
        w, z = w + a * dw, z + a * dz
    w = w / w.sum()
    return w, dict(ll=float(cn @ np.log(L @ w)), gap=gap, iters=it, conv=gap < tol)


def norm_logpdf(z, m, s):
    return -0.5 * np.log(2 * np.pi * s * s) - 0.5 * ((z - m) / s) ** 2


def setup(y, sy, x, sx, xi=None, with_b=True):
    """precomputed likelihood pieces in G (shared with forked workers)."""
    if xi is None:
        lo, hi = float(x.min()) - 0.02, float(x.max()) + 0.02
        xi = np.linspace(lo, hi, int(np.ceil((hi - lo) / DXI)) + 1)
    logNx = norm_logpdf(x[:, None], xi[None, :], sx[:, None])                       # (n, M)
    G.clear()
    G.update(y=y, sy=sy, x=x, sx=sx, xi=xi, logNx=logNx, logP0=norm_logpdf(y, 0.0, sy),
             Ex=np.exp(logNx - logNx.max(axis=1, keepdims=True)))
    if with_b:
        lt = logNx[:, :, None] + norm_logpdf(y[:, None, None], GR[None, None, :] * xi[None, :, None], sy[:, None, None])
        mx = lt.max(axis=(1, 2))
        lt -= mx[:, None, None]
        G.update(T=np.exp(lt), Tmax=mx)


def comp_a(th):
    """log of [pi0 N(y; 0, sy^2) + (1 - pi0) N(y; mu xi, sy^2 + tau^2 xi^2)] on the grid of H, (n, M)."""
    p0, mu, tau = th
    y, sy, xi = G["y"], G["sy"], G["xi"]
    logQ = norm_logpdf(y[:, None], mu * xi[None, :], np.sqrt(sy[:, None] ** 2 + (tau * xi[None, :]) ** 2))
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log(p0) + G["logP0"][:, None], np.log1p(-p0) + logQ)


def ll_a(th, h, c):
    with np.errstate(divide="ignore"):
        li = logsumexp(np.log(h)[None, :] + G["logNx"] + comp_a(th), axis=1)
    return float(c @ li)


def fit_a(c, starts, h0=None, maxr=500):
    cs = float(c.sum())
    h = npmle(G["Ex"], c, np.ones(len(G["xi"])))[0] if h0 is None else h0
    opt = dict(ftol=1e-13, gtol=1e-9, maxiter=5000)

    def best_theta(h, sts):
        best = None
        for s in sts:
            r = minimize(lambda t: -ll_a(t, h, c) / cs, np.array(s, float), method="L-BFGS-B", bounds=BND, options=opt)
            if best is None or r.fun < best.fun:
                best = r
        return best

    r = best_theta(h, starts)
    th, ll0, conv, rnd = r.x, -r.fun, False, 0
    for rnd in range(1, maxr + 1):
        lm = G["logNx"] + comp_a(th)
        h, ih = npmle(np.exp(lm - lm.max(axis=1, keepdims=True)), c, h)
        r = best_theta(h, [th])
        th, ll = r.x, -r.fun
        if ll - ll0 < TOL_LL:
            conv = ih["conv"]
            break
        ll0 = ll
    # artificial limits only (|mu| = 5, tau = 5); pi0 in {0, 1} and tau = 0 are natural boundaries of the model
    return dict(theta=[float(v) for v in th], h=h, ll=ll * cs, rounds=rnd, conv=bool(conv),
                at_bound=[bool(abs(th[1]) > BND[1][1] - 1e-6), bool(th[2] > BND[2][1] - 1e-6)])


def fit_b(c, w0=None, h0=None, maxr=500):
    T = G["T"]
    keep, cs = c > 0, float(c.sum())
    h = npmle(G["Ex"], c, np.ones(len(G["xi"])))[0] if h0 is None else h0
    w = np.ones(len(GR)) if w0 is None else w0
    ll0, conv, rnd = -np.inf, False, 0
    for rnd in range(1, maxr + 1):
        w, iw = npmle(np.tensordot(T, h, axes=([1], [0])), c, w)
        Bm = np.tensordot(T, w, axes=([2], [0]))
        h, ih = npmle(Bm, c, h)
        lli = np.log(np.maximum(Bm @ h, 1e-300)) + G["Tmax"]
        ll = float(c[keep] @ lli[keep]) / cs
        if ll - ll0 < TOL_LL:
            conv = iw["conv"] and ih["conv"]
            break
        ll0 = ll
    return dict(w=w, h=h, ll=ll * cs, rounds=rnd, conv=bool(conv))


def fun_a(th):
    p0, mu, tau = th
    if tau > 1e-12:
        F = lambda z: float(ndtr((z - mu) / tau))  # noqa: E731
        sm, g5, g1 = F(0.1) - F(-0.1), 1 - F(0.5), 1 - F(1.0)
    else:
        sm, g5, g1 = float(abs(mu) < 0.1), float(mu >= 0.5), float(mu >= 1.0)
    return dict(mean=(1 - p0) * mu, small=p0 + (1 - p0) * sm, ge05=(1 - p0) * g5, ge1=(1 - p0) * g1)


def fun_b(w):
    return dict(mean=float(w @ GR), small=float(w[np.abs(GR) < 0.1 - 1e-9].sum()), ge05=float(w[GR >= 0.5 - 1e-9].sum()),
                ge1=float(w[GR >= 1.0 - 1e-9].sum()))


def bins_b(w):
    edges = [(-1.0, -0.1), (-0.1, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 2.0 + 1e-9)]
    out = {f"[{a:g}, {b:g})": float(w[(GR >= a - 1e-9) & (GR < b - 1e-9)].sum()) for a, b in edges}
    out.update({"at the grid end -1": float(w[0]), "at the grid end 2": float(w[-1])})
    return out


def _boot(args):
    """one resample; a refit that raises is recorded as failed (NaN, left out of the percentiles and counted)."""
    b, c = args
    nan = {k: float("nan") for k in FUN}
    try:
        fa = fit_a(c, [G["th_hat"]] + STARTS_BOOT, h0=G["h_a"])
        out = dict(b=b, a=fun_a(fa["theta"]), conv_a=fa["conv"], bound_a=any(fa["at_bound"]), fail_a=False)
    except Exception:  # noqa: BLE001
        out = dict(b=b, a=nan, conv_a=False, bound_a=False, fail_a=True)
    if "T" in G:
        try:
            fb = fit_b(c, w0=G["w_hat"], h0=G["h_b"])
            out.update(bb=fun_b(fb["w"]), conv_b=fb["conv"], fail_b=False)
        except Exception:  # noqa: BLE001
            out.update(bb=nan, conv_b=False, fail_b=True)
    return out


def resamples(papers, n_boot=NB, seed=SEED):
    """claim multiplicities of the cluster bootstrap over papers (the draws of analyze_main_A1.cluster_boot_mean)."""
    papers = np.asarray(papers)
    up = np.unique(papers)
    idx = {u: np.flatnonzero(papers == u) for u in up}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        c = np.zeros(len(papers))
        np.add.at(c, np.concatenate([idx[u] for u in rng.choice(up, len(up))]), 1.0)
        out.append(c)
    return out


def ci_b(est, v, f, share):
    lo, hi = ep._q(v, 0.025, "lower"), ep._q(v, 0.975, "higher")
    wl, wh = est + f * (lo - est), est + f * (hi - est)
    if share:
        wl, wh = max(0.0, wl), min(1.0, wh)
    return [lo, hi], [wl, wh]


def fit_all(y, sy, x, sx, papers, f, workers, n_boot=NB, with_b=True):
    """(a) and (b) on the data, then the cluster bootstrap; returns the estimates with CI and CI_B."""
    t0 = time.time()
    setup(y, sy, x, sx, with_b=with_b)
    c1 = np.ones(len(y))
    fa = fit_a(c1, STARTS)
    J = dict(n=len(y), papers=len(set(papers)), grid_H=len(G["xi"]), a=dict(theta=fa["theta"], ll=fa["ll"], rounds=fa["rounds"],
             conv=fa["conv"], at_bound=fa["at_bound"], est=fun_a(fa["theta"])))
    G.update(th_hat=fa["theta"], h_a=fa["h"])
    if with_b:
        fb = fit_b(c1)
        J["b"] = dict(ll=fb["ll"], rounds=fb["rounds"], conv=fb["conv"], est=fun_b(fb["w"]), bins=bins_b(fb["w"]))
        G.update(w_hat=fb["w"], h_b=fb["h"])
    J["sec_fit"] = time.time() - t0
    if n_boot:
        cs = resamples(papers, n_boot)
        with Pool(workers) as pool:
            res = pool.map(_boot, list(enumerate(cs)), chunksize=1)
        res.sort(key=lambda r: r["b"])
        for m in (("a", "a"), ("b", "bb")) if with_b else (("a", "a"),):
            J[m[0]]["boot"] = dict(B=len(res), not_converged=int(sum(not r[f"conv_{m[0]}"] for r in res)),
                                   failed=int(sum(r[f"fail_{m[0]}"] for r in res)))
            if m[0] == "a":
                J["a"]["boot"]["at_bound"] = int(sum(r["bound_a"] for r in res))
            for k in FUN:
                v = [r[m[1]][k] for r in res]
                ci, cib = ci_b(J[m[0]]["est"][k], v, f, k != "mean")
                J[m[0]].setdefault("ci", {})[k] = ci
                J[m[0]].setdefault("ciB", {})[k] = cib
    J["sec_total"] = time.time() - t0
    return J


# ================================================================================================ posterior-predictive check
def ppc(R, ri, ob, n_rep=NPPC, seed=SEED_PPC):
    rs = ri["rstar"]
    both = [r for r in R if r["r2"] is not None and r["me"] is not None]
    y = np.array([r["r2"]["b"] for r in both])
    sy = np.array([r["r2"]["se"] for r in both])
    hw = np.array([(r["r2"]["hi"] - r["r2"]["lo"]) / 2 for r in both])
    x = np.array([r["me"]["b"] for r in both])
    sx = np.array([r["me"]["se"] for r in both])
    num = np.array([not r["binary"] for r in both])
    v = 1.0 / (1.0 / sx ** 2 + rs ** 2 / sy ** 2)
    m = v * (x / sx ** 2 + rs * y / sy ** 2)
    rng = np.random.default_rng(seed)
    xi = m + np.sqrt(v) * rng.standard_normal((n_rep, len(y)))
    yr = rs * xi + sy * rng.standard_normal((n_rep, len(y)))
    xr = xi + sx * rng.standard_normal((n_rep, len(y)))
    O = (rng.random((n_rep, len(ri["P"]))) < ri["P"]).sum(axis=1)
    sims = dict(replications=O.astype(float), share=(yr > 0).mean(axis=1), ci_in=(yr - hw > 0).sum(axis=1).astype(float),
                ci_against=(yr + hw < 0).sum(axis=1).astype(float), ratio=yr[:, num].sum(axis=1) / xr[:, num].sum(axis=1))
    obs = dict(replications=float(ri["O"]), share=ob["share"], ci_in=float(ob["ci_in"]), ci_against=float(ob["ci_against"]),
               ratio=ob["ratio"])
    out = {}
    for k, s in sims.items():
        o = obs[k]
        out[k] = dict(observed=o, predicted_mean=float(s.mean()), pi95=[float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))],
                      p_two_sided=float(min(1.0, 2 * min(np.mean(s >= o), np.mean(s <= o)))))
    out["expected_replications_sum_P"] = float(ri["P"].sum())
    out["n_rep"], out["seed"], out["rstar"] = n_rep, seed, rs
    return out


# ================================================================================================ report
def fmt_est(J, m):
    L = []
    for k in FUN:
        e = J[m]["est"][k]
        s = f"   {FUN_LAB[k]:20s} {e:.3f}"
        if "ci" in J[m]:
            ci, cib = J[m]["ci"][k], J[m]["ciB"][k]
            s += f"   95% CI {ci[0]:.3f} to {ci[1]:.3f}   widened by f (CI_B) {cib[0]:.3f} to {cib[1]:.3f}"
        L.append(s)
    return L


def report(head, J, pp, f):
    L = list(head)
    a = J["a"]
    L += ["", f"=== (a) point mass at 0 + normal: pi0 {a['theta'][0]:.3f}, mu {a['theta'][1]:.3f}, tau {a['theta'][2]:.3f}; "
              f"log likelihood {a['ll']:.2f}; converged {a['conv']}; |mu| or tau at the limit 5: {a['at_bound']} ==="]
    L += fmt_est(J, "a")
    if "boot" in a:
        L.append(f"   bootstrap: {a['boot']['B']} resamples; failed {a['boot']['failed']}; not converged {a['boot']['not_converged']}; "
                 f"|mu| or tau at the limit 5: {a['boot']['at_bound']}")
    if "b" in J:
        b = J["b"]
        L += ["", f"=== (b) NPMLE on the grid -1, -0.99, ..., 2: log likelihood {b['ll']:.2f}; converged {b['conv']} ==="]
        L += fmt_est(J, "b")
        L.append("   mass by interval: " + "; ".join(f"{k} {v:.3f}" for k, v in b["bins"].items()))
        if "boot" in b:
            L.append(f"   bootstrap: {b['boot']['B']} resamples; failed {b['boot']['failed']}; not converged {b['boot']['not_converged']}")
    L.append(f"   (grid of H {J['grid_H']} points; design factor f = {f:.4f}; fit {J['sec_fit']:.0f} s, total {J['sec_total']:.0f} s)")
    if pp:
        L += ["", f"=== posterior-predictive check of the common-size model at r* = {pp['rstar']:.3f} "
                  f"({pp['n_rep']} replicate literatures, seed {pp['seed']}) ===",
              f"   expected e-BH replications sum_i P_i(r*) = {pp['expected_replications_sum_P']:.2f} (equal to the observed "
              f"count by the definition of r*)"]
        lab = dict(replications="e-BH replications", share="share in the claimed direction", ci_in="90% CI entirely in direction",
                   ci_against="90% CI entirely against", ratio="direct ratio (numeric)")
        for k, lb in lab.items():
            d = pp[k]
            fm = (lambda v: f"{v:.3f}") if k in ("share", "ratio") else (lambda v: f"{v:.1f}")
            L.append(f"   {lb:31s} observed {fm(d['observed'])}; predicted {fm(d['predicted_mean'])} "
                     f"(95% interval {fm(d['pi95'][0])} to {fm(d['pi95'][1])}); two-sided P {d['p_two_sided']:.4f}")
    return L


def reading(J):
    up = J["b"]["ciB"]["mean"][1]
    keep = up < 0.5
    return keep, [
        "", "=== READING (plan NR-3, fixed before the run) ===",
        f"mean r_i under (b): {J['b']['est']['mean']:.3f}, upper limit of the widened 95% CI {up:.3f}; below 0.5: {keep}",
        ("-> the Discussion keeps 'on average several-fold smaller'" if keep else
         "-> the Discussion describes r* as the common size that reproduces the replications and gives the share of claims "
         f"that could be as large as their main effects: share r_i >= 1 under (b) {J['b']['est']['ge1']:.3f} "
         f"(CI_B {J['b']['ciB']['ge1'][0]:.3f} to {J['b']['ciB']['ge1'][1]:.3f})")]


def model_arrays(R):
    num = [r for r in R if r["r2"] is not None and r["me"] is not None and not r["binary"]]
    g = lambda k, f: np.array([r[k][f] for r in num])  # noqa: E731
    return g("r2", "b"), g("r2", "se"), g("me", "b"), g("me", "se"), [r["paper"] for r in num]


# ================================================================================================ commands
def cmd_check():
    for tag, (label, claims) in ANN.items():
        D = A.load(label)
        _, ob, ri, f = checks(tag, label, claims, D)
        print(f"check {tag}: rows = figdata_claims.build claim by claim; with both estimates {ob['n_both']}, numeric "
              f"{ob['n_numeric']} ({ob['papers_numeric']} papers); direct ratio {ob['ratio']:.3f} = PH-B; share in direction "
              f"{ob['share_x']}/{ob['share_n']} = {ob['share']:.3f} = PH-B; 90% CI in / against {ob['ci_in']} / {ob['ci_against']} "
              f"= SR-1; sealed r* {ri['rstar']:.3f} = plan PC ({ri['claims']} claims); sum P_i(r*) {ri['P'].sum():.4f} = O "
              f"{ri['O']}; f {f:.4f}")
    print("CHECK PASSED")


def synth_data(n, scen, rng):
    sizes = []
    while sum(sizes) < n:
        sizes.append(int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1])))
    papers = np.repeat(np.arange(len(sizes)), sizes)[:n]
    sx = np.exp(rng.normal(np.log(0.028), 0.55, n))
    sy = np.exp(rng.normal(np.log(0.065), 0.7, n))
    xi = np.where(rng.random(n) < 0.85, rng.normal(0.16, 0.10, n), rng.normal(-0.05, 0.08, n))
    if scen == "S1":
        r = np.full(n, 0.3)
    elif scen == "S2":
        r = np.where(rng.random(n) < 0.7, 0.0, rng.normal(0.8, 0.2, n))
    else:
        r = rng.normal(0.15, 0.4, n)
    return xi + sx * rng.standard_normal(n), sx, r * xi + sy * rng.standard_normal(n), sy, papers


TRUTH = {"S1": dict(mean=0.3, small=0.0, ge05=0.0, ge1=0.0),
         "S2": dict(mean=0.24, small=0.7 + 0.3 * float(ndtr((0.1 - 0.8) / 0.2) - ndtr((-0.1 - 0.8) / 0.2)),
                    ge05=0.3 * float(1 - ndtr(-1.5)), ge1=0.3 * float(1 - ndtr(1.0))),
         "S3": dict(mean=0.15, small=float(ndtr(-0.125) - ndtr(-0.625)), ge05=float(1 - ndtr(0.875)), ge1=float(1 - ndtr(2.125)))}


def flat_prior_common(y, sy, x, sx):
    """common r with xi integrated out under a flat prior (for comparison only): N(y; r x, sy^2 + r^2 sx^2)."""
    nll = lambda r: -np.sum(norm_logpdf(y, r * x, np.sqrt(sy ** 2 + r ** 2 * sx ** 2)))  # noqa: E731
    return float(minimize(lambda t: nll(t[0]), [0.2], method="L-BFGS-B", bounds=[(-5, 5)]).x[0])


def cmd_synth(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L, J = ["NR-3 synthetic test: planted distributions of r_i (truth of the shares from the planted G)"], {}
    for scen in ("S1", "S2", "S3"):
        rng = np.random.default_rng([20261207, int(scen[1])])
        for n, nb in ((252, a.boot), (1500, 0)):
            x, sx, y, sy, papers = synth_data(n, scen, rng)
            Js = fit_all(y, sy, x, sx, list(papers), 1.0, a.workers, n_boot=nb)
            Js["truth"] = TRUTH[scen]
            Js["flat_prior_common_r"] = flat_prior_common(y, sy, x, sx)
            Js["direct_ratio"] = float(y.sum() / x.sum())
            J[f"{scen}_n{n}"] = Js
            L += report([f"", f"##### {scen} n {n} (bootstrap {nb}); truth " + ", ".join(f"{k} {v:.3f}" for k, v in TRUTH[scen].items())
                         + f"; direct ratio {Js['direct_ratio']:.3f}; common r with a flat prior on xi {Js['flat_prior_common_r']:.3f}"],
                        Js, None, 1.0)
            print("\n".join(L[-14:]), flush=True)
    (out / "nr3_synth.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(out / "nr3_synth.json", "w"), indent=1, default=float)


def run_one(tag, label, claims, D, f, workers, n_boot=NB, sealed=True):
    if sealed:
        R, ob, ri, _ = checks(tag, label, claims, D)
    else:
        R = rows(label, claims)
        ob, ri = observed(R), rstar_inputs(D)
    y, sy, x, sx, papers = model_arrays(R)
    J = fit_all(y, sy, x, sx, papers, f, workers, n_boot=n_boot)
    pp = ppc(R, ri, ob)
    J.update(observed=ob, rstar=dict(point=ri["rstar"], ci=ri["ci"], claims=ri["claims"], without_P=ri["without_P"], O=ri["O"]),
             ppc=pp, f=f)
    fr = lambda v: "<0.25" if v == -np.inf else ">1.5" if v == np.inf else f"{v:.3f}"  # noqa: E731
    head = [f"POST HOC NR-3 (provenance/posthoc_NR_nature_review_20261207.txt) - planned after unsealing - label {label}; claims {claims}",
            f"claims with both estimates {ob['n_both']}; model on numeric or ordered outcomes: {ob['n_numeric']} claims, "
            f"{ob['papers_numeric']} papers; sealed r* {ri['rstar']:.3f} (95% CI {fr(ri['ci'][0])} to {fr(ri['ci'][1])}; "
            f"{ri['claims']} claims with usable P_i); design factor f {f:.4f}",
            f"observed: direct ratio {ob['ratio']:.3f}; share in the claimed direction {ob['share_x']}/{ob['share_n']} = "
            f"{ob['share']:.3f}; 90% CI entirely in / against {ob['ci_in']} / {ob['ci_against']}; e-BH replications {ri['O']}"]
    if sealed:
        head.append("code checks passed: rows = figdata_claims.build claim by claim; direct ratio and share = PH-B; counts = SR-1; "
                    "r* = plan PC sealed value; sum P_i(r*) = observed replications")
    L = report(head, J, pp, f)
    keep, rd = reading(J)
    J["reading"] = dict(mean_b_upper_ciB=J["b"]["ciB"]["mean"][1], keeps_several_fold_smaller=keep)
    return L + rd, J


def cmd_dev(a):
    D = A.load(a.label)
    L, J = run_one("dev", a.label, a.claims, D, a.f, a.workers, n_boot=a.boot, sealed=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "nr3_dev.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(out / "nr3_dev.json", "w"), indent=1, default=float)
    print("\n".join(L))


def cmd_run(a):
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if h not in RECORD.read_text():
        raise SystemExit(f"SHA-256 {h} of this script is not in {RECORD.name}: record it before the run")
    outs = {k: MAIN / f"results/posthoc/NR_3_{k}" for k in ANN}
    for d in outs.values():
        if (d / "nr3.txt").exists():
            raise SystemExit(f"{d} exists: the run is made once")
    for tag, (label, claims) in ANN.items():
        D = A.load(label)
        f = float(json.load(open(MAIN / f"results/posthoc/PC_{tag}/pc.json"))["f"])
        L, J = run_one(tag, label, claims, D, f, a.workers)
        outs[tag].mkdir(parents=True, exist_ok=True)
        (outs[tag] / "nr3.txt").write_text("\n".join(L) + "\n")
        json.dump(J, open(outs[tag] / "nr3.json", "w"), indent=1, default=float)
        print("\n".join(L), flush=True)
        print(flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "synth", "dev", "run"])
    ap.add_argument("--label")
    ap.add_argument("--claims")
    ap.add_argument("--f", type=float, default=1.0)
    ap.add_argument("--boot", type=int, default=NB)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if a.cmd == "check":
            cmd_check()
        elif a.cmd == "synth":
            cmd_synth(a)
        elif a.cmd == "dev":
            cmd_dev(a)
        else:
            cmd_run(a)


if __name__ == "__main__":
    main()
