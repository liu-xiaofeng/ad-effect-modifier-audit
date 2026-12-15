#!/usr/bin/env python3
"""Unit tests for scripts/expected_power.py on SYNTHETIC data only (no cohort data are read)."""
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import expected_power as ep  # noqa: E402
import p4_core as pc  # noqa: E402
from test_p4_core import COLS, ann, synth  # noqa: E402

warnings.simplefilter("ignore")
RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {info}")


def main():
    df = synth(n=3000, seed=21)
    rec = pc.compile_claim(ann(), COLS)
    r = ep.expected_power(rec, df, exclude_cohorts=("ADNI",), n_draws=100)
    R2, ME = r["R2"], r["ME"]
    n_ch = sum(1 for ch, g in df[df.cohort.ne("ADNI")].groupby(pc.chunk(rec["readings"]["R2"][0], df[df.cohort.ne("ADNI")]))
               if pc.sample(rec["readings"]["R2"][0], g)["eligible"])
    check("source cohort excluded (chunks = eligible non-source chunks)", R2["null"]["chunks"] == n_ch, f"{R2['null']['chunks']} vs {n_ch}")
    check("fast path == executor", r["verify_max_dp"] < 1e-8, f"{r['verify_max_dp']:.1e}")
    check("R2 null: P(e>=10) <= 0.05", R2["null"]["p"][10.0] <= 0.05, f"{R2['null']['p'][10.0]:.3f}")
    check("R2 0.3 SD: P(e>=10) >= 0.9", R2["0.3SD"]["p"][10.0] >= 0.9, f"{R2['0.3SD']['p'][10.0]:.3f}")
    ps = [R2[k]["p"][10.0] for k in ("null", "0.1SD", "0.2SD", "0.3SD")]
    check("R2 power non-decreasing in size", all(b >= a - 0.05 for a, b in zip(ps, ps[1:])), str(ps))
    check("planted standardised interaction recovered (0.2 SD)", abs(R2["0.2SD"]["mean_b_std"] - 0.2) < 0.03, f"{R2['0.2SD']['mean_b_std']:.3f}")
    check("e>=100 never above e>=10", all(v["p"][100.0] <= v["p"][10.0] for v in R2.values()))
    check("own ME estimate present and positive", r["me_std"] is not None and r["me_std"] > 0.3, f"{r['me_std']:.3f}")
    check("relative sizes = r x own ME", abs(R2["50%ME"]["size"] - 0.5 * abs(r["me_std"])) < 1e-12 and "100%ME" in R2)
    check("ME null: P(e>=10) <= 0.05 (real X effect removed)", ME["null"]["p"][10.0] <= 0.05, f"{ME['null']['p'][10.0]:.3f}")
    check("ME 0.1 SD: power > null", ME["0.1SD"]["p"][10.0] > ME["null"]["p"][10.0])
    check("planted standardised slope recovered (ME 0.2 SD)", abs(ME["0.2SD"]["mean_b_std"] - 0.2) < 0.03, f"{ME['0.2SD']['mean_b_std']:.3f}")
    check("ME null world has no marginal X-Y slope", abs(ME["null"]["mean_b_std"]) < 0.01, f"{ME['null']['mean_b_std']:.4f}")
    # X correlated with M and M -> Y: the null ME world must still have no marginal slope
    dc = df.copy()
    dc["sex"] = __import__("numpy").where(dc.amyloid_cortical_composite_suvr > dc.amyloid_cortical_composite_suvr.median(), "Female", "Male")
    dc["tau_temporal_metaroi_suvr"] = dc["tau_temporal_metaroi_suvr"] + 0.3 * dc.sex.eq("Female")
    rcm = ep.expected_power(rec, dc, exclude_cohorts=("ADNI",), n_draws=60, fams=("ME",))
    check("ME null with cor(X, M) and M -> Y: no leaked slope", abs(rcm["ME"]["null"]["mean_b_std"]) < 0.015, f"{rcm['ME']['null']['mean_b_std']:.4f}")
    check("log reading included for an SUVR outcome", rec["readings"]["R2"][1]["scale"] == "log" or rec["readings"]["R2"][0]["scale"] == "log")
    # continuous modifier and binary outcome run
    rc = pc.compile_claim(ann(modifier="age", modifier_type="continuous", modifier_text="age", stronger_in="older age"), COLS)
    rr = ep.expected_power(rc, df, exclude_cohorts=("ADNI",), n_draws=60)
    check("continuous M: 0.2 SD recovered", abs(rr["R2"]["0.2SD"]["mean_b_std"] - 0.2) < 0.04, f"{rr['R2']['0.2SD']['mean_b_std']:.3f}")
    rb = pc.compile_claim(ann(outcome="progression", outcome_text="progression"), COLS)
    rbin = ep.expected_power(rb, df, exclude_cohorts=("ADNI",), n_draws=40, fams=("R2",))
    check("binary outcome: null P(e>=10) <= 0.1", rbin["R2"]["null"]["p"][10.0] <= 0.1, f"{rbin['R2']['null']['p'][10.0]:.3f}")
    check("binary outcome: 0.3 SD (log-OR 0.54) has power > null", rbin["R2"]["0.3SD"]["p"][10.0] >= rbin["R2"]["null"]["p"][10.0])

    # D21: r grid, solve_rstar, cluster bootstrap
    import numpy as np
    g = np.array(ep.R_GRID)
    check("D21 grid = 0.25 / 0.5 / 0.75 / 1.0 / 1.5", list(g) == [0.25, 0.5, 0.75, 1.0, 1.5])
    check("D21 labels present in expected_power output", all(ep.rlabel(r_) in R2 for r_ in g))
    Pc = np.vstack([g / 2] * 3)                                  # S(r) = 1.5 r exactly
    check("solve_rstar exact on linear curves", abs(ep.solve_rstar(Pc, [0.75, 0, 0])["rstar"] - 0.5) < 1e-12)
    check("solve_rstar between grid points", abs(ep.solve_rstar(Pc, [0.6, 0.6, 0])["rstar"] - 0.8) < 1e-12)
    check("bound below the grid", ep.solve_rstar(Pc, [0.1, 0, 0])["bound"] == "<0.25")
    check("bound above the grid", ep.solve_rstar(Pc, [1, 1, 1])["bound"] == ">1.5")
    Pnm = np.array([[0.2, 0.5, 0.4, 0.6, 0.9]])
    s_nm = ep.solve_rstar(Pnm, [0.45])
    check("non-monotone S flagged, first crossing taken", s_nm["non_monotone"] and 0.25 < s_nm["rstar"] < 0.5, str(s_nm["rstar"]))
    rng = np.random.default_rng(7)
    def synth_claims(n, r_true, rng):
        base = np.sort(rng.uniform(0, 1, (n, len(g))), axis=1)          # increasing curves, piecewise linear on the grid
        p_true = np.array([np.interp(r_true, g, row) for row in base])
        return base, (rng.random(n) < p_true).astype(float)
    Pk, Ok = synth_claims(4000, 0.6, rng)
    rk = ep.solve_rstar(Pk, Ok)["rstar"]
    check("known planted r = 0.6 recovered (4,000 synthetic claims)", abs(rk - 0.6) < 0.03, f"{rk:.3f}")
    Pk2, Ok2 = synth_claims(4000, 1.2, rng)
    rk2 = ep.solve_rstar(Pk2, Ok2)["rstar"]
    check("known planted r = 1.2 recovered", abs(rk2 - 1.2) < 0.05, f"{rk2:.3f}")
    cover, wid = 0, []
    for rep in range(40):
        Pc, Oc = synth_claims(300, 0.6, rng)
        papers = np.repeat(np.arange(60), 5)
        bs = ep.bootstrap_rstar(Pc, Oc, papers, B=300, seed=rep)
        cover += bs["ci95"][0] <= 0.6 <= bs["ci95"][1]
        wid.append(bs["ci95"][1] - bs["ci95"][0])
    check("cluster-bootstrap 95% CI covers the planted r (>= 0.85 of 40 replicates)", cover / 40 >= 0.85, f"{cover}/40, mean width {np.mean(wid):.2f}")
    Pa, Oa = synth_claims(1500, 0.4, rng)
    Pb, Ob = synth_claims(1500, 1.0, rng)
    grp = ["A"] * 1500 + ["B"] * 1500
    bsg = ep.bootstrap_rstar(np.vstack([Pa, Pb]), np.concatenate([Oa, Ob]), np.repeat(np.arange(600), 5), B=300, seed=3, groups=grp)
    ga, gb = bsg["groups"]["A"]["point"]["rstar"], bsg["groups"]["B"]["point"]["rstar"]
    check("E2 groups: r* per group recovered", abs(ga - 0.4) < 0.06 and abs(gb - 1.0) < 0.08, f"{ga:.3f} / {gb:.3f}")
    check("E2 difference CI excludes 0", bsg["difference"]["ci95"][1] < 0, str(bsg["difference"]["ci95"]))
    # end to end on synthetic data: planted copies evaluated by the executor vs the fast-path P(r)
    rr0 = ep.expected_power(rec, df, exclude_cohorts=("ADNI",), fams=("R2",), n_draws=150, thresholds=(10.0,), size_sets=("rel",))
    Pcur = ep.p_curve(rr0, 10.0)
    rng2 = np.random.default_rng(11)
    Oe = []
    for _ in range(40):
        dp = ep.plant_dataset(rec, df, 0.25, rr0["me_std"], rng2, exclude_cohorts=("ADNI",))
        e_ = pc.evaluate(rec, dp, exclude_cohorts=("ADNI",), families=("R2",))["R2"]["e"]
        Oe.append(float(e_ is not None and e_ >= 10))
    pexp = float(np.interp(0.25, g, Pcur))
    tol = 3 * np.sqrt(max(pexp * (1 - pexp), 0.02) / 40) + 0.05
    check("end to end: executor on planted copies matches fast-path P(r = 0.25)", abs(np.mean(Oe) - pexp) < tol,
          f"observed {np.mean(Oe):.3f} vs expected {pexp:.3f}")

    # rehearsal repairs (WP5 record Note 6): adjustment, median-split M, ordered outcome, log-reading eligibility
    import p4_core as pc_
    pc_.CONFIG["adjust"] = pc_.ADJUST_SENS
    ra = pc_.compile_claim(ann(), COLS)
    pc_.CONFIG["adjust"] = ()
    rra = ep.expected_power(ra, df, exclude_cohorts=("ADNI",), fams=("R2",), n_draws=30, thresholds=(10.0,), size_sets=("rel",), n_verify=5)
    check("adjusted claim: power runs and fast path == executor", rra["R2"] is not None and rra["verify_max_dp"] < 1e-8, f"{rra['verify_max_dp']:.1e}")
    rms = pc_.compile_claim(ann(exposure="tau_pet", exposure_text="tau", outcome="cog_global", outcome_text="MMSE", modifier="amyloid",
                                modifier_text="high vs low amyloid burden", stronger_in="high amyloid burden"), COLS)
    rrm = ep.expected_power(rms, df, exclude_cohorts=("ADNI",), fams=("R2",), n_draws=30, thresholds=(10.0,), size_sets=("rel",), n_verify=5)
    check("median-split M: fast path == executor", rrm["verify_max_dp"] < 1e-8, f"{rrm['verify_max_dp']:.1e}")
    rdx = pc_.compile_claim(ann(outcome="diagnosis", outcome_text="clinical diagnosis"), COLS)
    rrd = ep.expected_power(rdx, df, exclude_cohorts=("ADNI",), fams=("R2",), n_draws=30, thresholds=(10.0,), size_sets=("rel",), n_verify=5)
    check("ordered diagnosis outcome: verified on a numeric copy", rrd["R2"] is not None and rrd["verify_max_dp"] < 1e-8, f"{rrd['verify_max_dp']:.1e}")
    import numpy as np_
    grp = ep.prepare(rec, df, ("ADNI",), "R2")[0]
    Cc = grp["chunks"][0]
    ys = Cc.y.copy()
    ys[: len(ys) - 20] = -1.0                                   # most rows non-positive: the log reading is not eligible
    p_, pl_, b_ = Cc.pvals(ys, grp["raw"]["h1"], True)
    check("log reading with too few positive rows leaves the product (as evaluate)", pl_ is None and Cc.log_status == "ineligible")

    # Note 8: bootstrap percentiles with resamples beyond the grid (+-inf) stay defined (no NaN)
    import warnings as w_
    Pi = np.vstack([g / 2] * 40)
    Oi = np.zeros(40)
    Oi[:3] = 1                                              # sum O = 3 < S(0.25) = 5 -> many resamples below the grid
    with w_.catch_warnings():
        w_.simplefilter("error")
        bsi = ep.bootstrap_rstar(Pi, Oi, np.arange(40) // 2, B=200, seed=1)
    check("bootstrap CI defined when resamples fall beyond the grid", not any(np.isnan(bsi["ci95"])) and bsi["ci95"][0] == -np.inf,
          str(bsi["ci95"]))
    bad = [n for n, ok in RES if not ok]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
