#!/usr/bin/env python3
"""Unit tests for the ADDENDUM A1 files (scripts/expected_power_A1.py, scripts/analyze_main_A1.py) on SYNTHETIC data
only (no cohort data are read, no SEALED file is opened)."""
import json
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import statsmodels.api as sm

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import expected_power as ep0  # noqa: E402  (frozen)
import expected_power_A1 as ep  # noqa: E402
import p4_core as pc  # noqa: E402
from test_p4_core import COLS, ann, synth  # noqa: E402

warnings.simplefilter("ignore")
RES = []
EXCL = ("ADNI",)


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {info}")


def first_chunk_rows(rec, df, fam="R2"):
    """index of the largest eligible non-source chunk of the claim's first (raw) option."""
    sp = ep._groups(rec, fam)[next(iter(ep._groups(rec, fam)))]["raw"]
    d = df[~df.cohort.isin(EXCL)]
    best = None
    for ch, g in d.groupby(pc.chunk(sp, d)):
        if pc.sample(sp, g)["eligible"] and (best is None or len(g) > len(best)):
            best = g
    return best.index


def gaps(C, G, n, rng, size=0.3):
    """|p_A1 - p_executor| on n planted draws of chunk C (raw and, when present, log); number of log comparisons."""
    orient = G["raw"]["h1"] if C.fam == "R2" else G["raw"]["s"]
    c = C.coef(size * orient)
    out, nlog = [], 0
    for _ in range(n):
        ys = C.draw(rng, c)
        p, plog, b = C.pvals(ys, orient, G["log"] is not None)
        if p is None:
            continue
        nlog += plog is not None
        out.append(ep._verify(C, G, ys, p, plog))
    return (max(out) if out else float("nan")), nlog, len(out)


def frozen_gap(rec, df, n, seed=5, fam="R2"):
    """the same planted draws through the FROZEN fast path (expected_power.py): max |p_fast - p_executor|."""
    G0 = [G for G in ep0.prepare(rec, df, EXCL, fam)][0]
    rng = np.random.default_rng(seed)
    worst = 0.0
    for C in G0["chunks"]:
        orient = G0["raw"]["h1"] if fam == "R2" else G0["raw"]["s"]
        c = C.coef(0.3 * orient)
        for _ in range(n):
            ys = C.draw(rng, c)
            p, plog, b = C.pvals(ys, orient, G0["log"] is not None)
            if p is not None:
                worst = max(worst, ep0._verify(C, G0, ys, p, plog))
    return worst


def main():
    base = synth(n=3000, seed=21)
    rec = pc.compile_claim(ann(), COLS)

    # 1. leverage = statsmodels' hat diagonal; design only
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(200), rng.normal(size=(200, 3))])
    X[0, 1] = 40.0
    h_sm = sm.OLS(rng.normal(size=200), X).fit().get_influence().hat_matrix_diag.max()
    check("max_leverage == statsmodels hat diagonal max", abs(ep.max_leverage(X) - h_sm) < 1e-12, f"{ep.max_leverage(X):.6f}")
    check("LEV_ROUTE = 0.99 (A1.1)", ep.LEV_ROUTE == 0.99)

    # 2. clean data: nothing routed, and the A1 result is identical to the frozen file's
    r0 = ep0.expected_power(rec, base, exclude_cohorts=EXCL, fams=("R2",), n_draws=60)
    r1 = ep.expected_power(rec, base, exclude_cohorts=EXCL, fams=("R2",), n_draws=60)
    check("clean data: no chunk routed", r1["routed_chunks"] == 0 and r1["routed_log_draws"] == 0, f"max leverage {r1['max_leverage']:.3f}")
    same = all(r0["R2"][k]["p"] == r1["R2"][k]["p"] and r0["R2"][k]["mean_b_std"] == r1["R2"][k]["mean_b_std"] for k in r0["R2"])
    check("clean data: A1 output == frozen expected_power output (all sizes, thresholds)", same)
    check("clean data: self-check <= 1e-6", r1["verify_max_dp"] <= 1e-6, f"{r1['verify_max_dp']:.1e}")

    # 3. SYNTHETIC HIGH-LEVERAGE CASE (a): one extreme exposure value in one chunk (leverage -> 1)
    hi = base.copy()
    rows = first_chunk_rows(rec, hi)
    hi.loc[rows[0], "amyloid_cortical_composite_suvr"] = 1e6
    gr = ep.prepare(rec, hi, EXCL, "R2")
    routed = [C for G in gr for C in G["chunks"] if C.route]
    check("high-leverage chunk detected and routed (one chunk per option)", len(routed) == len(gr) and len(gr) >= 1,
          f"routed {len(routed)} of {sum(len(G['chunks']) for G in gr)}; options {len(gr)}; lev {max(C.lev_max for C in routed):.12f}")
    check("only that chunk is routed", all(C.lev_max < 0.99 for G in gr for C in G["chunks"] if not C.route))
    fg = frozen_gap(rec, hi, n=8)
    print(f"     info: frozen fast path on this case, max |p_fast - p_executor| = {fg:.3g}")
    worst, nlog, nd = 0.0, 0, 0
    for G in gr:
        for C in G["chunks"]:
            w, k, m = gaps(C, G, 12, np.random.default_rng(11))
            worst, nlog, nd = max(worst, w), nlog + k, nd + m
    check("after routing: A1 path == executor on every planted draw (raw and log)", worst <= 1e-12 and nlog > 0,
          f"max gap {worst:.1e}; draws {nd}; log comparisons {nlog}")
    ra = ep.expected_power(rec, hi, exclude_cohorts=EXCL, fams=("R2",), n_draws=40)
    check("expected_power on the case: self-check <= 1e-6", ra["verify_max_dp"] <= 1e-6, f"{ra['verify_max_dp']:.1e}")
    check("expected_power counts the routed chunks", ra["routed_chunks"] == len(routed), str(ra["routed_chunks"]))
    # leverage never uses Y: replacing the outcome by noise leaves every chunk's leverage and routing unchanged
    hy = hi.copy()
    hy["tau_temporal_metaroi_suvr"] = np.random.default_rng(9).uniform(0.8, 2.5, len(hy))
    gy = ep.prepare(rec, hy, EXCL, "R2")
    check("routing independent of Y", [C.lev_max for G in gy for C in G["chunks"]] == [C.lev_max for G in gr for C in G["chunks"]]
          and [C.route for G in gy for C in G["chunks"]] == [C.route for G in gr for C in G["chunks"]])
    # the rng stream is unchanged by routing: non-routed chunks see the same planted draws as in the frozen file
    rf = ep0.expected_power(rec, hi, exclude_cohorts=EXCL, fams=("R2",), n_draws=40)
    check("routing does not change the number of draws / chunks", all(rf["R2"][k]["chunks"] == ra["R2"][k]["chunks"] for k in rf["R2"]))

    # 4. SYNTHETIC HIGH-LEVERAGE CASE (b): binary exposure with a single carrier in one modifier group (leverage = 1)
    rb = pc.compile_claim(ann(exposure="apoe4", exposure_text="APOE4 carriers"), COLS)
    if rb["status"] == "ok" and rb["readings"].get("R2"):
        hb = base.copy()
        rws = first_chunk_rows(rb, hb)
        fem = [i for i in rws if hb.at[i, "sex"] == "Female"]
        hb.loc[fem, "apoe4_count"] = 0.0
        hb.loc[fem, "apoe4_carrier"] = 0.0
        hb.loc[fem[0], "apoe4_count"] = 1.0
        hb.loc[fem[0], "apoe4_carrier"] = 1.0
        gb = ep.prepare(rb, hb, EXCL, "R2")
        rtd = [C for G in gb for C in G["chunks"] if C.route]
        check("singleton carrier among women: leverage 1 chunk routed", len(rtd) >= 1,
              f"routed {len(rtd)}; lev {max([C.lev_max for C in rtd] or [float('nan')]):.15f}")
        print(f"     info: frozen fast path on this case, max |p_fast - p_executor| = {frozen_gap(rb, hb, n=8):.3g}")
        worst = max(gaps(C, G, 12, np.random.default_rng(12))[0] for G in gb for C in G["chunks"])
        check("singleton case after routing: A1 path == executor", worst <= 1e-12, f"{worst:.1e}")
        rr = ep.expected_power(rb, hb, exclude_cohorts=EXCL, fams=("R2",), n_draws=30)
        check("singleton case: expected_power self-check <= 1e-6", rr["verify_max_dp"] <= 1e-6, f"{rr['verify_max_dp']:.1e}")
    else:
        check("apoe4 claim compiles", False, rb.get("why"))

    # 5. binary outcome in a routed chunk: logistic executor, b on the log-OR scale (as the fast path)
    rbin = pc.compile_claim(ann(outcome="progression", outcome_text="progression"), COLS)
    hbin = base.copy()
    hbin.loc[first_chunk_rows(rbin, hbin)[0], "amyloid_cortical_composite_suvr"] = 1e6
    gbin = ep.prepare(rbin, hbin, EXCL, "R2")
    rt = [(G, C) for G in gbin for C in G["chunks"] if C.route]
    if rt:
        G, C = rt[0]
        w, _, nd = gaps(C, G, 10, np.random.default_rng(4))
        check("binary outcome, routed chunk: A1 path == executor", w <= 1e-12 and nd > 0, f"{w:.1e} ({nd} draws)")
        ys = C.draw(np.random.default_rng(1), C.coef(0.5))
        p, _, b = C.pvals(ys, 1, False)
        g = C._planted_frame(ys)
        check("binary outcome, routed chunk: b = executor log-OR", p is None or abs(b - pc.execute(C._specs_exec()[0], g)["b"]) < 1e-12)
    else:
        check("binary routed chunk constructed", False)

    # 6. ME family: the slope design [1, X] is routed the same way
    gme = ep.prepare(rec, hi, EXCL, "ME")
    rme = [C for G in gme for C in G["chunks"] if C.route]
    w = max(gaps(C, G, 8, np.random.default_rng(6))[0] for G in gme for C in G["chunks"])
    check("ME family: high-leverage chunk routed and == executor", len(rme) >= 1 and w <= 1e-12, f"routed {len(rme)}; {w:.1e}")

    # 7. draw-level routing of a log reading whose planted Y* drops rows (non-routed chunk, subset design >= 0.99)
    G = gr[0] if gr[0]["log"] is not None else None
    hm = base.copy()
    rows = first_chunk_rows(rec, hm)
    gm = None
    for v in np.geomspace(3, 3000, 400):                     # moderate outlier: chunk leverage just below 0.99
        hm.loc[rows[0], "amyloid_cortical_composite_suvr"] = v
        gg = ep.prepare(rec, hm, EXCL, "R2")
        C0 = max((C for G_ in gg for C in G_["chunks"]), key=lambda C: C.lev_max)
        if 0.95 < C0.lev_max < 0.985:
            gm = (gg, C0)
            break
    if gm is None or G is None:
        check("dropped-row log case constructed", False)
    else:
        gg, C0 = gm
        G0 = [G_ for G_ in gg if C0 in G_["chunks"]][0]
        ys = C0.draw(np.random.default_rng(2), 0.0)
        keep = np.zeros(C0.n, bool)
        keep[np.flatnonzero(C0.x == C0.x.max())] = True
        rest = np.flatnonzero(~keep)
        # keep the outlier and enough rows per modifier group (>= 10 each, n >= 30); drop the others (Y* <= 0)
        r_ = np.random.default_rng(8)
        for grp in (0.0, 1.0):
            cand = [i for i in rest if C0.m[i] == grp]
            keep[r_.choice(cand, 20, replace=False)] = True
        ys = np.where(keep, ys, -1.0)
        p, plog, b = C0.pvals(ys, G0["raw"]["h1"], True)
        check("dropped-row log design with leverage >= 0.99 is routed for that draw",
              C0.log_status == "dropped_rows_routed" and C0.routed_log_draws == 1 and not C0.route,
              f"chunk lev {C0.lev_max:.4f}; status {C0.log_status}")
        check("routed log draw == executor", plog is not None and ep._verify(C0, G0, ys, p, plog) <= 1e-12)

    # 8. analyze_main_A1: inputs / outputs and the A1.2 rule on a synthetic confirm folder
    test_analyze_A1()

    n_ok = sum(ok for _, ok in RES)
    print(f"\n{n_ok}/{len(RES)} passed")
    sys.exit(0 if n_ok == len(RES) else 1)


def test_analyze_A1():
    import analyze_main_A1 as am
    from compile_corpus import cp
    tmp = Path(tempfile.mkdtemp(prefix="p4_a1_test_", dir=Path(__file__).resolve().parents[1] / "scratch"))
    try:
        am.MAIN = tmp
        name = "confirm_synth"
        s, a1 = tmp / "confirm" / name / "SEALED", tmp / "confirm" / name / "SEALED_A1"
        s.mkdir(parents=True)
        ids = [f"c{i}" for i in range(8)]
        papers = {c: f"p{i % 4}" for i, c in enumerate(ids)}
        with open(s / "claims_results.jsonl", "w") as f:
            for i, c in enumerate(ids):
                opt = dict(x="amyloid_cortical_composite_suvr", y="tau_temporal_metaroi_suvr", e=50.0,
                           chunks=[dict(chunk="HABS_HD|AV1451", failed=False, p=0.001, n=200)])
                f.write(json.dumps(dict(claim_id=c, ok=True, paper_id=papers[c], family="F-R2", form="M-sub",
                                        evidence="interaction_reported" if i % 2 else "subgroup_only", sources=["ADNI"],
                                        instrument_equivalent=True, x_code="amyloid_pet", y_code="tau_pet",
                                        ev={"R2": dict(e=50.0, options=[opt])})) + "\n")
        disc = {c: bool(i % 3) for i, c in enumerate(ids)}
        fam = {"F-R2": dict(discovered=disc, t_depth=10.0, m=len(ids), discoveries=sum(disc.values())),
               "F-ME": dict(discovered={c: True for c in ids})}
        json.dump(dict(families=fam, verdicts={c: {"R2": "replicated"} for c in ids}), open(s / "families_verdicts.json", "w"))
        # f4: claim c0 binary (not reweighted), c1 all chunks failed (A1.2), c2 / c3 reweighted, c4 not discovered
        G = "NH_Black"
        rw = lambda b, k: dict(unweighted=dict(b=b, se=0.05), reweighted=dict(b=b, se=0.05), chunks=k)  # noqa: E731
        f4b = [dict(claim_id="c0", ok=True, e={G: 1e6}, reweight={G: dict(not_reweighted=True)}, eb_fail=0),
               dict(claim_id="c1", ok=True, e={G: 1e6}, reweight={G: dict(unweighted=dict(b=None, se=None),
                                                                           reweighted=dict(b=None, se=None), chunks=0)}, eb_fail=3),
               dict(claim_id="c2", ok=True, e={G: 1e6}, reweight={G: rw(0.3, 2)}, eb_fail=1),
               dict(claim_id="c3", ok=True, e={G: 1e6}, reweight={G: rw(0.01, 1)}, eb_fail=0),
               dict(claim_id="c4", ok=True, e={G: 1.0}, reweight={G: rw(0.3, 1)}, eb_fail=0)]
        f4a = [dict(claim_id=c, ok=True, eligible={G: True}, e_G={G: [1e6, 1.0]}, e_W={G: [1e6, 1e6]}) for c in ids[:5]]
        tr = "PI2620"
        f4c = [dict(claim_id="c0", ok=True, eb_fail=2, by_tracer={tr: dict(role="primary", e={G: 1e6}, e_adj={G: 1e6},
                    reweight={G: rw(0.3, 0)}, reweight_adj={G: dict(unweighted=dict(b=None, se=None), reweighted=dict(b=None, se=None), chunks=0)})}),
               dict(claim_id="c1", ok=True, eb_fail=0, by_tracer={tr: dict(role="primary", e={G: 1e6}, e_adj={G: 1e6},
                    reweight={G: rw(0.3, 1)}, reweight_adj={G: rw(0.3, 1)})})]
        json.dump(dict(f4a=f4a, f4b=f4b, f4c=f4c, groups=[G], ref="NH_White", subsamples=2), open(s / "f4.json", "w"))
        # power: missing SEALED_A1 -> refused
        try:
            am.load(name)
            check("analyze_main_A1 refuses without SEALED_A1/power.jsonl", False)
        except FileNotFoundError:
            check("analyze_main_A1 refuses without SEALED_A1/power.jsonl", True)
        a1.mkdir()
        P = {str(t): [0.2, 0.4, 0.6, 0.8, 0.9] for t in (10.0, 100.0)}
        (s / "power.jsonl").write_text("".join(json.dumps(dict(claim_id=c, ok=True, usable=True, no_adni=False, me_std=0.0,
                                                                  P={k: [0.0] * 5 for k in P}, P_primary=P)) + "\n" for c in ids))
        (a1 / "power.jsonl").write_text("".join(json.dumps(dict(claim_id=c, ok=True, usable=True, no_adni=False, me_std=0.3,
                                                                   P=P, P_primary=P)) + "\n" for c in ids))
        D = am.load(name + "/SEALED")
        check("analyze_main_A1 takes P_i from SEALED_A1, not SEALED", D["power"]["c0"]["me_std"] == 0.3)
        txt, status = am.analyze(name, "none", {})
        check("A1.2 F4b: binary and all-chunks-failed claims labelled not reweighted",
              "not reweighted: binary outcomes 1, no chunk reweighted (A1.2) 1" in txt)
        check("A1.2 F4b: persistence denominator = reweighted discoveries only", f"persisting after reweighting {cp(1, 2)}" in txt)
        check("A1.2 F4c: all-chunks-failed adjusted discovery labelled, denominator excludes it",
              "not reweighted (no chunk reweighted, A1.2) 1" in txt and f"after reweighting {cp(1, 1)}" in txt)
        check("A1.2: failed balancing chunks counted", "F4b 4, F4c 2" in txt)
        check("status dict carries entry counts only", all(not isinstance(v, (float,)) for v in status.values()))
        sys_argv = sys.argv
        sys.argv = ["analyze_main_A1.py", "--label", name, "--claims-run", "none", "--sealed"]
        am.main()
        check("analysis written to SEALED_A1 only", (a1 / "analysis.txt").exists() and not (s / "analysis.txt").exists())
        try:
            am.main()
            check("SEALED_A1/analysis.txt written once", False)
        except SystemExit:
            check("SEALED_A1/analysis.txt written once", True)
        sys.argv = sys_argv
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
