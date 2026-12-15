#!/usr/bin/env python3
"""Tests for run_confirm.py and analyze_main.py on SYNTHETIC data only (outputs under main/scratch/test_confirm/,
removed afterwards). usage: python -B test_run_confirm.py"""
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_confirm as rc  # noqa: E402
import analyze_main as am  # noqa: E402
from test_p4_core import synth, ann, COLS  # noqa: E402

pc, ep = rc.pc, rc.ep
warnings.simplefilter("ignore")
RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {info}")


def synth_df(seed=3):
    df = synth(n=6000, seed=seed, inter=0.6)
    rng = np.random.default_rng(seed)
    df["cohort"] = rng.choice(["HABS_HD", "ADNI", "SCAN"], len(df))
    df["race_ethnicity"] = rng.choice(["NH_White", "NH_Black", "Hispanic"], len(df), p=[0.5, 0.25, 0.25])
    df["female"] = df.sex.eq("Female").astype(float)
    df["dx_mci"] = df.diagnosis.eq("MCI").astype(float)
    df["dx_dementia"] = df.diagnosis.eq("Dementia").astype(float)
    return df


def main():
    # gate
    check("gate: D is a rehearsal", rc.gate(["D"]) == "rehearsal")
    for roles in (["C1"], ["C1", "C2", "E"], ["D", "C1"]):
        try:
            rc.gate(roles)
            ok = False
        except SystemExit as e:
            ok = True
            msg = str(e)
        check(f"gate refuses {roles} without the freeze", ok, msg[:70])
    # entropy balancing
    rng = np.random.default_rng(1)
    Xw = np.column_stack([rng.normal(70, 6, 500), rng.random(500) < 0.6, rng.normal(14, 3, 500)]).astype(float)
    target = np.array([74.0, 0.45, 12.5])
    w = rc.entropy_weights(Xw, target)
    check("entropy balancing matches the target means", w is not None and np.allclose(w @ Xw, target, atol=1e-3), str(w @ Xw if w is not None else None))
    # pipeline pieces on synthetic data
    rc.DF = synth_df()
    cl = []
    for k, a in enumerate([ann(), ann(stronger_in="men"), ann(form="M-null", stronger_in=None, evidence="null_test"),
                           ann(modifier="age", modifier_type="continuous", modifier_text="age", stronger_in="older age"),
                           ann(outcome="progression", outcome_text="progression")]):
        rec = pc.compile_claim(a, COLS)
        rec["id"] = f"c{k}"
        cl.append(dict(claim_id=f"c{k}", paper_id=f"p{k // 2}", family=a["modifier"], form=a["form"], evidence=a["evidence"],
                       sources=["ADNI"] if k == 1 else [], instrument_equivalent=True, x_code=a["exposure"], y_code=a["outcome"], rec=rec))
    rc.CLAIMS = cl
    res = [rc._exec_one(i) for i in range(len(cl))]
    check("execute: no exception", all(r["ok"] for r in res), str([r.get("error") for r in res if not r["ok"]]))
    check("execute: source cohort excluded", "ADNI" not in res[1]["cohorts_tested"] and "ADNI" in res[0]["cohorts_tested"])
    check("execute: group share recorded for a binary modifier", res[0]["group_share"] and
          all(0 < v["named_share"] < 1 for v in res[0]["group_share"].values()))
    fam = rc.families(cl, res)
    check("e-BH families: F-R2 / F-ME / F-null sizes", (fam["F-R2"]["m"], fam["F-ME"]["m"], fam["F-null"]["m"]) == (4, 4, 1),
          str({k: v["m"] for k, v in fam.items()}))
    check("e-BH depth threshold t = m / (q R)", abs(fam["F-R2"]["t_depth"] - 4 / (0.1 * max(fam["F-R2"]["discoveries"], 1))) < 1e-9)
    ver = rc.verdicts_all(cl, res, fam)
    check("verdicts for every claim", len(ver) == 5 and "M-null" in ver["c2"] and "R2" in ver["c0"])
    pw = rc._power_one((0, [10.0, 100.0, fam["F-R2"]["t_depth"]], 60, False))
    check("power: P on the r grid at every threshold", pw["ok"] and pw["usable"] and len(pw["P"]["10.0"]) == 5
          and len(pw["P_primary"]["100.0"]) == 5, str(pw.get("error")))
    pwb = rc._power_one((4, [10.0], 40, False))
    check("power: binary-outcome claim runs", pwb["ok"], str(pwb.get("error")))
    rc.F4_SUBSAMPLES = 20
    f4a = [rc._f4a_one((i,)) for i in range(len(cl))]
    check("F4a: no exception", all(r["ok"] for r in f4a), str([r.get("error") for r in f4a if not r["ok"]]))
    check("F4a: eligible in both groups with 20 subsamples (both strata)", f4a[0]["eligible"].get("NH_Black")
          and len(f4a[0]["e_W"]["Hispanic"]) == 20 and len(f4a[0]["e_G"]["Hispanic"]) == 20)
    check("D26.1: the larger stratum is subsampled (NH_White larger here)", f4a[0]["subsampled"]["ref"] > 0, str(f4a[0]["subsampled"]))
    # D26.5: race-contrast rows (no claim-modifier frame); the smaller stratum (G here) is not subsampled -> its e equals
    # the executor on that stratum, min over options
    d = rc.DF[rc.DF.race_ethnicity.eq("NH_Black")]
    opts_e = []
    for spx in cl[0]["rec"]["readings"]["ME"]:
        spx = dict(spx, frame=None)
        e_ = 1.0
        for ch, g in d.groupby(pc.chunk(spx, d)):
            if len(g) >= 30 and pc.sample(spx, g)["eligible"]:
                r_ = pc.execute(spx, g)
                e_ *= float(rc.ev.e_mixlr(r_["p"], r_["n"]))
        opts_e.append(e_)
    eg0 = f4a[0]["e_G"]["NH_Black"]
    check("F4a within-G e (smaller stratum, not subsampled) equals the executor", max(eg0) == min(eg0)
          and abs(eg0[0] - min(opts_e)) <= 1e-8 * max(1, min(opts_e)), f"{eg0[0]:.4g} vs {min(opts_e):.4g}")
    f4b = [rc._f4b_one((i,)) for i in range(len(cl))]
    check("F4b: no exception", all(r["ok"] for r in f4b), str([r.get("error") for r in f4b if not r["ok"]]))
    check("F4b: reweighted and unweighted differences present", f4b[0]["reweight"]["NH_Black"]["reweighted"]["b"] is not None)
    check("D26.6: binary-outcome main effect in F4b, labelled not reweighted", "NH_Black" in f4b[4]["e"]
          and f4b[4]["reweight"]["NH_Black"].get("not_reweighted") is True, str(f4b[4].get("reweight", {}).get("NH_Black")))
    # F4c with a synthetic choroid column (HABS_HD PI-2620 rows)
    rc.DF["tau_tracer"] = np.where(rc.DF.cohort.eq("HABS_HD"), "PI2620", rc.DF["tau_tracer"])   # ADNI / SCAN keep AV1451 / MK6240
    rc.DF["tau_choroid_plexus_suvr"] = np.random.default_rng(9).normal(1.0, 0.1, len(rc.DF))
    f4c = [rc._f4c_one((i,)) for i in range(len(cl))]
    bt = f4c[0]["by_tracer"].get("PI2620", {})
    check("F4c: PI-2620 primary, both e-values and both reweightings", all(r["ok"] for r in f4c) and bt.get("role") == "primary"
          and "NH_Black" in bt.get("e", {}) and "NH_Black" in bt.get("e_adj", {}) and bt["reweight_adj"]["NH_Black"]["chunks"] >= 1,
          str([r.get("error") for r in f4c if not r["ok"]]))
    check("F4c: descriptive tracers present", any(f4c[0]["by_tracer"].get(tr, {}).get("role") == "descriptive" for tr in ("MK6240", "AV1451")),
          str(list(f4c[0]["by_tracer"])))
    # analyze_main on these outputs
    out = rc.MAIN / "confirm" / "_test_synth" / "SEALED"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "claims_results.jsonl", "w") as f:
        for c, r in zip(cl, res):
            f.write(json.dumps(dict(r, paper_id=c["paper_id"], family=c["family"], form=c["form"], evidence=c["evidence"],
                                    sources=c["sources"], instrument_equivalent=c["instrument_equivalent"],
                                    x_code=c["x_code"], y_code=c["y_code"]), default=float) + "\n")
    json.dump(dict(families=fam, verdicts=ver), open(out / "families_verdicts.json", "w"), default=float)
    pws = [rc._power_one((i, [10.0, 100.0, fam["F-R2"]["t_depth"]], 60, False)) for i in (0, 1, 3, 4)]
    with open(out / "power.jsonl", "w") as f:
        for r in pws:
            f.write(json.dumps(r, default=float) + "\n")
    json.dump(dict(f4a=f4a, f4b=f4b, f4c=f4c, groups=rc.F4_GROUPS, ref=rc.F4_REF, subsamples=20), open(out / "f4.json", "w"), default=float)
    txt, status = am.analyze("_test_synth", "full_q38_v1.1", {})
    check("analyze_main: E1, E2, E3, sensitivities and F4 computed", status["E1"]["claims"] >= 1 and status.get("E2") == "computed"
          and "F4a NH_Black" in status and "F4c PI2620 NH_Black" in status and any(k.startswith("sens:") for k in status), str(status)[:300])
    check("analyze_main: interp_P exact at a stored threshold", np.allclose(am.interp_P(pws[0]["P"], 10.0), pws[0]["P"]["10.0"]))
    shutil.rmtree(rc.MAIN / "confirm" / "_test_synth")
    bad = [n for n, ok in RES if not ok]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
