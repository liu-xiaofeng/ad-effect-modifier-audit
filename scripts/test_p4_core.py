#!/usr/bin/env python3
"""Unit tests for main/engine/p4_core.py on SYNTHETIC data only (no cohort data are read).
usage: python -B test_p4_core.py   -> prints one line per test and 'ALL PASS' / failures."""
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import p4_core as pc  # noqa: E402

tc = pc.tc
warnings.simplefilter("ignore")
RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {info}")


def synth(n=1200, seed=1, inter=0.0, inter_cont=0.0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "person_code": [f"S{i}" for i in range(n)],
        "cohort": r.choice(["ADNI", "HABS_HD"], n),
        "amyloid_tracer": r.choice(["AV45", "FBB"], n),
        "tau_tracer": r.choice(["AV1451", "MK6240"], n),
        "sex": r.choice(["Female", "Male"], n),
        "age": r.normal(72, 7, n),
        "education_years": r.normal(15, 3, n).round(),
        "diagnosis": r.choice(["CN", "MCI", "Dementia"], n, p=[0.6, 0.28, 0.12]),
    })
    df["apoe4_count"] = r.choice([0, 1, 2], n, p=[0.6, 0.32, 0.08]).astype(float)
    df["apoe4_carrier"] = (df.apoe4_count >= 1).astype(float)
    amy = np.exp(r.normal(0.15, 0.2, n))
    df["amyloid_cortical_composite_suvr"] = amy
    f = df.sex.eq("Female").to_numpy().astype(float)
    za = (amy - amy.mean()) / amy.std()
    zage = (df.age - df.age.mean()).to_numpy() / df.age.std()
    tau = 1.1 + 0.08 * za + inter * 0.08 * za * f + inter_cont * 0.08 * za * zage + r.normal(0, 0.1, n)
    df["tau_temporal_metaroi_suvr"] = np.abs(tau) + 0.5
    df["mmse"] = np.clip(28 - 1.0 * (tau - 1.1) * 10 + r.normal(0, 1.5, n), 0, 30).round()
    df["cdr_sb"] = np.clip(0.5 + 1.0 * (tau - 1.1) * 10 + r.normal(0, 1, n), 0, 18).round(1)
    df["hippocampus_icv_ratio"] = 5 - 0.2 * za + r.normal(0, 0.3, n)
    lin = -1 + 0.6 * za
    df["progressed_to_worse_diagnosis"] = (r.random(n) < 1 / (1 + np.exp(-lin))).astype(float)
    return df


COLS = ["person_code", "cohort", "amyloid_tracer", "tau_tracer", "sex", "age", "education_years", "diagnosis",
        "apoe4_count", "apoe4_carrier", "amyloid_cortical_composite_suvr", "tau_temporal_metaroi_suvr",
        "tau_suvr_entorhinal", "mmse", "cdr_sb", "hippocampus_icv_ratio", "hippocampus_volume_mm3",
        "progressed_to_worse_diagnosis", "mmse_slope_per_year", "cdr_sb_slope_per_year", "adas_cog13",
        "adas_cog13_slope_per_year"]


def ann(**k):
    base = dict(form="M-sub", modifier="sex", modifier_text="women vs men", modifier_type="subgroups",
                exposure="amyloid_pet", exposure_text="global amyloid burden", outcome="tau_pet",
                outcome_text="temporal tau", stronger_in="women", xy_direction="harmful", evidence="interaction_reported")
    base.update(k)
    return base


def main():
    df = synth()
    # 1. identity with the frozen snapshot compiler / executor (binary modifier, raw scale, no adjustment)
    rec = pc.compile_claim(ann(), COLS)
    check("compile ok", rec["status"] == "ok", rec.get("why"))
    r2 = [s for s in rec["readings"]["R2"] if s["scale"] == "raw"][0]
    gold = tc.compile_record({"type": "modification", "exposure": {"column": "amyloid_cortical_composite_suvr", "direction": "higher"},
                              "outcome": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"},
                              "modifier": {"subgroup": "female"}, "stronger_in": "inside"}, "A1", COLS)
    p_tc, p_p4 = tc.execute(gold, df)["p"], pc.execute(r2, df, cov="nonrobust")["p"]
    check("R2 == frozen snapshot modification test", abs(p_tc - p_p4) < 1e-12, f"{p_tc:.6g} vs {p_p4:.6g}")
    r1 = [s for s in rec["readings"]["R1"] if s["scale"] == "raw"][0]
    g1 = tc.compile_record({"type": "association", "exposure": {"column": "amyloid_cortical_composite_suvr", "direction": "higher"},
                            "outcome": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"},
                            "population": {"subgroup": "female"}}, "A1", COLS)
    check("R1 == frozen snapshot association in population", abs(tc.execute(g1, df)["p"] - pc.execute(r1, df, cov="nonrobust")["p"]) < 1e-12)
    me = [s for s in rec["readings"]["ME"] if s["scale"] == "raw"][0]
    g0 = tc.compile_record({"type": "association", "exposure": {"column": "amyloid_cortical_composite_suvr", "direction": "higher"},
                            "outcome": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"}}, "A1", COLS)
    check("ME == frozen snapshot association (no missing M)", abs(tc.execute(g0, df)["p"] - pc.execute(me, df, cov="nonrobust")["p"]) < 1e-12)
    check("scale reading present for SUVR outcome", {s["scale"] for s in rec["readings"]["R2"]} == {"raw", "log"})

    # 2. planted interaction: detected in the claimed direction, not in the flipped one
    dfi = synth(inter=1.0, seed=2)
    p_true = pc.execute(r2, dfi)["p"]
    flip = dict(r2, h1=-r2["h1"], side=-r2["side"])
    check("planted interaction detected", p_true < 1e-4, f"p {p_true:.2g}")
    check("flipped claim not supported", pc.execute(flip, dfi)["p"] > 0.99)
    rec_m = pc.compile_claim(ann(stronger_in="men"), COLS)
    sm_ = [s for s in rec_m["readings"]["R2"] if s["scale"] == "raw"][0]
    check("stronger_in men -> opposite h1", sm_["h1"] == -r2["h1"])

    # 3. polarity owned by the system
    for y, oc, d, want in [("mmse", "cog_global", "harmful", -1), ("cdr_sb", "cog_global", "harmful", 1),
                           ("mmse", "cog_global", "protective", 1)]:
        rr = pc.compile_claim(ann(outcome=oc, outcome_text=y.upper() if y == "mmse" else "CDR-SB", xy_direction=d), COLS)
        s = rr["readings"]["R2"][0]
        check(f"polarity {y} {d}", s["y"] == y and s["s"] == want, f"s {s['s']}")
    rr = pc.compile_claim(ann(exposure="mri_hippocampus", exposure_text="hippocampal volume", outcome="cog_global",
                              outcome_text="MMSE", xy_direction="unclear"), COLS)
    check("default direction (hippocampus protective on MMSE)", rr["status"] == "ok" and rr["readings"]["R2"][0]["s"] == 1
          and rr["direction_source"] == "system_default")
    rr = pc.compile_claim(ann(exposure="sex", exposure_text="sex", modifier="amyloid", modifier_text="A+ vs A-",
                              stronger_in="amyloid-positive", xy_direction="worse in women"), COLS)
    s = rr["readings"]["R2"][0]
    check("group X: worse in women -> female, +", s["x"][0] == "grp" and s["x"][1] == "female" and s["s"] == 1
          and s["mod"]["base"] == "amyloid_positive" and s["side"] == 1)
    rr = pc.compile_claim(ann(stronger_in="APOE e4 non-carriers", modifier="apoe4", modifier_text="carriers vs non-carriers"), COLS)
    check("non-carrier parsed as complement", rr["readings"]["R2"][0]["side"] == -1)
    for fam, txt, want in [("amyloid", "amyloid-positive", 1), ("amyloid", "A\u03b2-positive", 1), ("amyloid", "amyloid-negative", -1),
                           ("amyloid", "A-", -1), ("amyloid", "A+", 1), ("apoe4", "\u03b54-positive", 1), ("apoe4", "\u03b54-", -1),
                           ("apoe4", "APOE4 carriers", 1), ("apoe4", "e4 negative", -1), ("sex", "females", 1), ("sex", "males", -1)]:
        rq = pc.compile_claim(ann(modifier=fam, stronger_in=txt), COLS)
        check(f"side parse {fam} {txt!r}", rq["status"] == "ok" and rq["readings"]["R2"][0]["side"] == want, str(rq.get("why")))
    rr = pc.compile_claim(ann(xy_direction="unclear", exposure="sex", exposure_text="sex", modifier="amyloid", stronger_in="A+"), COLS)
    check("sex X with unclear direction -> untestable", rr["status"] == "untestable", rr["why"])
    rr = pc.compile_claim(ann(outcome="cog_domain_change", outcome_text="memory decline"), COLS)
    check("hook concept -> untestable no_column", rr["why"] == "no_column:cog_domain_change")
    rr = pc.compile_claim(ann(exposure="tau_pet", exposure_text="entorhinal tau", outcome="cog_global", outcome_text="MMSE"), COLS)
    check("ROI text rule", rr["readings"]["R2"][0]["x"][1] == "tau_suvr_entorhinal")
    rr = pc.compile_claim(ann(outcome="cog_global", outcome_text="cognition"), COLS)
    check("unspecified cognition -> 3 options", len({s["y"] for s in rr["readings"]["R2"]}) == 3)

    # 4. continuous modifier
    dfc = synth(inter_cont=1.0, seed=3)
    rc = pc.compile_claim(ann(modifier="age", modifier_type="continuous", modifier_text="age", stronger_in="older age"), COLS)
    sc = [s for s in rc["readings"]["R2"] if s["scale"] == "raw"][0]
    check("age without cut -> continuous", sc["mod"]["kind"] == "continuous" and "R1" not in rc["readings"])
    check("continuous interaction detected", pc.execute(sc, dfc)["p"] < 1e-4)
    rc2 = pc.compile_claim(ann(modifier="age", modifier_text="aged >= 75 vs < 75", stronger_in="older (>= 75)"), COLS)
    check("age with cut -> age_at_least 75", rc2["readings"]["R2"][0]["mod"] == dict(kind="binary", base="age_at_least", value=75.0))

    # 5. multi-level modifier (clinical stage)
    rl = pc.compile_claim(ann(modifier="clinical_stage", modifier_text="dementia vs MCI", stronger_in="dementia",
                              outcome="cog_global", outcome_text="MMSE"), COLS)
    sl = rl["readings"]["R2"][0]
    check("levels: inside Dementia vs MCI", sl["mod"]["inside"] == ["Dementia"] and sl["mod"]["versus"] == ["MCI"])
    n_exp = int(df.diagnosis.isin(["MCI", "Dementia"]).sum())
    check("levels: sample restricted to named levels", pc.execute(sl, df)["n"] == n_exp, f"{pc.execute(sl, df)['n']} vs {n_exp}")
    rl2 = pc.compile_claim(ann(modifier="clinical_stage", modifier_text="across CU, MCI and dementia", stronger_in="MCI",
                               outcome="cog_global", outcome_text="MMSE"), COLS)
    s2 = rl2["readings"]["R2"][0]["mod"]
    check("levels: single named level vs complement", s2["inside"] == ["MCI"] and s2["versus"] in (None, ["CN", "Dementia"]), str(s2))
    rl3 = pc.compile_claim(ann(modifier="clinical_stage", modifier_text="cognitively unimpaired vs impaired",
                               stronger_in="cognitively impaired", outcome="cog_global", outcome_text="MMSE"), COLS)
    check("levels: impaired = MCI + Dementia; unimpaired not impaired",
          rl3["readings"]["R2"][0]["mod"]["inside"] == ["Dementia", "MCI"] and rl3["readings"]["R2"][0]["mod"]["versus"] == ["CN"])
    me_l = [s for s in rl["readings"]["ME"]][0]
    check("ME on the R2 sample (levels)", pc.execute(me_l, df)["n"] == pc.execute(sl, df)["n"])
    rx = pc.compile_claim(ann(exposure="diagnosis", exposure_text="AD dementia vs CN", xy_direction="worse in AD dementia",
                              modifier="sex", stronger_in="women"), COLS)
    check("levels X: worse in dementia vs CN", rx["readings"]["R2"][0]["x"][2] == ("Dementia",) and rx["readings"]["R2"][0]["x"][3] == ("CN",),
          str(rx["readings"]["R2"][0]["x"]))

    # 6. equivalence (M-null) and pooled TOST
    rn = pc.compile_claim(ann(form="M-null", stronger_in=None, evidence="null_similar", xy_direction="unclear"), COLS)
    check("M-null -> EQ + ME + R2pm", set(rn["readings"]) == {"EQ", "ME", "R2pm"}, str(set(rn["readings"])))
    big = synth(n=20000, seed=4)
    e0 = pc.pooled_equivalence([pc.execute(rn["readings"]["EQ"][0], big)], rn["readings"]["EQ"][0])
    check("no interaction, n 20000 -> TOST bounded", e0["verdict"] == "no_modification", f"b {e0['b']:.3f}")
    bigi = synth(n=20000, seed=5, inter=3.0)
    e1 = pc.pooled_equivalence([pc.execute(rn["readings"]["EQ"][0], bigi)], rn["readings"]["EQ"][0])
    check("strong interaction -> TOST not bounded", e1["verdict"] == "not_bounded", f"b {e1['b']:.3f}")

    # 7. binary outcome, chunking, eligibility pairing, evaluate()
    rb = pc.compile_claim(ann(outcome="progression", outcome_text="progression"), COLS)
    sb = rb["readings"]["R2"][0]
    check("binary outcome -> logistic, no log reading", sb["y_mode"] == "binary" and len(rb["readings"]["R2"]) == 1)
    check("binary executes", 0 <= pc.execute(sb, df)["p"] <= 1)
    rca = pc.compile_claim(ann(modifier="amyloid", modifier_type="continuous", modifier_text="amyloid burden",
                               stronger_in="higher amyloid", exposure="tau_pet", exposure_text="tau",
                               outcome="cog_global", outcome_text="MMSE"), COLS)
    lab = pc.chunk(rca["readings"]["R2"][0], df)
    check("continuous amyloid modifier -> amyloid tracer in chunk", lab.dropna().str.contains("amy:").all() and lab.dropna().str.contains("tau:").all())
    ev_ = pc.evaluate(rec, dfi, exclude_cohorts=["ADNI"])
    ch = {c["chunk"].split("|")[0] for o in ev_["R2"]["options"] for c in o["chunks"]}
    check("evaluate excludes source cohort", ch == {"HABS_HD"}, str(ch))
    check("evaluate: claim e = min over options", ev_["R2"]["e"] == min(o["e"] for o in ev_["R2"]["options"]))
    small = df[df.cohort.eq("ADNI")].head(40).copy()
    small.loc[small.index[:35], "sex"] = "Female"
    check("ME eligibility follows R2 group-size rule", pc.sample(me, small)["eligible"] == pc.sample(r2, small)["eligible"] == False)
    # 8. HC3 option runs and differs
    h = pc.execute(r2, dfi, cov="HC3")
    check("HC3 option", math.isfinite(h["p"]))

    # 9. D1: HC3 is the default variance; fast_ols reproduces both estimators
    import statsmodels.api as sm
    t2 = pc.table(r2, dfi)
    y_, X_, _, col_, or_ = pc.design(r2, t2)
    f3 = sm.OLS(y_, X_).fit(cov_type="HC3")
    check("D1: default execute uses HC3", abs(pc.execute(r2, dfi)["se"] - float(f3.bse[col_])) < 1e-12)
    j = list(X_.columns).index(col_)
    for cv in ("HC3", "nonrobust"):
        pf = pc.fast_ols(X_.to_numpy(float), y_.to_numpy(float), j, or_, cov=cv)[0]
        check(f"fast_ols == execute ({cv})", abs(pf - pc.execute(r2, dfi, cov=cv)["p"]) < 1e-10)
    logit_rec = pc.compile_claim(ann(outcome="progression", outcome_text="progression"), COLS)["readings"]["R2"][0]
    check("logistic unaffected by cov switch", pc.execute(logit_rec, df, cov="HC3")["p"] == pc.execute(logit_rec, df, cov="nonrobust")["p"])
    # 10. standardised companions
    sme = pc.std_spec(me)
    tt = pc.table(sme, df)
    zx, zy = (tt.x0 - tt.x0.mean()) / tt.x0.std(), (tt.y - tt.y.mean()) / tt.y.std()
    check("eq_slope = standardised slope", abs(pc.execute(sme, df)["b"] - float(np.polyfit(zx, zy, 1)[0])) < 1e-10)
    check("std_spec(interaction) -> eq_interaction", pc.std_spec(r2)["kind"] == "eq_interaction")
    # 11. D5 / D6 verdicts with e-BH over a small family of claims
    strong = synth(n=3000, seed=11, inter=2.0)
    nullbig = synth(n=40000, seed=12)
    nullsmall = synth(n=400, seed=13)
    recs = [rec, rec, rec]
    evs = [pc.evaluate(r_, d_) for r_, d_ in zip(recs, (strong, nullbig, nullsmall))]
    fl = {f: pc.ebh_flags(evs, f) for f in ("R2", "ME")}
    V = [pc.verdicts(e_, {f: fl[f][i] for f in fl}) for i, e_ in enumerate(evs)]
    check("D6: planted interaction -> replicated", V[0]["R2"] == "replicated", str(V[0]))
    check("D6: no interaction, large n -> bounded small", V[1]["R2"] == "bounded_small", str(V[1]))
    check("D6: no interaction, small n -> inconclusive", V[2]["R2"] == "inconclusive", str(V[2]))
    check("D6: ME replicated where the main effect is real", V[1]["ME"] == "replicated", str(V[1]))
    bnd = evs[1]["R2"]["options"]
    check("bounded = every option's 90% CI inside +-0.15", all(-0.15 < o["std"]["lo90"] and o["std"]["hi90"] < 0.15 for o in bnd))
    nm = pc.compile_claim(ann(form="M-null", stronger_in=None, evidence="null_similar"), COLS)
    evn = [pc.evaluate(nm, d_) for d_ in (strong, nullbig, nullsmall)]
    fln = pc.ebh_flags(evn, "R2pm")
    Vn = [pc.verdicts(e_, {"R2pm": fln[i], "ME": None}) for i, e_ in enumerate(evn)]
    check("D5: strong interaction -> modification found", Vn[0]["M-null"] == "modification_found", str(Vn[0]))
    check("D5: none, large n -> no modification supported", Vn[1]["M-null"] == "no_modification_supported", str(Vn[1]))
    check("D5: none, small n -> inconclusive", Vn[2]["M-null"] == "inconclusive", str(Vn[2]))
    check("R2pm e = mean of the two directions", abs(evn[0]["R2pm"]["e"] - (evn[0]["R2pm"]["e_plus"] + evn[0]["R2pm"]["e_minus"]) / 2) < 1e-9 * max(1, evn[0]["R2pm"]["e"]))
    check("ebh_flags: None for an untestable claim", pc.ebh_flags([evs[0], {}], "R2")[1] is None)
    bl = pc.compile_claim(ann(outcome="progression", outcome_text="progression"), COLS)
    check("binary margin = log 1.5", abs(pc.margin(bl["readings"]["R2"][0]) - math.log(1.5)) < 1e-12)
    # 12. D3 sensitivity adjustment set drops X / M recodings
    pc.CONFIG["adjust"] = pc.ADJUST_SENS
    ra = pc.compile_claim(ann(), COLS)["readings"]["R2"][0]
    rb_ = pc.compile_claim(ann(modifier="age", modifier_text="age >= 75 vs < 75", stronger_in="older (>= 75)"), COLS)["readings"]["R2"][0]
    pc.CONFIG["adjust"] = ()
    check("adjust set: M = sex drops sex", ra["adjust"] == ["age", "education_years"], str(ra["adjust"]))
    check("adjust set: M = age cut drops age", rb_["adjust"] == ["education_years", "sex"], str(rb_["adjust"]))
    check("adjusted reading executes", math.isfinite(pc.execute(ra, df)["p"]))

    # 13. record amendment 1: D13 / D14 / D16, FDG change rule, positive-by-definition
    C2 = COLS + ["executive_score", "memory_score", "bmi", "sleep_hours", "fdg_metaroi_suvr", "fdg_metaroi_suvr_slope_per_year",
                 "cortical_gm_icv_ratio", "thickness_ad_signature_mm"]
    dx = synth(n=1500, seed=31)
    dx["cohort"] = np.where(np.arange(len(dx)) % 3 == 0, "A4LEARN", dx["cohort"])
    rng = np.random.default_rng(5)
    dx["executive_score"] = rng.normal(size=len(dx))
    dx["bmi"] = rng.normal(27, 4, len(dx))
    re_ = pc.compile_claim(ann(outcome="cog_domain", outcome_text="executive function"), C2)
    lab = pc.chunk(re_["readings"]["R2"][0], dx)
    check("D14: A4 chunks excluded for executive_score", lab[dx.cohort.eq("A4LEARN")].isna().all() and lab[dx.cohort.ne("A4LEARN")].notna().any())
    rps = pc.compile_claim(ann(outcome="cog_domain", outcome_text="processing speed (digit symbol)"), C2)
    check("processing speed is not mapped to executive_score", rps["status"] == "untestable", str(rps.get("why")))
    rb1 = pc.compile_claim(ann(outcome="vascular_metabolic", outcome_text="higher BMI", xy_direction="harmful"), C2)
    rb2 = pc.compile_claim(ann(outcome="vascular_metabolic", outcome_text="BMI", xy_direction="harmful"), C2)
    rb3 = pc.compile_claim(ann(outcome="vascular_metabolic", outcome_text="lower body mass index", xy_direction="harmful"), C2)
    check("D16: 'higher BMI' compiles from words", rb1["status"] == "ok" and rb1["direction_source"] == "raw_words" and rb1["readings"]["R2"][0]["s"] == 1)
    check("D16: 'lower BMI' -> negative sign", rb3["status"] == "ok" and rb3["readings"]["R2"][0]["s"] == -1)
    check("D16: 'BMI' without a direction word -> untestable polarity", rb2["why"] == "no_polarity:bmi", str(rb2.get("why")))
    rgx = pc.compile_claim(ann(exposure="sex", exposure_text="sex", modifier="amyloid", stronger_in="A+", outcome="neuropsychiatric_sleep",
                               outcome_text="shorter sleep", xy_direction="worse in women"), C2)
    check("D16: group X + 'shorter sleep in women' -> female, negative", rgx["status"] == "ok" and rgx["readings"]["R2"][0]["s"] == -1, str(rgx.get("why")))
    rf = pc.compile_claim(ann(exposure="fdg_pet", exposure_text="FDG metabolism", outcome="fdg_pet", outcome_text="annual FDG decline",
                              xy_direction="harmful"), C2)
    rf2 = pc.compile_claim(ann(outcome="fdg_pet", outcome_text="longitudinal decline in FDG metabolism"), C2)
    check("FDG change rule -> fdg slope", rf2["status"] == "ok" and rf2["readings"]["R2"][0]["y"] == "fdg_metaroi_suvr_slope_per_year", str(rf2.get("why")))
    rf3 = pc.compile_claim(ann(outcome="fdg_pet", outcome_text="cerebral metabolic rate of glucose"), C2)
    check("FDG cross-sectional text stays cross-sectional", rf3["readings"]["R2"][0]["y"] == "fdg_metaroi_suvr")
    check("D13: amyloid -> tau, M sex is instrument-equivalent", pc.claim_instrument_equivalent(rec) is True)
    rm = pc.compile_claim(ann(exposure="tau_pet", exposure_text="tau", outcome="cog_domain", outcome_text="memory"), C2)
    check("D13: memory outcome is not instrument-equivalent", pc.claim_instrument_equivalent(rm) is False)
    rt = pc.compile_claim(ann(outcome="mri_structure_other", outcome_text="AD-signature cortical thickness"), C2 + ["ad_signature_icv_ratio"])
    check("D13: released thickness overrides the volume concept tag", rt["status"] == "ok" and pc.claim_instrument_equivalent(rt) is False, str(rt.get("why")))
    check("positive by definition: _icv_ratio and thickness", pc.positive_by_definition("cortical_gm_icv_ratio") and
          pc.positive_by_definition("thickness_ad_signature_mm") and not pc.positive_by_definition("wmh_tcv_pct"))

    # 14. D18: sample-size pooling for D5 / D6; e-values and e-BH unchanged (fixture frozen before the change)
    rows_ = [dict(b=0.2, se=0.1, n=100), dict(b=0.0, se=0.05, n=400), dict(b=0.1, se=0.2, n=50)]
    pn, pi_ = pc.pool(rows_), pc.pool(rows_, weights="iv")
    w_ = np.array([100, 400, 50.0]); b_ = np.array([0.2, 0.0, 0.1]); s_ = np.array([0.1, 0.05, 0.2])
    check("D18: n-weighted estimate", abs(pn["b"] - (w_ * b_).sum() / w_.sum()) < 1e-12)
    check("D18: var = sum(w^2 v) / (sum w)^2", abs(pn["se"] - np.sqrt((w_ ** 2 * s_ ** 2).sum()) / w_.sum()) < 1e-12)
    wi = 1 / s_ ** 2
    check("pool(weights='iv') = previous inverse-variance pooling", abs(pi_["b"] - (wi * b_).sum() / wi.sum()) < 1e-12
          and abs(pi_["se"] - 1 / np.sqrt(wi.sum())) < 1e-12)
    check("D18 is the default of pool()", pc.pool(rows_)["weights"] == "n")
    import json as _json
    fx = _json.load(open(Path(__file__).resolve().parent / "fixtures/evalues_before_D18.json"))
    recs_ = {"sub": pc.compile_claim(ann(), COLS),
             "cont": pc.compile_claim(ann(modifier="age", modifier_type="continuous", modifier_text="age", stronger_in="older age"), COLS),
             "lev": pc.compile_claim(ann(modifier="clinical_stage", modifier_text="dementia vs MCI", stronger_in="dementia",
                                         outcome="cog_global", outcome_text="MMSE"), COLS),
             "null": pc.compile_claim(ann(form="M-null", stronger_in=None, evidence="null_similar"), COLS)}
    data_ = {"a": synth(n=2500, seed=41, inter=1.0), "b": synth(n=2500, seed=42), "c": synth(n=600, seed=43)}
    same, evs_ = True, []
    for rk, r_ in recs_.items():
        for dk, d_ in data_.items():
            e_ = pc.evaluate(r_, d_, exclude_cohorts=())
            evs_.append(e_)
            ref = fx[f"{rk}|{dk}"]
            for f_ in ("R2", "R1", "ME", "R2pm"):
                got = e_[f_]["e"] if f_ in e_ else None
                if (got is None) != (ref[f_] is None) or (got is not None and abs(got - ref[f_]) > 1e-9 * max(1.0, abs(ref[f_]))):
                    same = False
                if f_ in e_ and [o["e"] for o in e_[f_]["options"]] != ref["opt_e"][f_]:
                    same = same and all(abs(a_ - b2) <= 1e-9 * max(1.0, abs(b2)) for a_, b2 in
                                        zip([o["e"] for o in e_[f_]["options"]], ref["opt_e"][f_]) if a_ is not None)
    check("D18: R2 / R1 / ME / R2pm e-values identical to the pre-D18 fixture", same)
    check("D18: e-BH flags identical to the pre-D18 fixture", all(pc.ebh_flags(evs_, f_) == fx["ebh"][f_] for f_ in ("R2", "R1", "ME", "R2pm")))

    # 15. D19 (binary outcomes: non-converged or SE > 2 logistic chunk fits left out of D5 / D6 pooling) and D9 (M-null)
    lr = [dict(b=0.1, se=0.3, n=200, logit=True, converged=True, chunk="c1"),
          dict(b=5.0, se=40.0, n=60, logit=True, converged=True, chunk="c2"),
          dict(b=0.2, se=0.5, n=80, logit=True, converged=False, chunk="c3"),
          dict(b=0.0, se=float("nan"), n=50, logit=True, converged=True, chunk="c4")]
    pr = pc.pool(lr)
    check("D19: SE > 2, non-converged and non-finite logistic fits excluded and counted",
          pr["n_excluded"] == 3 and set(pr["excluded"]) == {"c2", "c3", "c4"} and abs(pr["b"] - 0.1) < 1e-12 and pr["k"] == 1)
    check("D19 not applied to inverse-variance pooling (D7 unchanged)", pc.pool(lr, weights="iv").get("n_excluded") == 0)
    ols_rows = [dict(b=0.1, se=3.0, n=100, logit=False, converged=True, chunk="o1")]
    check("D19 does not touch OLS rows", pc.pool(ols_rows)["n_excluded"] == 0 and pc.pool(ols_rows)["k"] == 1)
    check("D19: all chunks excluded -> no estimate, counted", pc.pool(lr[1:])["b"] is None and pc.pool(lr[1:])["n_excluded"] == 3)
    rbin = pc.compile_claim(ann(outcome="progression", outcome_text="progression"), COLS)
    evb = pc.evaluate(rbin, synth(n=2500, seed=51))
    vb = pc.verdicts(evb, {"R2": False, "ME": True})
    check("D19: verdicts report excluded-chunk counts", "R2_excluded_chunks" in vb and "ME_excluded_fits" in vb, str(vb))
    exe = pc.execute(rbin["readings"]["R2"][0], synth(n=2500, seed=51))
    check("execute reports logit / converged flags (p unchanged)", exe["logit"] is True and exe["converged"] in (True, False))
    fam_ = dict(options=[dict(e=5.0, spec=rbin["readings"]["R2"][0], std=dict(b=0.0, lo90=-0.1, hi90=0.1)),
                         dict(e=3.0, spec=rbin["readings"]["R2"][0], std=dict(b=None, lo90=None, hi90=None))])
    check("D10 + D19: an option with every chunk excluded cannot be bounded", pc._bounded(fam_) is False)
    nm2 = pc.compile_claim(ann(form="M-null", stronger_in=None, evidence="null_similar"), COLS)
    evn2 = pc.evaluate(nm2, synth(n=40000, seed=12))
    v9 = pc.verdicts(evn2, {"R2pm": True, "ME": None})
    check("D9: M-null bounded + discovered -> no modification supported, trivial difference flagged",
          v9["M-null"] == "no_modification_supported" and v9["M-null_trivial_difference_detected"] is True, str(v9))

    # 16. D24d parser fixes
    def why(**k):
        return pc.compile_claim(ann(**k), COLS)
    check("D24d stronger_in_missing", why(stronger_in="")["why"] == "stronger_in_missing")
    check("D24d other_dementia_contrast", why(modifier="clinical_stage", modifier_text="AD vs DLB", stronger_in="AD",
                                               outcome="cog_global", outcome_text="MMSE")["why"] == "other_dementia_contrast")
    check("D24d apoe_non_e4_contrast (e2)", why(modifier="apoe4", stronger_in="\u03b52 carriers")["why"] == "apoe_non_e4_contrast")
    check("D24d apoe_non_e4_contrast (e3 without e4)", why(modifier="apoe4", stronger_in="\u03b53/\u03b53 homozygotes")["why"] == "apoe_non_e4_contrast")
    check("D24d e3/e4 heterozygotes still an e4 carrier group", why(modifier="apoe4", stronger_in="\u03b53/\u03b54 heterozygotes")["status"] == "ok")
    ml = why(modifier="age", modifier_text="midlife vs late life", stronger_in="midlife")
    check("D24d age: midlife = younger (continuous)", ml["status"] == "ok" and ml["readings"]["R2"][0]["mod"]["kind"] == "continuous"
          and ml["readings"]["R2"][0]["side"] == -1, str(ml.get("why")))
    ll = why(modifier="age", modifier_text="age", stronger_in="late-life")
    check("D24d age: late-life = older", ll["status"] == "ok" and ll["readings"]["R2"][0]["side"] == 1)
    p75 = why(modifier="age", modifier_text="by age group", stronger_in="75+")
    check("D24d age: '75+' -> age_at_least 75, inside", p75["status"] == "ok" and p75["readings"]["R2"][0]["mod"].get("value") == 75.0
          and p75["readings"]["R2"][0]["side"] == 1, str(p75.get("why")))
    TX = dict(exposure="tau_pet", exposure_text="tau", outcome="cog_global", outcome_text="MMSE")
    hb = why(modifier="amyloid", modifier_text="high vs low amyloid burden", stronger_in="high amyloid burden", **TX)
    check("D24d amyloid high burden -> median split, inside", hb["status"] == "ok" and hb["readings"]["R2"][0]["mod"]["kind"] == "median_split"
          and hb["readings"]["R2"][0]["side"] == 1, str(hb.get("why")))
    lb = why(modifier="amyloid", modifier_text="amyloid burden", stronger_in="lower amyloid load", **TX)
    check("D24d amyloid low load -> median split, complement", lb["status"] == "ok" and lb["readings"]["R2"][0]["side"] == -1)
    check("D24d amyloid stated cut-off -> not applicable", why(modifier="amyloid", stronger_in="Centiloid > 40", **TX)["why"] == "amyloid_cutoff_not_applicable")
    check("D24d amyloid positivity unchanged", why(modifier="amyloid", stronger_in="amyloid-positive")["readings"]["R2"][0]["mod"]["base"] == "amyloid_positive")
    tm = pc.table(hb["readings"]["R2"][0], df)
    check("D24d median split: about half of the chunk inside", 0.45 < tm["m"].mean() < 0.55, f"{tm['m'].mean():.3f}")
    check("D24d median split executes", 0 <= pc.execute(hb["readings"]["R2"][0], df)["p"] <= 1)
    check("D24d 'MCI patients' = MCI only", pc.parse_levels("MCI patients", "diagnosis") == ["MCI"])
    check("D24d 'unimpaired vs impaired' unchanged", pc.parse_levels("unimpaired vs impaired", "diagnosis") == ["CN", "MCI", "Dementia"])

    # 17. D24e text rules (construct-identical only; veto for named instruments without a column)
    C3 = COLS + ["memory_score", "executive_score", "memory_score_slope_per_year", "hypertension", "diabetes", "bmi",
                 "sleep_hours", "smoking_ever", "physical_activity", "depression_score", "npiq_total", "thickness_ad_signature_mm",
                 "ad_signature_icv_ratio", "entorhinal_volume_mm3", "amygdala_volume_mm3", "cortical_gm_icv_ratio",
                 "lateral_ventricle_icv_ratio"]
    def ycol(code, text):
        r_ = pc.compile_claim(ann(outcome=code, outcome_text=text, xy_direction="harmful"), C3)
        return r_["readings"]["R2"][0]["y"] if r_["status"] == "ok" else r_["why"]
    cases = [("cog_domain", "episodic memory", "memory_score"), ("cog_domain", "delayed recall", "memory_score"),
             ("cog_domain", "verbal memory", "memory_score"), ("cog_domain", "memory composite", "memory_score"),
             ("cog_domain", "executive function", "executive_score"), ("cog_domain", "TMT-B time", "executive_score"),
             ("cog_domain", "PACC", "no_column:cog_domain"), ("cog_domain", "working memory", "no_column:cog_domain"),
             ("cog_domain", "attention", "no_column:cog_domain"), ("cog_domain", "language", "no_column:cog_domain"),
             ("cog_domain_change", "memory decline", "memory_score_slope_per_year"),
             ("cog_global", "MoCA", "no_column:cog_global"), ("cog_global", "MMSE", "mmse"),
             ("cog_global", "global cognitive composite", "no_column:cog_global"),
             ("vascular_metabolic", "higher BMI", "bmi"), ("vascular_metabolic", "fasting glucose", "no_column:vascular_metabolic"),
             ("vascular_metabolic", "blood pressure", "no_column:vascular_metabolic"),
             ("neuropsychiatric_sleep", "depressive symptoms (GDS)", "depression_score"),
             ("neuropsychiatric_sleep", "longer sleep duration", "sleep_hours"),
             ("neuropsychiatric_sleep", "sleep quality", "no_column:neuropsychiatric_sleep"),
             ("mri_structure_other", "cortical thickness", "no_column:mri_structure_other"),
             ("mri_structure_other", "AD-signature cortical thickness", "thickness_ad_signature_mm"),
             ("mri_structure_other", "entorhinal volume", "entorhinal_volume_mm3"),
             ("mri_structure_other", "entorhinal cortical thickness", "no_column:mri_structure_other"),
             ("mri_structure_other", "whole-brain volume", "no_column:mri_structure_other"),
             ("mri_structure_other", "lateral ventricle volume", "lateral_ventricle_icv_ratio")]
    bad_ = [(c_, t_, ycol(c_, t_)) for c_, t_, want in cases if ycol(c_, t_) != want]
    check(f"D24e text rules ({len(cases)} cases)", not bad_, str(bad_))
    hy = pc.compile_claim(ann(exposure="vascular_metabolic", exposure_text="hypertension", xy_direction="harmful"), C3)
    check("D24e hypertension as X -> hypertension column", hy["status"] == "ok" and hy["readings"]["R2"][0]["x"][1] == "hypertension")
    gl = pc.compile_claim(ann(exposure="vascular_metabolic", exposure_text="HbA1c", xy_direction="harmful"), C3)
    check("D24e HbA1c as X -> untestable (no proxy for diabetes)", gl["why"] == "no_column:vascular_metabolic")

    # 18. D25b sub-region change concepts; D25c proxy grammar
    C4 = C3 + ["amyloid_composite_suvr_slope_per_year", "tau_metaroi_suvr_slope_per_year", "fdg_metaroi_suvr_slope_per_year",
               "fdg_metaroi_suvr", "hippocampus_icv_ratio_slope_per_year"]
    def yc4(code, text):
        r_ = pc.compile_claim(ann(exposure="apoe4", exposure_text="APOE4", outcome=code, outcome_text=text,
                                  modifier="sex", xy_direction="worse in e4 carriers"), C4)
        return r_["readings"]["R2"][0]["y"] if r_["status"] == "ok" else r_["why"]
    c25 = [("amyloid_pet_change", "global amyloid accumulation", "amyloid_composite_suvr_slope_per_year"),
           ("amyloid_pet_change", "precuneus amyloid accumulation", "subregion_no_column:amyloid_pet_change"),
           ("amyloid_pet_change", "Centiloid change", "amyloid_composite_suvr_slope_per_year"),
           ("tau_pet_change", "temporal meta-ROI tau accumulation", "tau_metaroi_suvr_slope_per_year"),
           ("tau_pet_change", "tau accumulation", "tau_metaroi_suvr_slope_per_year"),
           ("tau_pet_change", "entorhinal tau accumulation", "subregion_no_column:tau_pet_change"),
           ("tau_pet_change", "Braak I-II tau change", "subregion_no_column:tau_pet_change"),
           ("fdg_pet", "annual decline in posterior cingulate metabolism", "subregion_no_column:fdg_pet"),
           ("fdg_pet", "longitudinal FDG decline", "fdg_metaroi_suvr_slope_per_year"),
           ("fdg_pet", "posterior cingulate metabolism", "fdg_metaroi_suvr"),
           ("mri_change", "hippocampal atrophy rate", "hippocampus_icv_ratio_slope_per_year"),
           ("mri_change", "entorhinal atrophy rate", "subregion_no_column:mri_change"),
           ("mri_change", "atrophy rate", "no_column:mri_change")]
    bad25 = [(c_, t_, yc4(c_, t_)) for c_, t_, w_ in c25 if yc4(c_, t_) != w_]
    check(f"D25b change concepts ({len(c25)} cases)", not bad25, str(bad25))
    pc.load_grammar(Path(pc.MAIN) / "grammar/concept_columns_P4_proxy.json")
    prox = [yc4("mri_change", "atrophy rate"), yc4("tau_pet_change", "entorhinal tau accumulation"),
            ycol("mri_structure_other", "cortical thickness"), ycol("neuropsychiatric_sleep", "sleep quality")]
    tok = pc.compile_claim(ann(), COLS)
    pc.load_grammar()
    check("D25c proxy grammar restores pre-D24e mappings", prox == ["hippocampus_icv_ratio_slope_per_year",
          "tau_metaroi_suvr_slope_per_year", "thickness_ad_signature_mm", "no_polarity:sleep_hours"], str(prox))
    check("D25c load_grammar() restores the primary grammar", yc4("mri_change", "atrophy rate") == "no_column:mri_change"
          and pc.GRAMMAR_FILE.name == "concept_columns_P4.json")
    check("D25c proxy grammar leaves a standard claim unchanged", json.dumps(tok, sort_keys=True, default=list) ==
          json.dumps(pc.compile_claim(ann(), COLS), sort_keys=True, default=list))

    # 19. Amendment 7: rank rule and pinv-exact fast_ols
    import statsmodels.api as sm_
    rng7 = np.random.default_rng(7)
    n7 = 300
    x7 = rng7.normal(size=n7)
    m7 = (rng7.random(n7) < 0.04).astype(float)
    x7[m7 == 1] *= 8                                        # high leverage in the small group
    X7 = np.column_stack([np.ones(n7), x7, m7, x7 * m7])
    y7 = 0.3 * x7 + rng7.normal(size=n7) * (1 + np.abs(x7))
    for cv_ in ("HC3", "nonrobust"):
        f7 = sm_.OLS(y7, X7).fit(cov_type="HC3") if cv_ == "HC3" else sm_.OLS(y7, X7).fit()
        p7 = pc.fast_ols(X7, y7, 3, 1, cov=cv_)[0]
        pr7 = float(pc.stats.norm.sf(f7.tvalues[3])) if cv_ == "HC3" else float(pc.stats.t.sf(f7.tvalues[3], f7.df_resid))
        check(f"A7 fast_ols == statsmodels on a high-leverage design ({cv_})", abs(p7 - pr7) < 1e-10, f"{p7:.6g} vs {pr7:.6g}")
    Xd = np.column_stack([np.ones(n7), m7, m7])             # rank-deficient
    check("A7 full_rank detects a rank-deficient design", not pc.full_rank(Xd) and pc.full_rank(X7))
    try:
        pc.fast_ols(Xd, y7, 1)
        ok7 = False
    except pc.NotEstimable:
        ok7 = True
    check("A7 fast_ols raises NotEstimable on a rank-deficient design", ok7)
    dd = df.copy()
    dd["female_dup"] = dd.sex.eq("Female").astype(float)
    sp7 = dict(r2, x=["col", "female_dup", None])          # X identical to M (female): x0 * m collinear with x0 and m
    try:
        pc.execute(sp7, dd)
        ok8 = False
    except pc.NotEstimable:
        ok8 = True
    check("A7 execute: rank-deficient interaction design -> NotEstimable", ok8)

    # 20. Amendment 8: modifier defined by the outcome
    r8 = pc.compile_claim(ann(exposure="apoe4", exposure_text="APOE4", xy_direction="worse in e4 carriers", modifier="amyloid",
                              stronger_in="amyloid-positive", outcome="amyloid_pet", outcome_text="global amyloid burden"), COLS)
    check("A8 amyloid positivity M with amyloid composite Y -> modifier_from_outcome", r8["why"] == "modifier_from_outcome", str(r8.get("why")))
    r8b = pc.compile_claim(ann(exposure="tau_pet", exposure_text="tau", modifier="amyloid", modifier_type="continuous",
                               modifier_text="amyloid", stronger_in="higher amyloid", outcome="amyloid_pet", outcome_text="amyloid"), COLS)
    check("A8 continuous amyloid M identical to Y -> modifier_from_outcome", r8b["why"] == "modifier_from_outcome", str(r8b.get("why")))
    r8c = pc.compile_claim(ann(exposure="apoe4", exposure_text="APOE4", xy_direction="worse in e4 carriers", modifier="amyloid",
                               stronger_in="amyloid-positive", outcome="tau_pet", outcome_text="tau"), COLS)
    check("A8 amyloid positivity M with a tau outcome stays testable", r8c["status"] == "ok")

    # 21. Amendment 9 (D26.9): amyloid status with any cross-sectional amyloid-PET outcome; slope outcome stays testable
    C9 = COLS + ["amyloid_suvr_precuneus", "amyloid_composite_suvr_slope_per_year"]
    r9 = pc.compile_claim(ann(exposure="apoe4", exposure_text="APOE4", xy_direction="worse in e4 carriers", modifier="amyloid",
                              stronger_in="amyloid-positive", outcome="amyloid_pet", outcome_text="precuneus amyloid"), C9)
    check("A9 amyloid status + regional amyloid outcome -> modifier_from_outcome", r9["why"] == "modifier_from_outcome", str(r9.get("why")))
    r9b = pc.compile_claim(ann(exposure="apoe4", exposure_text="APOE4", xy_direction="worse in e4 carriers", modifier="amyloid",
                               stronger_in="amyloid-positive", outcome="amyloid_pet_change", outcome_text="amyloid accumulation"), C9)
    check("A9 amyloid status + amyloid slope outcome stays testable", r9b["status"] == "ok", str(r9b.get("why")))
    r9c = pc.compile_claim(ann(exposure="tau_pet", exposure_text="tau", modifier="amyloid", modifier_text="amyloid burden",
                               stronger_in="high amyloid burden", outcome="amyloid_pet", outcome_text="precuneus amyloid"), C9)
    check("A9 amyloid median split + regional amyloid outcome -> modifier_from_outcome", r9c["why"] == "modifier_from_outcome", str(r9c.get("why")))
    bad = [n for n, ok in RES if not ok]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
