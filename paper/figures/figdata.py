#!/usr/bin/env python3
"""All numbers for the P4 main figures, read from the result files (no hand transcription). Writes figdata.json.
Aggregates only (literature-claim level and cohort summaries; no person rows).
Sources:
  Fig 1: claims/ensemble_v1/fig1_tables.txt; results/safeguard_selection.txt; results/ensemble_descriptive.txt;
         claims/human_R0, human_R1 (inter-annotator kappa)
  Fig 2: results/WP5_gates_claim.csv, WP5_gates_chunks.csv, WP5_G5_rerun.csv (D only)
  Fig 3: confirm/confirm_<label>/SEALED(_A1) (analysis.txt, power.jsonl, families_verdicts.json, claims_results.jsonl);
         results/posthoc/PH_B_*/ph_fig3.json
  Fig 4: confirm/*/SEALED_A1/analysis.txt; results/posthoc/PH_A_*/ph_f4.json + ph_f4.txt;
         results/posthoc/PN_<tag>_<G>/ (label-permutation null, plan PN)
  r* calibration (plan PC): results/posthoc/PC_<tag>/pc.json + power_joint.jsonl"""
import json
import re

from scipy import stats
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import analyze_main_A1 as AM  # noqa: E402

R = MAIN / "results"
LAB = {"ensemble": ("confirm_ensemble_v1", "ensemble_v1"), "q38": ("confirm_q38_r2", "full_q38_v1.1_r2"),
       "relay": ("confirm_relay_r2", "full_claude_relay_v1.1_r2"), "gemma": ("confirm_gemma_r2", "full_gemma4_v1.1_r2"),
       "q4": ("confirm_q4_r2", "full_q4_v1.1_r2"),           # plan NM (2026-12-09): model released after unsealing
       "gem4": ("confirm_gem4_r2", "full_gem4_v1.1_r2"),     # plan NF (2026-12-11): Gemini 4
       "gpt6": ("confirm_gpt6_r2", "full_gpt6_codex_v1.1_r2")}  # plan NF (2026-12-11): GPT 6
NUM = r"([-+]?\d*\.?\d+(?:e[-+]?\d+)?)"


def cpl(s):
    """'163/274 = 0.595 [0.534, 0.654]' -> dict."""
    m = re.search(r"(\d+)/(\d+) = " + NUM + r" \[" + NUM + ", " + NUM + r"\]", s)
    return dict(k=int(m[1]), n=int(m[2]), p=float(m[3]), lo=float(m[4]), hi=float(m[5]))


def rstar(s):
    m = re.search(r"r\* = (<0\.25|>1\.5|" + NUM + r")\s+95% CI \[(<0\.25|>1\.5|" + NUM + r"), (<0\.25|>1\.5|" + NUM + r")\]\s+\(sum O (\d+)\)", s)
    f = lambda v: 0.25 if v == "<0.25" else (1.5 if v == ">1.5" else float(v))  # noqa: E731
    return dict(r=f(m[1]), lo=f(m[3]), hi=f(m[5]), lo_censored=m[3] == "<0.25", r_censored=m[1] in ("<0.25", ">1.5"), O=int(m[7]))


# ------------------------------------------------------------------------------------------------ Fig 1
def fig1():
    t = (MAIN / "claims/ensemble_v1/fig1_tables.txt").read_text().splitlines()
    out = {}
    for ln in t:
        if ln.startswith("Abstracts:"):
            out["abstracts"] = dict(zip(("corpus", "valid", "invalid"), map(int, re.findall(r"(\d+)", ln)[:3])))
        if ln.startswith("T1"):
            out["T1_table"] = cpl(ln)        # T1 counts M-sub / M-cont / M-null only
        if ln.startswith("T2"):
            out["T2"] = cpl(ln)
    # abstracts with at least one effect-modifier claim of any form that states a difference or no difference
    # (M-sub, M-cont, U-nodirection or M-null), the definition used in the Results (2026-12-05; T1 omits U-nodirection)
    forms = {}
    for line in open(MAIN / "claims/ensemble_v1/claims.jsonl"):
        c = json.loads(line)
        forms.setdefault(c["a"], set()).add(c.get("form"))
    k = sum(1 for f in forms.values() if f & {"M-sub", "M-cont", "M-null", "U-nodirection"})
    n = out["abstracts"]["valid"]
    lo, hi = (stats.beta.ppf(0.025, k, n - k + 1), stats.beta.ppf(0.975, k + 1, n - k))
    out["T1"] = dict(k=k, n=n, p=k / n, lo=float(lo), hi=float(hi))
    sec = None
    out["T3"], out["T3null"], out["T4"], out["T5"], out["T6"] = {}, {}, {}, {}, {}
    for ln in t:
        s = ln.strip()
        if ln.startswith("T3"):
            sec = "T3"
            continue
        if s.startswith("Evidence of M-null"):
            sec = "T3null"
            continue
        if ln.startswith("T4"):
            sec = "T4"
            continue
        if ln.startswith("T5"):
            sec = "T5"
            continue
        if ln.startswith("T6"):
            sec = "T6"
            continue
        if ln.startswith("Sources"):
            sec = None
        if sec in ("T3", "T3null", "T4", "T5") and "/" in s:
            name = re.split(r"\s{2,}", s)[0]
            out[sec][name] = cpl(s)
        if sec == "T6" and s and not s.startswith("M-sub"):
            parts = s.split()
            out["T6"][parts[0]] = dict(zip(["M-sub", "M-cont", "M-null", "S-only", "U-nodirection", "U-form", "U-vague"],
                                           map(int, parts[1:8])))
    # agreement with the adjudicated human consensus
    sg = (R / "safeguard_selection.txt").read_text().splitlines()
    kap = {}
    for ln in sg:
        m = re.match(r"\s+(relay|qwen|gemma)\s+(?:\S+\s+)?(all|fresh)\s+kappa " + NUM + r" \[" + NUM + ", " + NUM + r"\]", ln)
        if m:
            sect = "testable" if "consensus yes 5" in ln or "consensus yes 1," in ln else "modification"
            kap.setdefault(m[1], {})[f"{sect}_{m[2]}"] = [float(m[3]), float(m[4]), float(m[5])]
    ed = (R / "ensemble_descriptive.txt").read_text().splitlines()
    for ln in ed:
        m = re.match(r"\s+any (testable|modification) claim\s+(all|fresh)\s+kappa " + NUM + r" \[" + NUM + ", " + NUM + r"\]", ln)
        if m:
            kap.setdefault("ensemble", {})[f"{m[1]}_{m[2]}"] = [float(m[3]), float(m[4]), float(m[5])]
    # plan NM: Qwen4 against the same consensus (results/posthoc/NM/nm_kappa.txt, functions of safeguard_select.py)
    cur = None
    for ln in (R / "posthoc/NM/nm_kappa.txt").read_text().splitlines():
        if ln.startswith("full_"):
            cur = ln.split()[0]
        m = re.match(r"\s+any (testable|modification) claim\s+(all|fresh)\s+kappa " + NUM + r" \[" + NUM + ", " + NUM + r"\]", ln)
        if m and cur == "full_q4_v1.1_r2":
            kap.setdefault("q4", {})[f"{m[1]}_{m[2]}"] = [float(m[3]), float(m[4]), float(m[5])]
    assert len(kap["q4"]) == 4, kap.get("q4")
    # plan NF: Gemini 4 and GPT 6 against the same consensus (results/posthoc/NF/nf_kappa.txt, same functions)
    cur = None
    for ln in (R / "posthoc/NF/nf_kappa.txt").read_text().splitlines():
        if ln.startswith("full_"):
            cur = ln.split()[0]
        m = re.match(r"\s+any (testable|modification) claim\s+(all|fresh)\s+kappa " + NUM + r" \[" + NUM + ", " + NUM + r"\]", ln)
        tag = {"full_gem4_v1.1_r2": "gem4", "full_gpt6_codex_v1.1_r2": "gpt6"}.get(cur)
        if m and tag:
            kap.setdefault(tag, {})[f"{m[1]}_{m[2]}"] = [float(m[3]), float(m[4]), float(m[5])]
    assert len(kap["gem4"]) == 4 and len(kap["gpt6"]) == 4
    import safeguard_select as SS
    key = json.load(open(MAIN / "forms/human_round_v1/_KEY_human_round_v1.json"))["items"]
    A = [d["corpus_a"] for d in key]
    i0, i1 = SS.indicators(MAIN / "claims/human_R0", A), SS.indicators(MAIN / "claims/human_R1", A)
    kap["humans"] = {"modification_all": list(SS.kap_ci([i0[1][a] for a in A], [i1[1][a] for a in A])),
                     "testable_all": list(SS.kap_ci([i0[0][a] for a in A], [i1[0][a] for a in A]))}
    out["kappa"] = kap
    # plan HR2: the second human reference (F.Z. + X.Y., adjudicated; design-weighted kappa, stratified bootstrap CI)
    H = json.load(open(R / "posthoc/HR2/hr2.json"))
    names = {"ensemble": "Ensemble (main text)", "qwen": "Qwen3.8 (prespecified)", "relay": "Claude Opus 5.5",
             "gemma": "Gemma 4", "q4": "Qwen4 (plan NM)", "gem4": "Gemini 4 (plan NF)", "gpt6": "GPT 6 (plan NF)"}
    out["kappa2"] = {k: {f"{m}_all": H["H1"][v][m]["weighted"] for m in ("testable", "modification")} for k, v in names.items()}
    out["kappa2"]["humans"] = {f"{m}_all": H["H3"][m]["weighted"] for m in ("testable", "modification")}
    return out


# ------------------------------------------------------------------------------------------------ Fig 2 (D only)
def fig2():
    c = pd.read_csv(R / "WP5_gates_claim.csv")
    k = pd.read_csv(R / "WP5_gates_chunks.csv")
    g5 = pd.read_csv(R / "WP5_G5_rerun.csv")
    # template F (binary outcome): the record run is the D19 re-run (prespecified_P4_main, gate record: "G5: 34087761
    # (D18), plus F under D19 (34088218)"), 2026-12-05
    d19 = pd.read_csv(R / "WP5_G5_rerun_D19_seed20261123.csv").set_index(["template", "world"])
    for i, r in g5.iterrows():
        if (r.template, r.world) in d19.index:
            g5.loc[i, "supported_n"] = float(d19.loc[(r.template, r.world), "supported_n"])
    out = {}
    w0 = k[k.world == "W0"]
    out["G1"] = {tp: dict(r2=float(np.average(g.r2, weights=g.eligible_draws)), contrast=float(np.average(g.contrast_in, weights=g.eligible_draws)),
                          chunks=int(len(g)))
                 for tp, g in w0.groupby("template")}
    cw = c[c.world == "W0"].set_index("template")
    for tp in out["G1"]:
        out["G1"][tp]["claim_r2_e10"] = float(cw.loc[tp, "claim_r2scale_e10"])
    out["G1_claim_false_max"] = float(c[c.world.isin(["W0", "W0h"])].claim_r2scale_e10.max())
    out["G2"] = {}
    for tp, g in c[c.world.isin(["W2_k1", "W2_k3"])].groupby("template"):
        out["G2"][tp] = {w: dict(raw=float(r.claim_r2_e10), scale=float(r.claim_r2scale_e10)) for w, r in g.set_index("world").iterrows()}
    out["G4"] = {}
    for tp, g in c[c.world.str.startswith("W1rel") & c.world.str.endswith("_conf")].groupby("template"):
        out["G4"][tp] = {w.split("_")[1]: dict(r2=float(r.claim_r2scale_e10), me=float(r.claim_me_e10)) for w, r in g.set_index("world").iterrows()}
    out["G5"] = g5.to_dict(orient="records")
    return out


# ------------------------------------------------------------------------------------------------ Fig 3 / Fig 4 (analysis)
def analysis(lab):
    txt = (MAIN / "confirm" / LAB[lab][0] / "SEALED_A1/analysis.txt").read_text().splitlines()
    out = {"sens": {}, "f4a": {}, "f4b": {}}
    for ln in txt:
        if ln.startswith("E1 PRIMARY"):
            out["E1"] = rstar(ln)
            out["E1"]["claims"] = int(re.search(r"claims (\d+)", ln)[1])
        elif ln.startswith("E2 other"):
            out["E2_other"] = rstar(ln)
        elif ln.startswith("E2 interaction_reported"):
            out["E2_ir"] = rstar(ln)
        elif ln.startswith("E3 paired"):
            o, q = re.findall(r"\d+/\d+ = [\d.]+ \[[\d.]+, [\d.]+\]", ln)
            d = re.search(r"O - Q " + NUM + r" \[" + NUM + ", " + NUM, ln)
            out["E3"] = dict(O=cpl(o), Q=cpl(q), diff=[float(d[1]), float(d[2]), float(d[3])])
        elif ln.startswith("E3 verdicts"):
            key = ln.split()[2]
            out[f"V_{key}"] = {m[0]: cpl(m[1]) for m in re.findall(r"(\w+) (\d+/\d+ = [\d.]+ \[[\d.]+, [\d.]+\])", ln)}
        elif ln.startswith("  ") and "r* =" in ln:
            name = ln.strip().split(":")[0]
            out["sens"][name] = rstar(ln)
        elif ln.startswith("F4a"):
            G = ln.split()[1].rstrip(":")
            m = re.search(r"claims (\d+); power-equalised within-\S+ rate " + NUM + r"; NH_White rate " + NUM + r"; gap " + NUM + r" \[" + NUM + ", " + NUM, ln)
            out["f4a"][G] = dict(claims=int(m[1]), rG=float(m[2]), rW=float(m[3]), gap=[float(m[4]), float(m[5]), float(m[6])])
        elif ln.startswith("F4c"):
            m = re.match(r"F4c (\S+) \((\w+)\) (\S+): claims (\d+); heterogeneity discoveries without choroid adjustment (\d+)/(\d+).*?with adjustment (\d+)/(\d+)", ln)
            if m:
                out.setdefault("f4c", {})[f"{m[1]}|{m[3]}"] = dict(role=m[2], claims=int(m[4]), unadj=[int(m[5]), int(m[6])],
                                                                   adj=[int(m[7]), int(m[8])])
        elif ln.startswith("F4b"):
            G = ln.split()[1].rstrip(":")
            m = re.search(r"heterogeneity discoveries (\d+/\d+ = [\d.]+ \[[\d.]+, [\d.]+\])", ln)
            p = re.search(r"persisting after reweighting (\d+)/(\d+)", ln)
            out["f4b"][G] = dict(disc=cpl(m[1]), persist=[int(p[1]), int(p[2])] if p else None)
    return out


def cp(k, n):
    """Clopper-Pearson 95% interval (as in analysis.txt)."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return dict(k=int(k), n=int(n), p=round(k / n, 3), lo=round(lo, 3), hi=round(hi, 3))


def paired_verdicts(lab):
    """Verdicts of R2 and ME over the paired set (claims with both readings, neither untestable) = the E3 population.
    Read from the sealed families_verdicts.json (tabulation only; no new test)."""
    V = json.load(open(MAIN / "confirm" / LAB[lab][0] / "SEALED/families_verdicts.json"))["verdicts"]
    both = [v for v in V.values() if "R2" in v and "ME" in v and v["R2"] != "untestable" and v["ME"] != "untestable"]
    out = {}
    for key in ("R2", "ME"):
        cnt = {}
        for v in both:
            cnt[v[key]] = cnt.get(v[key], 0) + 1
        out[key] = {k: cp(c, len(both)) for k, c in cnt.items()}
    return out


def rcurve(lab, power=None):
    """sum_i P_i(r) at the e-BH depth over the E1 population, and sum O (the r* calibration).
    power: optional {claim_id: power record} (plan PC: the joint-option power stage)."""
    D = AM.load(LAB[lab][0])
    if power is not None:
        D["power"] = power
    famR2 = D["fam"]["F-R2"]
    t = famR2["t_depth"]
    P, O = [], []
    for cid, o in famR2["discovered"].items():
        pw = D["power"].get(cid)
        if pw and pw.get("ok") and pw.get("usable"):
            P.append(AM.interp_P(pw["P"], t))
            O.append(float(o))
    P = np.array(P)
    # per-evidence-group expected / observed
    grp = {}
    for cid, o in famR2["discovered"].items():
        pw = D["power"].get(cid)
        if not (pw and pw.get("ok") and pw.get("usable")):
            continue
        g = "interaction_reported" if D["claims"][cid]["evidence"] == "interaction_reported" else "other"
        e = grp.setdefault(g, dict(n=0, O=0, P=np.zeros(5)))
        e["n"] += 1
        e["O"] += int(o)
        e["P"] = e["P"] + AM.interp_P(pw["P"], t)
    return dict(r=[0.25, 0.5, 0.75, 1.0, 1.5], sumP=P.sum(axis=0).tolist(), sumO=float(sum(O)), n=len(O), t=t,
                evidence={g: dict(n=v["n"], O=v["O"], P=v["P"].tolist()) for g, v in grp.items()})


def ph_comp(lab):
    """A1 composition lines -> dict."""
    out = {}
    for ln in (R / f"posthoc/PH_A_{'ensemble_v1' if lab == 'ensemble' else 'q38_r2'}/ph_f4.txt").read_text().splitlines():
        m = re.match(r"\s+(ADNI|HABS_HD|SCAN)\s+(NH_White|NH_Black|Hispanic)\s+n\s+(\d+); age\s+" + NUM + r"; educ\s+" + NUM, ln)
        if m:
            d = dict(n=int(m[3]), age=float(m[4]), educ=float(m[5]))
            for k, lab2 in (("female", "female"), ("apoe4", "APOE e4"), ("impaired", "impaired"), ("amyloid", "amyloid\\+")):
                mm = re.search(lab2 + r"\s+" + NUM + r"% \(n (\d+)\)", ln)
                d[k] = [float(mm[1]), int(mm[2])] if mm else None
            out[f"{m[1]}|{m[2]}"] = d
    return out


def main():
    J = {"fig1": fig1(), "fig2": fig2()}
    J["analysis"] = {k: analysis(k) for k in LAB}
    for k in LAB:
        J["analysis"][k]["V_pair"] = paired_verdicts(k)
    J["rcurve"] = {k: rcurve(k) for k in ("ensemble", "q38")}
    J["phB"] = {k: json.load(open(R / f"posthoc/PH_B_{v}/ph_fig3.json")) for k, v in (("ensemble", "ensemble_v1"), ("q38", "q38_r2"))}
    J["phA"] = {k: json.load(open(R / f"posthoc/PH_A_{v}/ph_f4.json")) for k, v in (("ensemble", "ensemble_v1"), ("q38", "q38_r2"))}
    for k in J["phA"]:
        J["phA"][k].pop("A2_claims", None)
    J["composition"] = ph_comp("ensemble")
    # plan PN: label-permutation null (post hoc); plan PC: calibrated r* (post hoc)
    J["pn"], J["pc"], J["rcurve_joint"] = {}, {}, {}
    for tag, lab in (("ens", "ensemble"), ("q38", "q38")):
        for G in ("NH_Black", "Hispanic"):
            d = R / f"posthoc/PN_{tag}_{G}"
            if (d / "pn.json").exists():
                pn = json.load(open(d / "pn.json"))
                recs = {}
                for f in sorted(d.glob("records*.jsonl")):
                    for r in map(json.loads, open(f)):
                        recs[r["k"]] = r
                pn["null"] = {k: [recs[i][k] for i in sorted(recs) if i > 0] for k in ("gap_n", "gap_c", "gap_x", "change")}
                J["pn"].setdefault(lab, {})[G] = pn
        d = R / f"posthoc/PC_{tag}"
        if (d / "pc.json").exists():
            J["pc"][lab] = json.load(open(d / "pc.json"))
            pj = {r["claim_id"]: r for r in map(json.loads, open(d / "power_joint.jsonl")) if r.get("ok") and r.get("usable")}
            J["rcurve_joint"][lab] = rcurve(lab, power=pj)
    out = Path(__file__).resolve().parent / "figdata.json"
    json.dump(J, open(out, "w"), indent=1, default=float)
    print("wrote", out)
    a = J["analysis"]["ensemble"]
    print("check:", a["E1"], a["E3"]["O"], a["f4a"]["Hispanic"]["gap"], list(J["fig1"]["kappa"]), J["fig1"]["kappa"]["humans"])


if __name__ == "__main__":
    main()
