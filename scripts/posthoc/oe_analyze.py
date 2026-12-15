#!/usr/bin/env python3
"""POST HOC OE (provenance/posthoc_OE_original_estimates_20261212.txt, sha 8ac68eff...; amendments OE-A1 and OE-A2): the
estimates that the source papers report for the claimed modifications, against the estimates of the replication.
Analyses O1-O8 of the plan (O8 added by OE-A2); operational details as fixed in OE-A2, before this script was run on the
real sheets. Written and tested on fictional sheets first (--selftest builds fictional workbooks, a fictional key and a
fictional replication and checks hand-computed values).

Inputs (real run)
  the issued adjudication pack (forms/original_estimates_v1_adjudication.zip: 'agreed (no action)' sheet), the returned
  adjudication sheet (archived copy, FINAL rows; A / B rows for O8), the A/B key and the OE key (P id -> claim id);
  the sealed claim results of confirm_ensemble_v1 and the compiled records of claims/ensemble_v1 (rho_rep and k, with the
  alignment of plan PH-B2); the plan MA consensus categories (O4).
Outputs results/posthoc/OE/: oe.txt, oe.json, oe_claims.csv (per claim: the paper's I and M, rho_orig, rho_rep; internal).
Amendment OE-A3 (2026-12-13): the standardized interaction (O3) no longer requires a main effect (correction of the first
run); sensitivity analyses O9a-e and the full-text evidence table O10 added; tested on fictional sheets before the run.
usage: PYTHONPATH=scratch/pylib_openpyxl oe_analyze.py [--selftest]"""
import argparse
import csv
import io
import json
import math
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts" / "audit"))
import check_oe_sheet as C  # noqa: E402  (number normalization and item lists, unchanged)

SEED, B = 20261121, 2000
OKM = {"unstandardized_beta", "standardized_beta", "correlation_r", "odds_ratio", "hazard_ratio"}
ZIP = MAIN / "forms/original_estimates_v1_adjudication.zip"
RETURNED = MAIN / "forms/original_estimates_v1_received/20261213_1114_adjudication/adjudication_sheet_OE_N47.xlsx"
ADJKEY = MAIN / "forms/original_estimates_v1_internal/oe_adjudication_key.json"
OEKEY = MAIN / "forms/original_estimates_v1_internal/original_estimates_v1_key.json"
OUT = MAIN / "results/posthoc/OE"
REC = MAIN / "forms/original_estimates_v1_received/20261213_0044"     # archived corrected returns (OE-A3 O9d)
DISS = "P013a-dissertation"


# ------------------------------------------------------------------------------------------------ parsing
def fnum(v):
    """an estimate / SE / SD / n as printed -> float; printed with < or > -> None; trailing % dropped."""
    v = ("" if v is None else str(v)).strip()
    if not v or v[0] in "<>≤≥":
        return None
    v = C.norm_num(v).rstrip("%")
    try:
        return float(v)
    except ValueError:
        return None


def sig05(p):
    """P as printed -> True (P < 0.05), False, or None (not decidable / not printed)."""
    v = C.norm_num(("" if p is None else str(p)).strip())
    if not v:
        return None
    op = v[0] if v[0] in "<>≤≥" else ""
    try:
        x = float(v[len(op):].rstrip("%"))
    except ValueError:
        return None
    if op in ("<", "≤"):
        return True if x <= 0.05 else None
    if op in (">", "≥"):
        return False if x >= 0.05 else None
    return x < 0.05


def derive(r):
    """one extraction row (dict item -> value) -> the paper's I, |M|, rho_orig, I_std and flags (OE-A2 rules)."""
    e1, metric, e14 = r.get("E1 analysis found", ""), r.get("E4 metric", ""), r.get("E14 direction", "")
    d = dict(e1=e1, metric=metric, e14=e14, fig=r.get("E13 figure only", "") == "yes", I=None, M=None, rho=None,
             abs_rho=None, I_std=None, src=None, Msrc=None, unc=False, conv=False, why="")
    if e1 in ("not_found", "mentioned_only", ""):
        d["why"] = e1 or "E1 empty"
        return d
    if metric not in OKM:
        d["why"] = f"metric {metric or 'empty'}"
        return d
    lg = metric in ("odds_ratio", "hazard_ratio")

    def tr(x):
        if x is None:
            return None
        if lg:
            return math.log(x) if x > 0 else None
        return x
    e5, e6, e7, e8 = (tr(fnum(r.get(f"E{k} est"))) for k in (5, 6, 7, 8))
    n6, n7 = fnum(r.get("E6 n")), fnum(r.get("E7 n"))
    has = lambda k: bool(r.get(f"E{k} se") or (r.get(f"E{k} ci_low") and r.get(f"E{k} ci_high")))  # noqa: E731
    if e5 is not None:
        size, d["src"], d["unc"] = abs(e5), "E5", has(5)
    elif e6 is not None and e7 is not None:
        size, d["src"], d["unc"] = abs(e6 - e7), "E6-E7", has(6) and has(7)
    else:
        size = None
    if e8 is not None:
        M, d["Msrc"] = abs(e8), "E8"
    elif e6 is not None and e7 is not None and n6 and n7 and n6 + n7 > 0:
        M, d["Msrc"] = abs((n6 * e6 + n7 * e7) / (n6 + n7)), "weighted"
    else:
        M = None
    sign = {"agrees": 1, "reversed": -1}.get(e14)
    if size is not None and sign is not None:                     # OE-A3: standardized interaction without needing M
        if metric == "standardized_beta":
            d["I_std"] = sign * size
        elif metric == "unstandardized_beta":
            sx, sy = fnum(r.get("E11 SD X")), fnum(r.get("E11 SD Y"))
            if sx and sy and sx > 0 and sy > 0:
                d["I_std"] = sign * size * sx / sy
    if size is None:
        d["why"] = "no interaction size"
    elif sign is None:
        d["why"] = f"E14 {e14 or 'empty'}"
    elif M is None or M == 0:
        d["why"] = "no main effect"
    else:
        d.update(I=sign * size, M=M, rho=sign * size / M, abs_rho=size / M, conv=True)
    return d


# ------------------------------------------------------------------------------------------------ loading
def sheet_rows(ws):
    R = list(ws.iter_rows(values_only=True))
    H = [str(h) for h in R[0]]
    return H, [{h: ("" if v is None else str(v).strip()) for h, v in zip(H, r)} for r in R[1:] if r and r[0]]


def load_versions(issued_xlsx_bytes, returned_xlsx, a_is):
    """-> {'adjudicated' | 'YH' | 'SL': {claim: row}}; agreeing claims identical in all three."""
    _, agreed = sheet_rows(load_workbook(io.BytesIO(issued_xlsx_bytes))["agreed (no action)"])
    _, adj = sheet_rows(load_workbook(returned_xlsx)["adjudication"])
    V = {k: {r["claim"]: r for r in agreed} for k in ("adjudicated", "YH", "SL")}
    for r in adj:
        cid, tag = r["claim"], r["row"]
        if tag == "FINAL":
            V["adjudicated"][cid] = r
        elif tag in ("A", "B"):
            who = a_is[cid] if tag == "A" else ("SL" if a_is[cid] == "YH" else "YH")
            V[who][cid] = r
    assert set(V["adjudicated"]) == set(V["YH"]) == set(V["SL"])
    return V


def key_m(o):
    return json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)


def load_rep():
    """per paired claim id: h1 b_R2, b_ME, rho_rep (PH-B2 alignment), MA consensus category. Code check: reproduces the
    stored PH-B1 counts of results/posthoc/PH_B_ensemble_v1/ph_fig3.json."""
    sys.path.insert(0, str(MAIN / "scripts"))
    import analyze_main_A1 as A  # noqa: E402
    D = A.load("confirm_ensemble_v1")
    CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl")) if c.get("testable")}
    pair = sorted(D["fam"]["F-R2"]["discovered"])
    mc = json.load(open(MAIN / "results/posthoc/MA/mapping_consensus.json"))["tests"]
    mkey = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
    cat = {mkey[t]["claim_id"]: v["Q9"] for t, v in mc.items()}
    assert len(pair) == 281 and set(pair) == set(cat)
    famR2, famME = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
    sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
    import ma_audit as MA  # noqa: E402  (source consensus and fitted cohorts, as plan RC-1)
    src, _ = MA.source_consensus()
    conf = {c: sorted(set(src[str(CL[c]["pmid"])]["used"] or ()) & MA.fitted(D["claims"][c])) for c in pair}
    rep, chk = {}, Counter()
    for cid in pair:
        r, c = D["claims"].get(cid), CL.get(cid)
        x = dict(h1bR2=None, sbME=None, bME=None, rho_rep=None, cat=cat[cid], O=bool(famR2[cid]), Q=bool(famME[cid]),
                 evidence=(c or {}).get("evidence"), srcx=bool(conf.get(cid)),
                 binary=bool(c) and c["form"] == "M-sub" and c["record"]["readings"]["R2"][0]["mod"]["kind"] != "continuous")
        if r and r.get("ok") and c is not None:
            r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
            r2s, mes = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
            if len(r2o) == len(r2s) and len(meo) == len(mes):
                o, h1 = r2o[0], r2s[0]["h1"]
                j = next((k for k, m in enumerate(meo) if key_m(m) == key_m(o)), None)
                bR2 = (o.get("std") or {}).get("b")
                bME = (meo[j].get("std") or {}).get("b") if j is not None else None
                if bR2 is not None:
                    x["h1bR2"] = h1 * bR2
                    chk["r2_n"] += 1
                    chk["r2_pos"] += h1 * bR2 > 0
                if bME is not None:
                    x["bME"], x["sbME"] = bME, mes[j]["s"] * bME
                    chk["me_n"] += 1
                    chk["me_pos"] += mes[j]["s"] * bME > 0
                if bR2 is not None and bME:
                    x["rho_rep"] = h1 * bR2 / abs(bME)
        rep[cid] = x
    ph = json.load(open(MAIN / "results/posthoc/PH_B_ensemble_v1/ph_fig3.json"))
    assert (chk["r2_pos"], chk["r2_n"]) == (ph["B1_r2"]["x"], ph["B1_r2"]["n"]), (dict(chk), ph["B1_r2"])
    assert (chk["me_pos"], chk["me_n"]) == (ph["B1_me"]["x"], ph["B1_me"]["n"]), (dict(chk), ph["B1_me"])
    chk["source_excluded"] = sum(bool(v) for v in conf.values())
    assert chk["source_excluded"] == 19, chk                     # the 19 claims of plan RC-1
    return rep, dict(chk)


# ------------------------------------------------------------------------------------------------ statistics
def cboot(items, stat, seed=SEED, nb=B):
    """cluster bootstrap over papers: items = [(paper, payload)], stat(list of payloads) -> tuple of floats."""
    papers = sorted({p for p, _ in items})
    by = {p: [x for q, x in items if q == p] for p in papers}
    rng = np.random.default_rng(seed)
    point = stat([x for _, x in items])
    reps = []
    for _ in range(nb):
        pick = rng.integers(0, len(papers), len(papers))
        xs = [x for i in pick for x in by[papers[i]]]
        reps.append(stat(xs))
    R = np.array(reps, dtype=float)
    ci = [(float(np.nanpercentile(R[:, k], 2.5)), float(np.nanpercentile(R[:, k], 97.5))) for k in range(R.shape[1])]
    return point, ci


def o1(rows):
    """rows: [(paper, rho_orig, rho_rep)] -> medians, median paired difference, share rho_rep < rho_orig (with CIs)."""
    if not rows:
        return dict(n=0)

    def st(xs):
        a = np.array([x[0] for x in xs]); b = np.array([x[1] for x in xs])  # noqa: E702
        return (float(np.median(a)), float(np.median(b)), float(np.median(a - b)), float(np.mean(b < a)))
    pt, ci = cboot([(p, (a, b)) for p, a, b in rows], st)
    return dict(n=len(rows), papers=len({p for p, _, _ in rows}), median_rho_orig=pt[0], ci_rho_orig=ci[0],
                median_rho_rep=pt[1], ci_rho_rep=ci[1], median_diff=pt[2], ci_diff=ci[2], share_rep_lt_orig=pt[3],
                ci_share=ci[3])


def o3(rows):
    """rows: [(paper, k)] -> median k with CI, share k < 1."""
    if not rows:
        return dict(n=0)
    st = lambda xs: (float(np.median(xs)), float(np.mean(np.array(xs) < 1)))  # noqa: E731
    pt, ci = cboot(rows, st)
    return dict(n=len(rows), median_k=pt[0], ci_k=ci[0], share_k_lt_1=pt[1], ci_share=ci[1])


def reading(r):
    if not r.get("n"):
        return "no convertible claim"
    lo, hi = r["ci_diff"]
    if lo > 0:
        return "larger: the source papers reported modifications larger, relative to their main effects, than the replication observed"
    if hi < 0:
        return "smaller: the source papers reported modifications smaller, relative to their main effects, than the replication observed"
    return "similar: the two relative sizes were similar"


# ------------------------------------------------------------------------------------------------ analysis
def analyze(V, rep, oekey, full=None):
    """V: versions of extraction rows; rep: claim_id -> replication; oekey: P claim id -> claim_id. -> (J, per-claim rows)."""
    cids = sorted(oekey)
    paper = {c: c[:4] for c in cids}

    def table(rows_of):
        T = {}
        for c in cids:
            d = derive(rows_of[c])
            x = rep[oekey[c]]
            d.update(paper=paper[c], claim_id=oekey[c], rho_rep=x["rho_rep"], h1bR2=x["h1bR2"], cat=x["cat"],
                     abs_rho_rep=(abs(x["rho_rep"]) if x["rho_rep"] is not None else None), O=x.get("O"), Q=x.get("Q"),
                     evid=x.get("evidence"), binary=x.get("binary"), srcx=x.get("srcx"),
                     k=(x["h1bR2"] / d["I_std"] if (d["I_std"] and x["h1bR2"] is not None) else None))
            T[c] = d
        return T
    T = table(V["adjudicated"])
    pairs = lambda TT, sel=lambda d: True: [(d["paper"], d["rho"], d["rho_rep"]) for d in TT.values()  # noqa: E731
                                            if d["conv"] and d["rho_rep"] is not None and sel(d)]
    ks = lambda TT, sel=lambda d: True: [(d["paper"], d["k"]) for d in TT.values() if d["k"] is not None and sel(d)]  # noqa: E731
    J = {}
    J["O1"] = o1(pairs(T))
    J["O1"]["reading"] = reading(J["O1"])
    formal = [d for c, d in T.items() if d["e1"] in ("interaction_test", "both")]
    sigs = [sig05(V["adjudicated"][c].get("E5 p")) for c, d in T.items() if d["e1"] in ("interaction_test", "both")]
    J["O2"] = dict(claims=len(T), E1=dict(Counter(d["e1"] for d in T.values())),
                   convertible=sum(d["conv"] for d in T.values()),
                   convertible_with_rho_rep=len(pairs(T)),
                   not_convertible_why=dict(Counter(d["why"] for d in T.values() if not d["conv"])),
                   I_from=dict(Counter(d["src"] for d in T.values() if d["conv"])),
                   with_se_or_ci=sum(d["conv"] and d["unc"] for d in T.values()),
                   standardized_I=sum(d["I_std"] is not None for d in T.values()),
                   metric_convertible=dict(Counter(d["metric"] for d in T.values() if d["conv"])),
                   formal_tests=len(formal), formal_with_p=sum(s is not None for s in sigs),
                   formal_p_lt_05=sum(s is True for s in sigs),
                   share_formal_p_lt_05=(sum(s is True for s in sigs) / max(1, sum(s is not None for s in sigs))),
                   papers_with_any_convertible=len({d["paper"] for d in T.values() if d["conv"]}))
    J["O3"] = o3(ks(T))
    strata = {"strict_or_related": lambda d: d["cat"] in ("strict", "related"),
              "interaction_test": lambda d: d["e1"] in ("interaction_test", "both"),
              "subgroup_only": lambda d: d["e1"] == "subgroup_estimates"}
    J["O4"] = {s: dict(O1=o1(pairs(T, f)), O3=o3(ks(T, f)), convertible=sum(d["conv"] and f(d) for d in T.values()),
                       claims=sum(f(d) for d in T.values())) for s, f in strata.items()}
    J["O5"] = {e: dict(Counter("claimed" if d["h1bR2"] > 0 else "opposite" if d["h1bR2"] < 0 else "zero"
                               for d in T.values() if d["e14"] == e and d["h1bR2"] is not None))
               for e in ("agrees", "reversed", "unclear", "not_applicable")}
    J["O5"]["no_rep_estimate"] = sum(d["h1bR2"] is None for d in T.values())
    P = pairs(T)
    if P:
        a, b = np.array([x[1] for x in P]), np.array([x[2] for x in P])
        qa, qb = np.percentile(a, [5, 95]), np.percentile(b, [5, 95])
        trim = lambda d: qa[0] <= d["rho"] <= qa[1] and qb[0] <= d["rho_rep"] <= qb[1]  # noqa: E731
    else:
        trim = lambda d: True  # noqa: E731
    J["O6"] = dict(no_figure=o1(pairs(T, lambda d: not d["fig"])), trimmed=o1(pairs(T, trim)))
    if DISS in V["adjudicated"]:
        rows7 = {c: V["adjudicated"][c] for c in cids}
        p13 = next(c for c in cids if c.startswith("P013"))
        rows7[p13] = V["adjudicated"][DISS]
        T7 = table(rows7)
        J["O7"] = dict(O1=o1(pairs(T7)), dissertation_claim=dict(conv=T7[p13]["conv"], why=T7[p13]["why"]))
    J["O8"] = {}
    for who in ("YH", "SL"):
        Tw = table({c: V[who][c] for c in cids})
        J["O8"][who] = dict(O1=o1(pairs(Tw)), O3=o3(ks(Tw)))
    # OE-A3: O9 sensitivity analyses
    J["O9"] = dict(a_unsigned=o1([(d["paper"], d["abs_rho"], d["abs_rho_rep"]) for d in T.values()
                                  if d["conv"] and d["rho_rep"] is not None]),
                   b_binary=o1(pairs(T, lambda d: d["binary"])),
                   c_direct=o1(pairs(T, lambda d: d["src"] == "E5" and d["Msrc"] == "E8")),
                   e_source_clean=o1(pairs(T, lambda d: not d["srcx"])), d_full={})
    for who, rows in (full or {}).items():
        Tf = table({c: rows[c] for c in cids})
        J["O9"]["d_full"][who] = dict(O1=o1(pairs(Tf)), O3=o3(ks(Tf)))
    # OE-A3: O10 abstract vs full-text formal interaction tests
    def grp(sel):
        S = [d for d in T.values() if sel(d)]
        if not S:
            return dict(n=0)
        pt, ci = cboot([(d["paper"], (d["O"], d["Q"])) for d in S],
                       lambda xs: (float(np.mean([x[0] for x in xs])), float(np.mean([x[1] for x in xs]))))
        return dict(n=len(S), O=sum(d["O"] for d in S), Q=sum(d["Q"] for d in S), share_O=pt[0], ci_O=ci[0],
                    share_Q=pt[1], ci_Q=ci[1])
    ab = lambda d: d["evid"] == "interaction_reported"  # noqa: E731
    ft = lambda d: d["e1"] in ("interaction_test", "both")  # noqa: E731
    sr = lambda d: d["cat"] in ("strict", "related")  # noqa: E731
    J["O10"] = dict(table={f"abstract {'formal' if a else 'other'} / full text {'formal' if f else 'other'}":
                           sum(ab(d) == a and ft(d) == f for d in T.values()) for a in (True, False) for f in (True, False)},
                    full_formal=grp(ft), full_other=grp(lambda d: not ft(d)),
                    abstract_formal=grp(ab), abstract_other=grp(lambda d: not ab(d)),
                    abstract_other_full_formal=grp(lambda d: not ab(d) and ft(d)),
                    sr_full_formal=grp(lambda d: sr(d) and ft(d)), sr_full_other=grp(lambda d: sr(d) and not ft(d)))
    return J, T


def write_text(J, chk):
    f = lambda r: (f"n {r['n']} claims ({r.get('papers')} papers): median rho_orig {r['median_rho_orig']:.3f} "  # noqa: E731
                   f"[{r['ci_rho_orig'][0]:.3f}, {r['ci_rho_orig'][1]:.3f}]; median rho_rep {r['median_rho_rep']:.3f} "
                   f"[{r['ci_rho_rep'][0]:.3f}, {r['ci_rho_rep'][1]:.3f}]; median paired difference {r['median_diff']:.3f} "
                   f"[{r['ci_diff'][0]:.3f}, {r['ci_diff'][1]:.3f}]; share rho_rep < rho_orig {r['share_rep_lt_orig']:.3f} "
                   f"[{r['ci_share'][0]:.3f}, {r['ci_share'][1]:.3f}]") if r.get("n") else "n 0"
    g = lambda r: (f"n {r['n']}: median k {r['median_k']:.3f} [{r['ci_k'][0]:.3f}, {r['ci_k'][1]:.3f}]; share k < 1 "  # noqa: E731
                   f"{r['share_k_lt_1']:.3f} [{r['ci_share'][0]:.3f}, {r['ci_share'][1]:.3f}]") if r.get("n") else "n 0"
    L = ["POST HOC OE (plan sha 8ac68eff; amendments OE-A1, OE-A2). Bootstrap over papers, 2,000 resamples, seed 20261121.",
         f"code check: replication loader reproduces the stored PH-B1 counts {chk}", "",
         "O1 (primary): " + f(J["O1"]), "   reading (step 8): " + J["O1"]["reading"], "",
         "O2 coverage: " + json.dumps(J["O2"]), "", "O3 shrinkage ratio k: " + g(J["O3"]), ""]
    for s, r in J["O4"].items():
        L += [f"O4 {s} ({r['convertible']} convertible of {r['claims']}): O1 " + f(r["O1"]), f"   O3 " + g(r["O3"])]
    L += ["", "O5 direction (E14 x sign of the aligned replication estimate): " + json.dumps(J["O5"]), "",
          "O6 without figure-read numbers: " + f(J["O6"]["no_figure"]), "O6 trimmed 5% each side: " + f(J["O6"]["trimmed"])]
    if "O7" in J:
        L.append(f"O7 with the P013 dissertation ({J['O7']['dissertation_claim']}): " + f(J["O7"]["O1"]))
    for who, r in J["O8"].items():
        L += [f"O8 disagreeing claims from {who}: O1 " + f(r["O1"]), "   O3 " + g(r["O3"])]
    if "O9" in J:
        L += ["", "OE-A3 sensitivity analyses:", "O9a unsigned ratios: " + f(J["O9"]["a_unsigned"]),
              "O9b binary modifiers only: " + f(J["O9"]["b_binary"]), "O9c direct estimates only (E5 and E8): " + f(J["O9"]["c_direct"]),
              "O9e without source-cohort claims: " + f(J["O9"]["e_source_clean"])]
        for who, r in J["O9"]["d_full"].items():
            L += [f"O9d complete extraction of {who}: O1 " + f(r["O1"]), "   O3 " + g(r["O3"])]
        h = lambda r: (f"n {r['n']}: modifications replicated {r['O']} ({r['share_O']:.3f} [{r['ci_O'][0]:.3f}, {r['ci_O'][1]:.3f}]), "  # noqa: E731
                       f"main effects detected {r['Q']} ({r['share_Q']:.3f} [{r['ci_Q'][0]:.3f}, {r['ci_Q'][1]:.3f}])") if r.get("n") else "n 0"
        L += ["", "O10 abstract vs full-text formal interaction test: " + json.dumps(J["O10"]["table"])]
        for k in ("full_formal", "full_other", "abstract_formal", "abstract_other", "abstract_other_full_formal",
                  "sr_full_formal", "sr_full_other"):
            L.append(f"   {k}: " + h(J["O10"][k]))
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ fictional test
def selftest():
    RED = ["E1 analysis found", "E2 design", "E3 model", "E4 metric"] + \
          [f"E{k} {f}" for k in (5, 6, 7, 8) for f in ("est", "se", "ci_low", "ci_high", "p")] + \
          ["E6 n", "E7 n", "E8 N", "E11 SD X", "E11 SD Y", "E13 figure only", "E14 direction"]

    def row(**kw):
        r = {h: "" for h in RED}
        r.update({k.replace("_", " "): v for k, v in kw.items()})
        return r
    U, S_, R_, O_ = "unstandardized_beta", "standardized_beta", "correlation_r", "odds_ratio"
    agreed = {
        "P001a": row(E1_analysis_found="interaction_test", E4_metric=U, **{"E5 est": "−0.12", "E5 se": "0.05", "E5 p": "0.03",
                     "E8 est": "-0.11", "E11 SD X": "1.0", "E11 SD Y": "2.0", "E14 direction": "agrees", "E13 figure only": "no"}),
        "P002a": row(E1_analysis_found="subgroup_estimates", E4_metric=O_, **{"E6 est": "2.0", "E7 est": "1.0", "E8 est": "1.5",
                     "E14 direction": "agrees", "E13 figure only": "no"}),
        "P003a": row(E1_analysis_found="subgroup_estimates", E4_metric=R_, **{"E6 est": "-0.41", "E7 est": "-0.09", "E6 n": "50",
                     "E7 n": "150", "E14 direction": "reversed", "E13 figure only": "no"}),
        "P004a": row(E1_analysis_found="interaction_test", E4_metric="other", **{"E5 est": "4.2", "E8 est": "2.0", "E14 direction": "agrees"}),
        "P005a": row(E1_analysis_found="interaction_test", E4_metric=U, **{"E5 est": "0.3", "E8 est": "0.2", "E14 direction": "unclear"}),
        "P006a": row(E1_analysis_found="mentioned_only", **{"E14 direction": "not_applicable"}),
        "P006b": row(E1_analysis_found="both", E4_metric=S_, **{"E5 est": "0.30", "E5 p": "<0.001", "E6 est": "0.4", "E7 est": "0.1",
                     "E8 est": "0.20", "E14 direction": "agrees", "E13 figure only": "yes"}),
        "P013a": row(E1_analysis_found="not_found", **{"E14 direction": "not_applicable"}),
        "P008a": row(E1_analysis_found="interaction_test", E4_metric=S_, **{"E5 est": "0.4", "E14 direction": "agrees",
                     "E13 figure only": "no"}),                       # OE-A3: standardized interaction, no main effect
    }
    final = {"P007a": row(E1_analysis_found="interaction_test", E4_metric=U, **{"E5 est": "0.5", "E5 p": "0.20", "E8 est": "1.0",
                          "E14 direction": "agrees", "E13 figure only": "no"}),
             DISS: row(E1_analysis_found="subgroup_estimates", E4_metric=U, **{"E6 est": "3", "E7 est": "1", "E8 est": "2",
                       "E14 direction": "agrees", "E13 figure only": "no"})}
    A_ = {"P007a": dict(final["P007a"], **{"E5 est": "0.8"}), DISS: row(E1_analysis_found="mentioned_only")}
    B_ = {"P007a": dict(final["P007a"], **{"E5 est": "0.2"}), DISS: dict(final[DISS])}
    a_is = {"P007a": "YH", DISS: "SL"}
    with tempfile.TemporaryDirectory() as td:
        wi = Workbook()
        ws = wi.active
        ws.title = "adjudication"
        ws.append(["claim"])
        pa = wi.create_sheet("agreed (no action)")
        pa.append(["claim", "status"] + RED)
        for c, r in agreed.items():
            pa.append([c, "agreed - no action"] + [r[h] for h in RED])
        bio = io.BytesIO()
        wi.save(bio)
        wr = Workbook()
        ws = wr.active
        ws.title = "adjudication"
        heads = ["claim", "row", "fields differ", "reason"] + RED
        ws.append(heads)
        for c in final:
            for tag, src in (("A", A_), ("B", B_), ("FINAL", final)):
                ws.append([c, tag, "x", "r" if tag == "FINAL" else ""] + [src[c][h] for h in RED])
        fr = Path(td) / "returned.xlsx"
        wr.save(fr)
        V = load_versions(bio.getvalue(), fr, a_is)
    oekey = {c: f"cl_{c}" for c in list(agreed) + ["P007a"]}
    rr = {"P001a": (0.02, 0.10, "strict"), "P002a": (0.1, 0.2, "related"), "P003a": (-0.05, 0.25, "not_a_test"),
          "P004a": (0.1, 0.1, "strict"), "P005a": (0.1, 0.1, "strict"), "P006a": (0.1, 0.1, "strict"),
          "P006b": (0.06, 0.3, "strict"), "P007a": (0.1, 1.0, "related"), "P013a": (0.1, 0.5, "related"),
          "P008a": (0.04, 0.2, "related")}
    flags = {"P001a": (True, True, "interaction_reported", True, False), "P002a": (False, True, "subgroup_contrast", True, False),
             "P003a": (False, False, "subgroup_contrast", False, False), "P006b": (False, True, "interaction_reported", True, True),
             "P007a": (False, False, "subgroup_contrast", True, False)}
    rep = {f"cl_{c}": dict(h1bR2=a, bME=b, rho_rep=a / abs(b), cat=k,
                           **dict(zip(("O", "Q", "evidence", "binary", "srcx"), flags.get(c, (False, False, "other", True, False)))))
           for c, (a, b, k) in rr.items()}
    J, T = analyze(V, rep, oekey, full={"YH": {c: V["YH"][c] for c in oekey}, "SL": {c: V["SL"][c] for c in oekey}})
    close = lambda x, y: abs(x - y) < 1e-4  # noqa: E731
    exp_rho = {"P001a": 0.12 / 0.11, "P002a": math.log(2) / math.log(1.5), "P003a": -0.32 / 0.17, "P006b": 1.5, "P007a": 0.5}
    for c, v in exp_rho.items():
        assert T[c]["conv"] and close(T[c]["rho"], v), (c, T[c])
    for c, why in (("P004a", "metric other"), ("P005a", "E14 unclear"), ("P006a", "mentioned_only"), ("P013a", "not_found")):
        assert not T[c]["conv"] and T[c]["why"] == why, (c, T[c])
    o = J["O1"]
    assert o["n"] == 5 and close(o["median_rho_orig"], 0.12 / 0.11) and close(o["median_rho_rep"], 0.2)
    assert close(o["median_diff"], 0.12 / 0.11 - 0.2) and close(o["share_rep_lt_orig"], 0.8)
    assert o["reading"].startswith(("larger", "similar"))
    assert J["O2"]["formal_tests"] == 6 and J["O2"]["formal_with_p"] == 3 and J["O2"]["formal_p_lt_05"] == 2
    assert J["O2"]["standardized_I"] == 3 and J["O2"]["I_from"] == {"E5": 3, "E6-E7": 2}
    assert J["O3"]["n"] == 3 and close(J["O3"]["median_k"], 0.2) and close(J["O3"]["share_k_lt_1"], 1.0)   # OE-A3
    assert close(T["P008a"]["k"], 0.1) and not T["P008a"]["conv"]
    u = J["O9"]["a_unsigned"]
    assert u["n"] == 5 and close(u["median_rho_orig"], 1.5) and close(u["median_rho_rep"], 0.2)
    assert J["O9"]["b_binary"]["n"] == 4 and J["O9"]["e_source_clean"]["n"] == 4
    assert J["O9"]["c_direct"]["n"] == 3                               # P001a, P006b, P007a: E5 and E8 printed
    assert J["O9"]["d_full"]["YH"]["O1"]["n"] == 5
    assert J["O10"]["full_formal"]["n"] == 6 and J["O10"]["full_formal"]["O"] == 1 and J["O10"]["abstract_formal"]["n"] == 2
    assert J["O10"]["table"]["abstract other / full text formal"] == 4
    assert close(J["O4"]["strict_or_related"]["O1"]["median_diff"], (0.12 / 0.11 - 0.2 + math.log(2) / math.log(1.5) - 0.5) / 2)
    assert close(J["O6"]["no_figure"]["median_diff"], (0.4 + 0.12 / 0.11 - 0.2) / 2)
    assert close(J["O7"]["O1"]["median_diff"], (0.8 + 0.12 / 0.11 - 0.2) / 2) and J["O7"]["O1"]["n"] == 6
    TY = {c: derive(V["YH"][c]) for c in ("P007a",)}
    TS = {c: derive(V["SL"][c]) for c in ("P007a",)}
    assert close(TY["P007a"]["rho"], 0.8) and close(TS["P007a"]["rho"], 0.2)
    assert J["O8"]["YH"]["O1"]["n"] == 5 and J["O5"]["reversed"] == {"opposite": 1}
    assert fnum("<0.001") is None and fnum("2.2e−2") == 0.022 and fnum("+0.3") == 0.3 and fnum("5%") == 5.0
    assert sig05("<0.001") is True and sig05("0.051") is False and sig05(">0.05") is False and sig05("<0.1") is None
    print("selftest passed (fictional sheets; hand-computed values reproduced)")
    print(write_text(J, {"fictional": True}).splitlines()[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    with zipfile.ZipFile(ZIP) as z:
        issued = z.read("original_estimates_v1_adjudication/adjudication_sheet_OE.xlsx")
    V = load_versions(issued, RETURNED, json.load(open(ADJKEY))["a_is"])
    oekey = {c: v["claim_id"] for c, v in json.load(open(OEKEY))["claims"].items()}
    assert len(oekey) == 281 and set(oekey) <= set(V["adjudicated"])
    rep, chk = load_rep()
    assert set(oekey.values()) == set(rep)
    full = {}                                                          # OE-A3 O9d: each extractor's complete extraction
    for who in ("YH", "SL"):
        rows = {}
        for b in range(1, 7):
            f = next((REC / who).glob(f"extraction_sheet_batch{b}_*.xlsx"))
            rows.update({r["claim"]: r for r in sheet_rows(load_workbook(f)["claims"])[1]})
        assert set(oekey) <= set(rows), who
        full[who] = rows
    J, T = analyze(V, rep, oekey, full=full)
    OUT.mkdir(parents=True, exist_ok=True)
    txt = write_text(J, chk)
    (OUT / "oe.txt").write_text(txt)                                   # OE-A3 run; the first run is kept as oe_run1.*
    json.dump(dict(J=J, code_check=chk), open(OUT / "oe.json", "w"), indent=1, default=float)
    cols = ["paper", "claim_id", "e1", "metric", "src", "e14", "fig", "I", "M", "rho", "rho_rep", "h1bR2", "I_std", "k",
            "cat", "conv", "why"]
    with open(OUT / "oe_claims.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["claim"] + cols)
        for c, d in sorted(T.items()):
            w.writerow([c] + [d.get(k) for k in cols])
    print(txt)


if __name__ == "__main__":
    main()
