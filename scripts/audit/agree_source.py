#!/usr/bin/env python3
"""Plan MA step 4 for the source check: agreement between the two raters on "used", per paper and cohort, before
consensus. Reads only the two returned source sheets (no test result).
Coding: cohorts_used = codes -> used; 'none' -> none used; blank with status 'unclear' -> undetermined (all cohorts
unknown for that rater; logged in README section 31). Agreement: kappa on the paper x cohort "used" indicator over the
papers that both raters determined; paper-level exact agreement of the used set. Consensus list: every paper whose used
set differs, or that one rater determined and the other did not (plan MA step 5).
Writes results/posthoc/MA/agreement_source.{json,txt}.
usage: PYTHONPATH=scratch/pylib_openpyxl agree_source.py"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

sys.dont_write_bytecode = True
P4 = Path(__file__).resolve().parents[2]
SHEETS = {"SL": P4 / "forms/source_check_SL/source_check_sheet_SL.xlsx",
          "YB": P4 / "forms/source_check_YB/source_check_sheet_YB.xlsx"}
CODES = ["ADNI", "ADNI_DOD", "A4LEARN", "AIBL", "HABS", "HABS_HD", "MCSA", "OASIS", "POINTER", "SCAN"]
OUT = P4 / "results/posthoc/MA"


def load(p):
    ws = load_workbook(p)["papers"]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: {h: (str(v).strip() if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]}


def used(x):
    cs = [c.strip() for c in re.split(r"[;,]", x["cohorts_used"]) if c.strip()]
    if not cs:
        return None  # undetermined (blank; status unclear)
    if [c.lower() for c in cs] == ["none"]:
        return frozenset()
    return frozenset(cs)


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in (0, 1))
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def boot(pairs_by_paper, B=2000, seed=20261121):
    rng = np.random.default_rng(seed)
    keys = list(pairs_by_paper)
    vals = []
    for _ in range(B):
        take = rng.choice(len(keys), len(keys), replace=True)
        a = [v for i in take for v in pairs_by_paper[keys[i]][0]]
        b = [v for i in take for v in pairs_by_paper[keys[i]][1]]
        k = kappa(a, b)
        if np.isfinite(k):
            vals.append(k)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    S, Y = load(SHEETS["SL"]), load(SHEETS["YB"])
    assert set(S) == set(Y) and len(S) == 195
    ids = sorted(S)
    uS, uY = {p: used(S[p]) for p in ids}, {p: used(Y[p]) for p in ids}
    both = [p for p in ids if uS[p] is not None and uY[p] is not None]
    pairs = {p: ([int(c in uS[p]) for c in CODES], [int(c in uY[p]) for c in CODES]) for p in both}
    a = [v for p in both for v in pairs[p][0]]
    b = [v for p in both for v in pairs[p][1]]
    per_cohort = {}
    for j, c in enumerate(CODES):
        x = [pairs[p][0][j] for p in both]
        y = [pairs[p][1][j] for p in both]
        per_cohort[c] = {"SL": sum(x), "YB": sum(y), "both": sum(1 for i, k in zip(x, y) if i and k),
                         "differ": sum(1 for i, k in zip(x, y) if i != k)}
    cons = [p for p in ids if uS[p] != uY[p]]
    res = {"papers": len(ids), "determined_by_both": len(both),
           "undetermined": {"SL": sum(uS[p] is None for p in ids), "YB": sum(uY[p] is None for p in ids),
                            "both": sum(uS[p] is None and uY[p] is None for p in ids)},
           "paper_set_agreement": float(np.mean([uS[p] == uY[p] for p in both])),
           "kappa_used": kappa(a, b), "kappa_used_ci": boot(pairs),
           "any_used": {"SL": sum(bool(uS[p]) for p in both), "YB": sum(bool(uY[p]) for p in both)},
           "per_cohort": per_cohort,
           "status": {"SL": dict(Counter(S[p]["status"] for p in ids)), "YB": dict(Counter(Y[p]["status"] for p in ids))},
           "possible_overlap_any": {"SL": sum(bool(S[p]["possible_overlap"]) and S[p]["possible_overlap"].lower() != "none"
                                              for p in ids),
                                    "YB": sum(bool(Y[p]["possible_overlap"]) and Y[p]["possible_overlap"].lower() != "none"
                                              for p in ids)},
           "consensus": {"n_papers": len(cons),
                         "set_differs": sum(1 for p in cons if uS[p] is not None and uY[p] is not None),
                         "determined_by_one": sum(1 for p in cons if (uS[p] is None) != (uY[p] is None)),
                         "papers": cons}}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "agreement_source.json", "w"), indent=1)
    L = [f"Plan MA step 4, source check, agreement before consensus: {len(ids)} papers; determined by both {len(both)}",
         f"undetermined (blank used, status unclear): SL {res['undetermined']['SL']}, YB {res['undetermined']['YB']}, "
         f"both {res['undetermined']['both']}",
         f"paper-level agreement of the used set (both determined): {res['paper_set_agreement']:.3f}",
         f"kappa on paper x cohort 'used' (10 cohorts): {res['kappa_used']:.2f} "
         f"({res['kappa_used_ci'][0]:.2f} to {res['kappa_used_ci'][1]:.2f}; bootstrap over papers)",
         f"papers with any of the ten cohorts used: SL {res['any_used']['SL']}, YB {res['any_used']['YB']}",
         "per cohort (SL / YB / both / differ): " + "; ".join(
             f"{c} {d['SL']}/{d['YB']}/{d['both']}/{d['differ']}" for c, d in per_cohort.items() if d['SL'] or d['YB']),
         f"status SL {res['status']['SL']}; YB {res['status']['YB']}",
         f"papers with a possible_overlap entry: SL {res['possible_overlap_any']['SL']}, YB {res['possible_overlap_any']['YB']}",
         f"to consensus: {len(cons)} papers (used set differs {res['consensus']['set_differs']}, determined by one only "
         f"{res['consensus']['determined_by_one']})"]
    (OUT / "agreement_source.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
