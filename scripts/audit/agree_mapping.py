#!/usr/bin/env python3
"""Plan MA step 4: agreement between the two annotators of the mapping-fidelity audit, before consensus.
Reads only the two returned rating sheets (no test result). Per item: percent agreement and Cohen's kappa, with a
percentile bootstrap over abstracts (2,000 resamples, seed 20261121). Q9: three-level kappa (primary), strict vs other,
not_a_test vs other. Writes results/posthoc/MA/agreement.{json,txt} and the list of tests that go to consensus
(Q9 or Q8 differs; plan MA step 5).
usage: PYTHONPATH=scratch/pylib_openpyxl agree_mapping.py"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

sys.dont_write_bytecode = True
P4 = Path(__file__).resolve().parents[2]
SHEETS = {"SL": P4 / "forms/mapping_audit_v1_SL/rating_sheet_mapping_audit_SL.xlsx",
          "YB": P4 / "forms/mapping_audit_v1_YB/rating_sheet_mapping_audit_YB.xlsx"}
OUT = P4 / "results/posthoc/MA"
ITEMS = ["Q1 claim", "Q2 exposure", "Q3 outcome", "Q4 modifier", "Q5 X-Y direction", "Q6 stronger in", "Q7 population",
         "Q8 own cohort in test", "Q9 OVERALL"]


def load(p):
    ws = load_workbook(p)["ratings"]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: {h: (str(v).strip() if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def boot(a, b, groups, f, B=2000, seed=20261121):
    rng = np.random.default_rng(seed)
    a, b, groups = np.asarray(a), np.asarray(b), np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(B):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        v = f(a[take], b[take])
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]


def main():
    S, Y = load(SHEETS["SL"]), load(SHEETS["YB"])
    assert set(S) == set(Y) and len(S) == 281
    ids = sorted(S)
    res = {"n_tests": len(ids), "n_abstracts": len({S[i]["abstract"] for i in ids}), "items": {}}
    for it in ITEMS:
        keep = [i for i in ids if S[i][it] and Y[i][it]]
        a, b = [S[i][it] for i in keep], [Y[i][it] for i in keep]
        g = [S[i]["abstract"] for i in keep]
        res["items"][it] = {"n": len(keep), "agree": float(np.mean(np.array(a) == np.array(b))),
                            "kappa": kappa(a, b), "kappa_ci": boot(a, b, g, kappa),
                            "SL": dict(Counter(a)), "YB": dict(Counter(b))}
    q9a, q9b = [S[i]["Q9 OVERALL"] for i in ids], [Y[i]["Q9 OVERALL"] for i in ids]
    g = [S[i]["abstract"] for i in ids]
    for name, lvl in (("Q9 strict vs other", "strict"), ("Q9 not_a_test vs other", "not_a_test")):
        a, b = [x == lvl for x in q9a], [x == lvl for x in q9b]
        res["items"][name] = {"n": len(ids), "agree": float(np.mean(np.array(a) == np.array(b))),
                              "kappa": kappa(a, b), "kappa_ci": boot(a, b, g, kappa)}
    cross = Counter((S[i]["Q9 OVERALL"], Y[i]["Q9 OVERALL"]) for i in ids)
    res["Q9_cross_SL_by_YB"] = {f"{k[0]}|{k[1]}": v for k, v in sorted(cross.items())}
    to_cons = [i for i in ids if S[i]["Q9 OVERALL"] != Y[i]["Q9 OVERALL"]
               or S[i]["Q8 own cohort in test"] != Y[i]["Q8 own cohort in test"]]
    res["consensus"] = {"n_tests": len(to_cons),
                        "Q9_differs": sum(S[i]["Q9 OVERALL"] != Y[i]["Q9 OVERALL"] for i in ids),
                        "Q8_differs": sum(S[i]["Q8 own cohort in test"] != Y[i]["Q8 own cohort in test"] for i in ids),
                        "n_abstracts": len({S[i]["abstract"] for i in to_cons}), "tests": to_cons}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "agreement.json", "w"), indent=1)
    L = [f"Plan MA step 4, agreement before consensus: {res['n_tests']} tests, {res['n_abstracts']} abstracts",
         f"{'item':26s} {'n':>4s} {'agree':>6s} {'kappa':>6s}  95% CI (bootstrap over abstracts)"]
    for it, d in res["items"].items():
        ci = d["kappa_ci"]
        cis = f"{ci[0]:.2f} to {ci[1]:.2f}" if ci[0] is not None else "n/a"
        L.append(f"{it:26s} {d['n']:4d} {d['agree']:6.3f} {d['kappa']:6.2f}  {cis}")
    L.append("Q9 marginals: SL " + json.dumps(res["items"]["Q9 OVERALL"]["SL"]) + "; YB " +
             json.dumps(res["items"]["Q9 OVERALL"]["YB"]))
    L.append("Q9 cross-table (SL|YB): " + json.dumps(res["Q9_cross_SL_by_YB"]))
    c = res["consensus"]
    L.append(f"To consensus: {c['n_tests']} tests in {c['n_abstracts']} abstracts (Q9 differs {c['Q9_differs']}, "
             f"Q8 differs {c['Q8_differs']})")
    (OUT / "agreement.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
