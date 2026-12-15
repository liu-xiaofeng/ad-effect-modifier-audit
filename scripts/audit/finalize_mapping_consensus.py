#!/usr/bin/env python3
"""Plan MA step 5: final consensus ratings of the mapping-fidelity audit (281 tests). No test result is read.
Q9 and Q8 per test from: round 0 (both annotators' sheets agree in Q9 and Q8), round 1 (the two separately returned
round-1 consensus sheets agree in Q9 and Q8), round 2 (joint sheet, filled together, resolved = yes). Items Q1-Q7 and
Q10 are kept per annotator (not part of the consensus). Writes results/posthoc/MA/mapping_consensus.{json,txt}.
usage: PYTHONPATH=scratch/pylib_openpyxl finalize_mapping_consensus.py"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

sys.dont_write_bytecode = True
P4 = Path(__file__).resolve().parents[2]
F = {"SL0": P4 / "forms/mapping_audit_v1_SL/rating_sheet_mapping_audit_SL.xlsx",
     "YB0": P4 / "forms/mapping_audit_v1_YB/rating_sheet_mapping_audit_YB.xlsx",
     "SL1": P4 / "forms/mapping_consensus_v1_SL/consensus_sheet_mapping_audit_SL.xlsx",
     "YB1": P4 / "forms/mapping_consensus_v1_YB/consensus_sheet_mapping_audit_YB.xlsx",
     "J2": P4 / "forms/consensus_sheet_v2_joint.xlsx"}
OUT = P4 / "results/posthoc/MA"
ITEMS = ["Q1 claim", "Q2 exposure", "Q3 outcome", "Q4 modifier", "Q5 X-Y direction", "Q6 stronger in", "Q7 population",
         "Q8 own cohort in test", "Q8 which cohort", "Q9 OVERALL", "Q10 reasons"]


def load(p, sheet):
    ws = load_workbook(p)[sheet]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: {h: (str(v).strip() if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    S0, Y0 = load(F["SL0"], "ratings"), load(F["YB0"], "ratings")
    S1, Y1 = load(F["SL1"], "consensus"), load(F["YB1"], "consensus")
    J2 = load(F["J2"], "consensus_v2")
    assert all(v["JOINT: resolved"] == "yes" for v in J2.values())
    out, rounds, issues = {}, Counter(), []
    for t in sorted(S0):
        s, y = S0[t], Y0[t]
        rec = {"abstract": s["abstract"], "SL": {h: s[h] for h in ITEMS}, "YB": {h: y[h] for h in ITEMS}}
        if s["Q9 OVERALL"] == y["Q9 OVERALL"] and s["Q8 own cohort in test"] == y["Q8 own cohort in test"]:
            q9, q8, rnd = s["Q9 OVERALL"], s["Q8 own cohort in test"], 0
            which = sorted({c for c in (s["Q8 which cohort"], y["Q8 which cohort"]) if c})
            if q8 == "yes" and s["Q8 which cohort"] != y["Q8 which cohort"]:
                issues.append(f"{t}: Q8 yes, which cohort SL '{s['Q8 which cohort']}' vs YB '{y['Q8 which cohort']}' "
                              "(union kept)")
        elif t in J2:
            j = J2[t]
            q9, q8, rnd = j["JOINT: Q9 OVERALL"], j["JOINT: Q8 own cohort in test"], 2
            which = [c for c in [j["JOINT: Q8 which cohort"]] if c]
        else:
            a, b = S1[t], Y1[t]
            assert a["C: Q9 OVERALL"] == b["C: Q9 OVERALL"] and a["C: Q8 own cohort in test"] == b["C: Q8 own cohort in test"], t
            q9, q8, rnd = a["C: Q9 OVERALL"], a["C: Q8 own cohort in test"], 1
            which = sorted({c for c in (a["C: Q8 which cohort"], b["C: Q8 which cohort"]) if c})
        rec.update({"Q9": q9, "Q8": q8, "Q8_which": which, "round": rnd})
        out[t] = rec
        rounds[rnd] += 1
    q9 = Counter(v["Q9"] for v in out.values())
    q8 = Counter(v["Q8"] for v in out.values())
    res = {"n_tests": len(out), "rounds": {str(k): v for k, v in sorted(rounds.items())}, "Q9": dict(q9), "Q8": dict(q8),
           "issues": issues, "sources": {k: sha(v) for k, v in F.items()}, "tests": out}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "mapping_consensus.json", "w"), indent=1)
    L = [f"Mapping-fidelity audit, final consensus: {len(out)} tests",
         f"decided in round 0 (agreed) {rounds[0]}, round 1 (separate sheets agree) {rounds[1]}, round 2 (joint) {rounds[2]}",
         f"Q9: strict {q9['strict']}, related {q9['related']}, not_a_test {q9['not_a_test']}",
         f"Q8: {dict(q8)}; tests with Q8 = yes: {[t for t, v in out.items() if v['Q8'] == 'yes']}"]
    L += [f"issue: {i}" for i in issues]
    (OUT / "mapping_consensus.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
