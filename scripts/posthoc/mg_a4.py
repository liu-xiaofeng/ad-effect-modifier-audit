#!/usr/bin/env python3
"""POST HOC MG-A4 (provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.txt): the reason codes that the two
annotators of the audit recorded for a looser test (question 10; a code named by either annotator), for the tests judged
strict or related and, within them, for the tests about sex and about clinical stage by the sealed verdict of the
modification. No rating is changed. Aggregates only. usage: mg_a4.py"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
OUT = MAIN / "results/posthoc/MG"
CODES = ("population", "measure", "coding", "region", "direction", "time", "construct", "other")


def codes(s):
    return {x.strip() for x in str(s or "").split(";") if x.strip()}


def main():
    base = MAIN / "confirm/confirm_ensemble_v1"
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    ver = json.load(open(base / "SEALED/families_verdicts.json"))["verdicts"]
    # release copy: Q9 and the reason codes of question 10 (a code named by either annotator, as in Supplementary Table
    # 2) of each claim from the released table forms/audit_release/mapping_audit_consensus.csv (the consensus file joined
    # to claim ids through the audit key, which is not released; the same values)
    q9, q10 = {}, {}
    for r in csv.DictReader(open(MAIN / "forms/audit_release/mapping_audit_consensus.csv", encoding="utf-8")):
        q9[r["claim_id"]] = r["Q9 OVERALL"]
        q10[r["claim_id"]] = codes(r["Q10 reasons (as used in Supplementary Table 2)"])
    assert len(q9) == 281
    allc = Counter(k for c in q10 for k in q10[c])
    assert [allc[k] for k in CODES] == [172, 133, 111, 74, 58, 35, 21, 18], {k: allc[k] for k in CODES}      # Supplementary Table 2
    aud = [c for c in q9 if q9[c] in ("strict", "related")]
    sets = [("strict or related, all", aud)]
    for fam, lab in (("sex", "sex"), ("clinical_stage", "clinical stage")):
        for v, vl in (("bounded_small", "bounded small"), ("inconclusive", "inconclusive")):
            sets.append(("%s, %s" % (lab, vl), [c for c in aud if res[c]["family"] == fam and ver[c]["R2"] == v]))
    J, L = {}, ["POST HOC MG-A4 (amendments file sha %s). Aggregates only." % open(
        MAIN / "provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.sha256").read()[:8], "",
        "reason codes named by either annotator (tests judged strict or related): set | n | strict | " + " / ".join(CODES)]
    for tag, cs in sets:
        k = Counter(x for c in cs for x in q10[c])
        J[tag] = dict(n=len(cs), strict=sum(q9[c] == "strict" for c in cs), **{x: int(k.get(x, 0)) for x in CODES})
        L.append("   %-30s %3d | %2d | %s" % (tag, len(cs), J[tag]["strict"], " / ".join(str(k.get(x, 0)) for x in CODES)))
    (OUT / "mg_a4.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "mg_a4.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
