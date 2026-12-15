#!/usr/bin/env python3
"""POST HOC MG-A3 (provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.txt): verdicts of the modification under
the population rules of plan NR-1b (stored results of results/posthoc/NR_1b_ens; no new fit, no e-BH re-run), by modifier
family and within the audited tests judged strict or related, beside the sealed verdicts of the same claims.
Aggregates only. usage: mg_a3.py"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
OUT = MAIN / "results/posthoc/MG"
VER = ("replicated", "bounded_small", "inconclusive")


def chunks_of(opt):
    return tuple(sorted((t["chunk"], t["n"]) for t in opt["chunks"] if not t["failed"]))


def main():
    base = MAIN / "confirm/confirm_ensemble_v1"
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    fv = json.load(open(base / "SEALED/families_verdicts.json"))
    ver = fv["verdicts"]
    recs = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
    pair = [c for c in fv["families"]["F-R2"]["discovered"] if c in fv["families"]["F-ME"]["discovered"]]
    # release copy: the plan-MA consensus Q9 of each claim from the released table forms/audit_release/
    # mapping_audit_consensus.csv (results/posthoc/MA/mapping_consensus.json joined to claim ids through the audit key,
    # which is not released; the same values)
    q9 = {r["claim_id"]: r["Q9 OVERALL"]
          for r in csv.DictReader(open(MAIN / "forms/audit_release/mapping_audit_consensus.csv", encoding="utf-8"))}
    T = {t["claim_id"]: t for t in map(json.loads, open(MAIN / "results/posthoc/NR_1b_ens/restricted_tests.jsonl"))}
    F = json.load(open(MAIN / "results/posthoc/NR_1b_ens/families_restricted.json"))["F-R2"]
    fam_ids = set(F["discovered"])
    assert len(fam_ids) == 234 and sum(map(bool, F["discovered"].values())) == 0, (len(fam_ids), sum(map(bool, F["discovered"].values())))
    assert fam_ids <= set(pair)

    def verdict(c):
        if F["discovered"][c]:
            return "replicated"
        lim = math.log(1.5) if recs[c]["record"]["readings"]["R2"][0]["y_mode"] == "binary" else 0.15
        opts = [o for o in T[c]["ev"]["R2"]["options"] if o["e"] is not None]
        if not opts or any(o["std"]["b"] is None for o in opts):
            return "inconclusive"
        return "bounded_small" if all(-lim < o["std"]["lo90"] and o["std"]["hi90"] < lim for o in opts) else "inconclusive"

    V = {c: verdict(c) for c in fam_ids}
    same = [c for c in fam_ids if T[c]["code"] == "ALL" and all(chunks_of(a) == chunks_of(b) for a, b in zip(T[c]["ev"]["R2"]["options"], res[c]["ev"]["R2"]["options"]))
            and len(T[c]["ev"]["R2"]["options"]) == len(res[c]["ev"]["R2"]["options"])]
    agree = sum(V[c] == ver[c]["R2"] or (ver[c]["R2"] == "replicated" and V[c] != "replicated") for c in same)
    strict_agree = sum(V[c] == ver[c]["R2"] for c in same)
    J = dict(testable_under_rules=len(fam_ids), rule_ALL_with_unchanged_chunks=len(same), of_these_same_verdict_as_sealed=strict_agree,
             of_these_same_or_sealed_replicated=agree, by_family={}, by_family_strict_or_related={}, same_claims={})
    L = ["POST HOC MG-A3 (amendments file sha %s). Aggregates only." % open(
        MAIN / "provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.sha256").read()[:8], "",
         "claims testable under the population rules of plan NR-1b: %d (0 discoveries); rule ALL with unchanged chunks: %d, of which the verdict equals the sealed one for %d (%d when a sealed replication, judged in another family, is set aside)" % (
             len(fam_ids), len(same), strict_agree, agree), ""]
    fams = sorted({res[c]["family"] for c in pair})
    for tag, key, keep in (("all paired claims", "by_family", lambda c: True), ("tests judged strict or related", "by_family_strict_or_related", lambda c: q9[c] in ("strict", "related"))):
        L.append("%s: family | paired | testable under the rules | replicated / bounded small / inconclusive | share bounded" % tag)
        for f in fams:
            a = [c for c in pair if res[c]["family"] == f and keep(c)]
            t = [c for c in a if c in fam_ids]
            k = Counter(V[c] for c in t)
            s = {v: int(k.get(v, 0)) for v in VER}
            J[key][f] = dict(paired=len(a), testable=len(t), **s)
            L.append("   %-18s %3d | %3d | %d / %d / %d | %s" % (f, len(a), len(t), s["replicated"], s["bounded_small"], s["inconclusive"],
                                                              ("%.3f" % (s["bounded_small"] / len(t))) if t else "-"))
        L.append("")
    L.append("the same claims before and after the rules (tests judged strict or related, testable under the rules): family | n | sealed bounded small | bounded small under the rules | of these with rule ALL")
    for f in ("sex", "clinical_stage"):
        t = [c for c in pair if res[c]["family"] == f and q9[c] in ("strict", "related") and c in fam_ids]
        b0 = sum(ver[c]["R2"] == "bounded_small" for c in t)
        b1 = [c for c in t if V[c] == "bounded_small"]
        lost = [c for c in t if ver[c]["R2"] == "bounded_small" and V[c] != "bounded_small"]
        J["same_claims"][f] = dict(n=len(t), sealed_bounded_small=b0, bounded_small_under_rules=len(b1), of_these_rule_ALL=sum(T[c]["code"] == "ALL" for c in b1),
                                   bounded_before_not_after=len(lost), papers_of_these=len({str(recs[c]["pmid"]) for c in lost}),
                                   sealed_bounded_small_not_testable=sum(ver[c]["R2"] == "bounded_small" for c in pair if res[c]["family"] == f
                                                                           and q9[c] in ("strict", "related") and c not in fam_ids))
        d = J["same_claims"][f]
        L.append("   %-18s %3d | %d | %d | %d  (bounded before and not after: %d claims from %d papers; sealed bounded small but not testable under the rules: %d)" % (
            f, d["n"], d["sealed_bounded_small"], d["bounded_small_under_rules"], d["of_these_rule_ALL"], d["bounded_before_not_after"], d["papers_of_these"],
            d["sealed_bounded_small_not_testable"]))
    (OUT / "mg_a3.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "mg_a3.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
