#!/usr/bin/env python3
"""POST HOC MG-A2 (provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.txt): the named-group split with the
source cohorts confirmed in the full texts removed. R2 and ME discoveries after removal exactly as plan MA
(ma_audit.cleaned_flags); R1 e-values from the remaining chunks (analyze_main_A1.option_e) with e-BH over the 226 claims
of plan RS-1; R2 verdicts from the estimates pooled over the remaining chunks (engine p4_core.pool). Stored chunk-level
aggregates of the ensemble annotation only. Aggregates only. usage: mg_a2.py"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A  # noqa: E402
import ma_audit as MA  # noqa: E402
import p4_core as pc  # noqa: E402

OUT = MAIN / "results/posthoc/MG"
VER = ("replicated", "bounded_small", "inconclusive")


def rows_of(opt, drop):
    return [dict(b=t["b_std"], se=t["se_std"], n=t["n"], chunk=t["chunk"], logit=t.get("logit_std"), converged=t.get("conv_std", True))
            for t in opt["chunks"] if not t["failed"] and t["chunk"].split("|")[0] not in drop]


def verdict_R2(c, D, recs, discovered, drop):
    """Sealed rule (engine _bounded and verdicts) on the estimates pooled over the remaining chunks."""
    if discovered:
        return "replicated"
    lim = math.log(1.5) if recs[c]["record"]["readings"]["R2"][0]["y_mode"] == "binary" else 0.15
    opts = [o for o in D["claims"][c]["ev"]["R2"]["options"] if A.option_e(o, tuple(drop)) is not None]
    pooled = [pc.pool(rows_of(o, drop), "n") for o in opts]
    if not pooled or all(p["b"] is None for p in pooled):
        return "inconclusive"
    if any(p["b"] is None for p in pooled):
        return "inconclusive"
    return "bounded_small" if all(-lim < p["lo90"] and p["hi90"] < lim for p in pooled) else "inconclusive"


def main():
    D = A.load("confirm_ensemble_v1")
    recs = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
    famR2, famME, ver = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"], D["ver"]
    pair = sorted(famR2)
    assert len(pair) == 281 and set(pair) == set(famME)
    # release copy: the cohorts of the source check (plan MA) from the released table forms/audit_release/
    # source_cohort_consensus.csv ("none" = no cohort of the study, empty = not settled; both give an empty set below,
    # as the empty and the missing lists of results/posthoc/MA/source_consensus.json, which is not released, do)
    src = {r["pmid"]: {"used": [x for x in r["cohorts_used"].split("; ") if x and x != "none"]}
           for r in csv.DictReader(open(MAIN / "forms/audit_release/source_cohort_consensus.csv", encoding="utf-8"))}
    # release copy: the plan-MA consensus Q9 of each claim from the released table forms/audit_release/
    # mapping_audit_consensus.csv (results/posthoc/MA/mapping_consensus.json joined to claim ids through the audit key,
    # which is not released; the same values)
    q9 = {r["claim_id"]: r["Q9 OVERALL"]
          for r in csv.DictReader(open(MAIN / "forms/audit_release/mapping_audit_consensus.csv", encoding="utf-8"))}
    pmid = {c: str(recs[c]["pmid"]) for c in pair}
    used = {c: set(src[pmid[c]]["used"] or ()) for c in pair}
    # ---- R2 and ME after removal: plan MA unchanged
    conf = {c: sorted(used[c] & MA.fitted(D["claims"][c])) for c in pair}
    fl, _ = MA.cleaned_flags(D, pair, conf)
    aud = [c for c in pair if q9[c] in ("strict", "related")]
    assert (sum(fl["R2"].values()), sum(fl["ME"].values())) == (6, 145)
    assert (sum(fl["R2"][c] for c in aud), sum(fl["ME"][c] for c in aud), len(aud)) == (3, 102, 185)
    # ---- code check: without removal the sealed R2 verdicts are reproduced
    bad = [c for c in pair if verdict_R2(c, D, recs, bool(famR2[c]), ()) != ver[c]["R2"]]
    assert not bad, ("sealed R2 verdicts not reproduced", len(bad), bad[:5])
    # ---- R1: the 226 claims of plan RS-1
    r1ids = [c for c in pair if D["claims"][c].get("ok") and "R1" in D["claims"][c]["ev"] and D["claims"][c]["ev"]["R1"].get("e") is not None]
    f0, _ = A.ebh_flags({c: D["claims"][c]["ev"]["R1"]["e"] for c in r1ids})
    assert (len(r1ids), sum(f0.values())) == (226, 96)
    e1, nochunk = {}, []
    for c in r1ids:
        es = [A.option_e(o, tuple(used[c])) for o in D["claims"][c]["ev"]["R1"]["options"]]
        es = [x for x in es if x is not None]
        if not es:
            nochunk.append(c)
        e1[c] = min(es) if es else 1.0
    f1, t1 = A.ebh_flags(e1)
    touched = [c for c in r1ids if f0[c] and used[c] & {t["chunk"].split("|")[0] for o in D["claims"][c]["ev"]["R1"]["options"]
                                                      for t in o["chunks"] if not t["failed"]}]
    J = dict(R2_after=int(sum(fl["R2"].values())), ME_after=int(sum(fl["ME"].values())), R1_e_BH_depth=t1,
             R1_claims_left_without_chunk=len(nochunk), R1_discovered_before=96,
             R1_discovered_before_that_used_a_source_cohort=dict(all=len(touched), strict_or_related=sum(q9[c] in ("strict", "related") for c in touched)),
             sets={})
    L = ["POST HOC MG-A2 (amendments file sha %s). Aggregates only." % open(
        MAIN / "provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.sha256").read()[:8], "",
         "code checks passed: R2 6 and ME 145 after removal (plan MA), 3 and 102 among the 185; sealed R2 verdicts reproduced for 281; R1 226 / 96 without removal",
         "R1-discovered claims of plan RS-1 whose R1 reading had used a confirmed source cohort: %d of 96 (%d of the 66 judged strict or related)" % (
             len(touched), J["R1_discovered_before_that_used_a_source_cohort"]["strict_or_related"]),
         "R1 claims left without any chunk after removal: %d (kept with e = 1)" % len(nochunk), "",
         "set | R1 claims with a chunk | R1 discovered | R2 replicated / bounded small / inconclusive"]
    for tag, cats in (("all", ("strict", "related", "not_a_test")), ("strict or related", ("strict", "related")), ("strict", ("strict",))):
        a = [c for c in r1ids if q9[c] in cats]
        d = [c for c in a if f1[c]]
        k = Counter(verdict_R2(c, D, recs, bool(fl["R2"][c]), conf[c]) for c in d)
        s = {v: int(k.get(v, 0)) for v in VER}
        J["sets"][tag] = dict(with_R1_and_chunk=len([c for c in a if c not in nochunk]), R1_discovered=len(d), **s)
        L.append("   %-18s %3d | %3d | %d / %d / %d" % (tag, J["sets"][tag]["with_R1_and_chunk"], len(d), s["replicated"], s["bounded_small"], s["inconclusive"]))
    (OUT / "mg_a2.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "mg_a2.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
