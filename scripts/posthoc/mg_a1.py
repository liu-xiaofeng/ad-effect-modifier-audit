#!/usr/bin/env python3
"""POST HOC MG-A1 (provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.txt): named-group detections by audit
category, verdicts by modifier family within the audited tests judged strict or related, and why a modification is
inconclusive (interval width against interval location). Sealed claim-level results of the ensemble annotation and the
audit consensus of plan MA; analyze_main_A1.ebh_flags unchanged; no e-BH re-run within a subset. Aggregates only.
usage: mg_a1.py"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import analyze_main_A1 as A  # noqa: E402

OUT = MAIN / "results/posthoc/MG"
VER = ("replicated", "bounded_small", "inconclusive")
B, SEED = 2000, 20261214


def split(ver, cs):
    k = Counter(ver[c]["R2"] for c in cs)
    return {v: int(k.get(v, 0)) for v in VER}


def why(c, res, recs):
    """'width' or 'location' for a claim with the sealed verdict inconclusive (amendment MG-A1, A1-3)."""
    lim = math.log(1.5) if recs[c]["record"]["readings"]["R2"][0]["y_mode"] == "binary" else 0.15
    opts = [o for o in res[c]["ev"]["R2"]["options"] if o["e"] is not None]
    if not opts or any(o["std"]["b"] is None or (o["std"]["hi90"] - o["std"]["lo90"]) >= 2 * lim for o in opts):
        return "width"
    return "location"


def main():
    base = MAIN / "confirm/confirm_ensemble_v1"
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    fv = json.load(open(base / "SEALED/families_verdicts.json"))
    famR2, famME, ver = fv["families"]["F-R2"]["discovered"], fv["families"]["F-ME"]["discovered"], fv["verdicts"]
    recs = {}
    for line in open(MAIN / "claims/ensemble_v1/claims.jsonl"):
        c = json.loads(line)
        if c.get("testable"):
            recs[c["claim_id"]] = c
    # release copy: the plan-MA consensus Q9 of each claim from the released table forms/audit_release/
    # mapping_audit_consensus.csv (results/posthoc/MA/mapping_consensus.json joined to claim ids through the audit key,
    # which is not released; the same values)
    q9 = {r["claim_id"]: r["Q9 OVERALL"]
          for r in csv.DictReader(open(MAIN / "forms/audit_release/mapping_audit_consensus.csv", encoding="utf-8"))}
    ids = [c for c in famR2 if c in famME]
    assert len(ids) == 281 and Counter(q9[c] for c in ids) == Counter(strict=13, related=172, not_a_test=96)
    J, L = {}, ["POST HOC MG-A1 (amendment sha %s). Aggregates only." % open(
        MAIN / "provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.sha256").read()[:8], ""]
    # ------------------------------------------------------------------------------------------------ A1-1
    eR1 = {c: res[c]["ev"]["R1"]["e"] for c in famR2
           if res.get(c, {}).get("ok") and "R1" in res[c]["ev"] and res[c]["ev"]["R1"].get("e") is not None}
    fR1, _ = A.ebh_flags(eR1)
    pair = [c for c in ids if c in fR1]
    r1 = [c for c in pair if fR1[c]]
    assert (len(pair), len(r1)) == (226, 96) and split(ver, r1) == dict(replicated=4, bounded_small=31, inconclusive=61)
    J["A1-1"] = {}
    L.append("A1-1 named-group detections by audit category: category | claims with R1 | R1 discovered | R2 replicated / bounded small / inconclusive")
    for tag, cats in (("all", ("strict", "related", "not_a_test")), ("strict or related", ("strict", "related")), ("strict", ("strict",)),
                      ("not a test of the claim", ("not_a_test",))):
        a = [c for c in pair if q9[c] in cats]
        d = [c for c in a if fR1[c]]
        s = split(ver, d)
        J["A1-1"][tag] = dict(with_R1=len(a), R1_discovered=len(d), **s)
        L.append("   %-24s %3d | %3d | %d / %d / %d" % (tag, len(a), len(d), s["replicated"], s["bounded_small"], s["inconclusive"]))
    L.append("")
    # ------------------------------------------------------------------------------------------------ A1-2
    aud = [c for c in ids if q9[c] in ("strict", "related")]
    fams = sorted({res[c]["family"] for c in ids})
    J["A1-2"] = dict(by_family={}, audit_categories={})
    L.append("A1-2 verdicts by modifier family within the %d audited tests judged strict or related: family | n | replicated / bounded small / inconclusive | share bounded" % len(aud))
    for f in fams:
        cs = [c for c in aud if res[c]["family"] == f]
        s = split(ver, cs)
        J["A1-2"]["by_family"][f] = dict(n=len(cs), **s)
        L.append("   %-18s %3d | %d / %d / %d | %s" % (f, len(cs), s["replicated"], s["bounded_small"], s["inconclusive"],
                                                     ("%.3f" % (s["bounded_small"] / len(cs))) if cs else "-"))
    for f in ("sex", "clinical_stage"):
        k = Counter(q9[c] for c in ids if res[c]["family"] == f)
        J["A1-2"]["audit_categories"][f] = {x: int(k.get(x, 0)) for x in ("strict", "related", "not_a_test")}
        L.append("   audit categories of the %s claims: %s" % (f, J["A1-2"]["audit_categories"][f]))
    cl = {}
    for c in aud:
        f = res[c]["family"]
        if f in ("sex", "clinical_stage"):
            d = cl.setdefault(str(recs[c]["pmid"]), np.zeros(4))
            j = 0 if f == "sex" else 2
            d[j] += ver[c]["R2"] == "bounded_small"
            d[j + 1] += 1
    M = np.array(list(cl.values()))
    rng = np.random.default_rng(SEED)
    S = M[rng.integers(len(M), size=(B, len(M)))].sum(1)
    ok = (S[:, 1] > 0) & (S[:, 3] > 0)
    diff = S[ok, 0] / S[ok, 1] - S[ok, 2] / S[ok, 3]
    tot = M.sum(0)
    obs = tot[0] / tot[1] - tot[2] / tot[3]
    ci = [float(v) for v in np.percentile(diff, [2.5, 97.5])]
    J["A1-2"]["sex_minus_stage_bounded"] = dict(diff=float(obs), ci95=ci, papers=len(M), resamples_skipped=int((~ok).sum()))
    L += ["   share bounded small, sex minus clinical stage: %.3f (95%% CI %.3f to %.3f; %d papers; %d resamples skipped)" % (
        obs, ci[0], ci[1], len(M), int((~ok).sum())), ""]
    # ------------------------------------------------------------------------------------------------ A1-3
    J["A1-3"] = {}
    L.append("A1-3 why a modification is inconclusive: set | n | replicated | bounded small | inconclusive: width / location")
    for tag, cs in (("all paired claims", ids), ("sex", [c for c in ids if res[c]["family"] == "sex"]),
                    ("clinical stage", [c for c in ids if res[c]["family"] == "clinical_stage"]),
                    ("sex, strict or related", [c for c in aud if res[c]["family"] == "sex"]),
                    ("clinical stage, strict or related", [c for c in aud if res[c]["family"] == "clinical_stage"])):
        s = split(ver, cs)
        k = Counter(why(c, res, recs) for c in cs if ver[c]["R2"] == "inconclusive")
        assert k["width"] + k["location"] == s["inconclusive"]                                       # code check
        J["A1-3"][tag] = dict(n=len(cs), **s, width=int(k["width"]), location=int(k["location"]))
        L.append("   %-34s %3d | %d | %d | %d: %d / %d" % (tag, len(cs), s["replicated"], s["bounded_small"], s["inconclusive"],
                                                          k["width"], k["location"]))
    (OUT / "mg_a1.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "mg_a1.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
