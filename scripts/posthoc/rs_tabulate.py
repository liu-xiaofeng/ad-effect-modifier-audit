#!/usr/bin/env python3
"""POST HOC RS (provenance/posthoc_RS_story_tabulations_20261213.txt): descriptive tabulations of sealed claim-level
results. RS-1 named-group detections by the verdict of the modification (ensemble); RS-2 the same under each single-model
annotation; RS-3 power strata; RS-4 two illustrative claims (display of stored estimates); RS-5 tests shared by pairs of
annotations. Functions of analyze_main_A1.py and ro_overlap.py are imported unchanged. Aggregates only.
usage: rs_tabulate.py"""
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
import analyze_main_A1 as A  # noqa: E402
import ro_overlap as RO  # noqa: E402

OUT = MAIN / "results/posthoc/RS"
GRID = [0.25, 0.5, 0.75, 1.0, 1.5]
SIX = (("q38", "confirm_q38_r2"), ("relay", "confirm_relay_r2"), ("gemma", "confirm_gemma_r2"), ("q4", "confirm_q4_r2"),
       ("gem4", "confirm_gem4_r2"), ("gpt6", "confirm_gpt6_r2"))
VER = ("replicated", "bounded_small", "inconclusive")


def named_group(label):
    """MX-1 set and R1 discoveries, then the sealed R2 verdicts within the R1-discovered claims."""
    base = MAIN / "confirm" / label
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    fv = json.load(open(base / "SEALED/families_verdicts.json"))
    famR2, famME, ver = fv["families"]["F-R2"]["discovered"], fv["families"]["F-ME"]["discovered"], fv["verdicts"]
    eR1 = {c: res[c]["ev"]["R1"]["e"] for c in famR2
           if res.get(c, {}).get("ok") and "R1" in res[c]["ev"] and res[c]["ev"]["R1"].get("e") is not None}
    fR1, _ = A.ebh_flags(eR1)
    pair = [c for c in famR2 if c in famME and c in fR1]
    r1 = [c for c in pair if fR1[c]]
    r1me = [c for c in r1 if famME[c]]
    tab = lambda cs: dict(Counter(ver[c]["R2"] for c in cs))
    # a discovered claim must carry the verdict "replicated" (consistency of the two sealed fields)
    bad = sum((ver[c]["R2"] == "replicated") != bool(famR2[c]) for c in pair)
    return dict(n=len(pair), R1=len(r1), ME=sum(bool(famME[c]) for c in pair), R2=sum(bool(famR2[c]) for c in pair),
                R1_by_R2=tab(r1), R1_and_ME=len(r1me), R1_and_ME_by_R2=tab(r1me), verdict_flag_mismatch=bad), res, fv


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J, L = {}, ["POST HOC RS (plan sha 8dd95a20). Aggregates only.", ""]
    # ------------------------------------------------------------------------------------------------ RS-1
    j, res, fv = named_group("confirm_ensemble_v1")
    J["RS-1"] = j
    L += ["RS-1 ensemble: paired claims with R1 %d (MX-1: 226); R1 discovered %d (96); ME %d (119); R2 %d (6)" % (j["n"], j["R1"], j["ME"], j["R2"]),
          "   among R1 discovered: %s" % j["R1_by_R2"], "   among R1 and ME discovered (%d; MX-1 cross 4 + 88): %s" % (j["R1_and_ME"], j["R1_and_ME_by_R2"]),
          "   verdict/discovery mismatches: %d" % j["verdict_flag_mismatch"], ""]
    # ------------------------------------------------------------------------------------------------ RS-2
    J["RS-2"] = {}
    L.append("RS-2 single-model annotations: n with R1 | R1 discovered | of which R2 replicated / bounded small / inconclusive | share replicated")
    for name, label in SIX:
        k, _, _ = named_group(label)
        b = k["R1_by_R2"]
        k["share_replicated"] = b.get("replicated", 0) / k["R1"]
        J["RS-2"][name] = k
        L.append("   %-6s %3d | %3d | %d / %d / %d | %.3f" % (name, k["n"], k["R1"], b.get("replicated", 0), b.get("bounded_small", 0),
                                                           b.get("inconclusive", 0), k["share_replicated"]))
    L.append("")
    # ------------------------------------------------------------------------------------------------ RS-3
    D = A.load("confirm_ensemble_v1")
    famR2 = D["fam"]["F-R2"]
    t = famR2["t_depth"]
    P = {c: A.interp_P(D["power"][c]["P"], t) for c in sorted(famR2["discovered"]) if c in D["power"] and D["power"][c].get("ok")
         and D["power"][c].get("usable")}
    j1, j05 = GRID.index(1.0), GRID.index(0.5)
    J["RS-3"] = {}
    L.append("RS-3 power strata (claims with a usable curve: %d): claims | expected r = 1 | expected r = 0.5 | observed | verdicts" % len(P))
    for tag, sel in (("P_i(1) >= 0.8", lambda p: p[j1] >= 0.8), ("rest", lambda p: p[j1] < 0.8), ("all", lambda p: True)):
        cs = [c for c in P if sel(P[c])]
        v = Counter(D["ver"][c]["R2"] for c in cs)
        J["RS-3"][tag] = dict(claims=len(cs), expected_r1=float(sum(P[c][j1] for c in cs)), expected_r05=float(sum(P[c][j05] for c in cs)),
                              observed=sum(bool(famR2["discovered"][c]) for c in cs), verdicts=dict(v))
        k = J["RS-3"][tag]
        L.append("   %-14s %3d | %6.2f | %6.2f | %d | %s" % (tag, k["claims"], k["expected_r1"], k["expected_r05"], k["observed"], k["verdicts"]))
    L.append("")
    # ------------------------------------------------------------------------------------------------ RS-4
    # release copy: the plan-MA consensus Q9 of each claim from the released table forms/audit_release/
    # mapping_audit_consensus.csv (results/posthoc/MA/mapping_consensus.json joined to claim ids through the audit key,
    # which is not released; the same values)
    q9 = {r["claim_id"]: {"Q9": r["Q9 OVERALL"]}
          for r in csv.DictReader(open(MAIN / "forms/audit_release/mapping_audit_consensus.csv", encoding="utf-8"))}
    strict = [c for c, x in q9.items() if x.get("Q9") == "strict"]
    eR1 = {c: res[c]["ev"]["R1"]["e"] for c in fv["families"]["F-R2"]["discovered"]
           if res.get(c, {}).get("ok") and "R1" in res[c]["ev"] and res[c]["ev"]["R1"].get("e") is not None}
    fR1, _ = A.ebh_flags(eR1)
    ctx = Counter(fv["verdicts"][c]["R2"] for c in strict if fR1.get(c) and fv["families"]["F-ME"]["discovered"].get(c))
    J["RS-4"] = dict(strict=len(strict), strict_R1_and_ME_by_R2=dict(ctx), claims={})
    L.append("RS-4 audited-strict paired claims %d; with R1 and ME discovered, by R2 verdict: %s" % (len(strict), dict(ctx)))
    for cid in ("a01153_c4", "a01859_c1"):
        r = res[cid]
        d = dict(Q9=q9.get(cid, {}).get("Q9"), family=r.get("family"), x=r.get("x_code"), y=r.get("y_code"), cohorts=r.get("cohorts_tested"),
                 verdict_R2=fv["verdicts"][cid]["R2"], verdict_ME=fv["verdicts"][cid]["ME"], R1_discovered=bool(fR1.get(cid)),
                 ME_discovered=bool(fv["families"]["F-ME"]["discovered"][cid]), n_options_R2=len(r["ev"]["R2"]["options"]))
        for rd in ("ME", "R1", "R2"):
            s = r["ev"][rd]["options"][0]["std"]
            d[rd] = dict(b=s["b"], lo90=s["lo90"], hi90=s["hi90"], n=s["n"], k=s["k"])
        J["RS-4"]["claims"][cid] = d
        L.append("   %s (%s; %s -> %s; Q9 %s; cohorts %s): ME %.3f [%.3f, %.3f] n %d | R1 %.3f [%.3f, %.3f] n %d | R2 %.3f [%.3f, %.3f] n %d | R2 verdict %s; R1 discovered %s; ME discovered %s"
                 % (cid, d["family"], d["x"], d["y"], d["Q9"], d["cohorts"], d["ME"]["b"], d["ME"]["lo90"], d["ME"]["hi90"], d["ME"]["n"],
                    d["R1"]["b"], d["R1"]["lo90"], d["R1"]["hi90"], d["R1"]["n"], d["R2"]["b"], d["R2"]["lo90"], d["R2"]["hi90"], d["R2"]["n"],
                    d["verdict_R2"], d["R1_discovered"], d["ME_discovered"]))
    L.append("")
    # ------------------------------------------------------------------------------------------------ RS-5
    ANN = RO.ANN + (("gem4", "confirm_gem4_r2", "full_gem4_v1.1_r2"), ("gpt6", "confirm_gpt6_r2", "full_gpt6_codex_v1.1_r2"))
    K = {name: set(RO.load(label, run)["ev"]) for name, label, run in ANN}
    U, I = set().union(*K.values()), set.intersection(*K.values())
    pw = {f"{a}-{b}": (len(K[a] & K[b]), len(K[a] & K[b]) / min(len(K[a]), len(K[b])), len(K[a] & K[b]) / len(K[a] | K[b])) for a, b in combinations(K, 2)}
    cnt = Counter(sum(k in K[n] for n in K) for k in U)
    J["RS-5"] = dict(tests={n: len(K[n]) for n in K}, union=len(U), intersection=len(I), by_count=dict(sorted(cnt.items())),
                     pairwise={k: dict(shared=v[0], share_of_smaller=v[1], jaccard=v[2]) for k, v in pw.items()},
                     shared_min=min(v[0] for v in pw.values()), shared_max=max(v[0] for v in pw.values()),
                     share_min=min(v[1] for v in pw.values()), share_max=max(v[1] for v in pw.values()),
                     tests_with_another_model=sum(v for k, v in cnt.items() if k >= 2))
    k = J["RS-5"]
    L += ["RS-5 distinct tests per annotation %s; union %d (NF: 669); under all six %d (36); by number of annotations %s" % (k["tests"], k["union"], k["intersection"], k["by_count"]),
          "   two annotations share %d to %d tests (%.2f to %.2f of the smaller list); distinct tests compiled under at least two annotations: %d of %d"
          % (k["shared_min"], k["shared_max"], k["share_min"], k["share_max"], k["tests_with_another_model"], k["union"]),
          "   pairs: " + "; ".join("%s %d (%.2f)" % (a, v[0], v[1]) for a, v in pw.items())]
    (OUT / "rs.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "rs.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
