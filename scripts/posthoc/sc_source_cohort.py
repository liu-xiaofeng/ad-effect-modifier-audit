#!/usr/bin/env python3
"""POST HOC SC (provenance/posthoc_SC_source_cohort_20261123.txt, approved 2026-11-23; plan hashed before this code).
Source-cohort sensitivity of E3 (paired R2 vs ME replication) and E1 (r*), by the abstract's source rule:
  NB named_bundle, NO named_outside_bundle, U assumed_ADNI; S1 = NB + NO (primary), S2 = NB.
Functions of scripts/analyze_main_A1.py, imported unchanged; sealed claim-level inputs read only; aggregates only.
ALL (no restriction) must reproduce the main analysis (code check).
usage: sc_source_cohort.py <confirm label> <claims run> <out dir>"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A  # noqa: E402
from compile_corpus import cp  # noqa: E402

label, run, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
D = A.load(label)
famR2, famME = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
rule = {c["claim_id"]: c.get("source_rule") for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl"))}
missing = [c for c in D["claims"] if c not in rule]
assert not missing, f"{len(missing)} confirmation claims without a source rule"

SETS = {"ALL": {"named_bundle", "named_outside_bundle", "assumed_ADNI"},
        "S1 (NB + NO): abstract names >= 1 cohort": {"named_bundle", "named_outside_bundle"},
        "S2 (NB): abstract names a cohort in our data": {"named_bundle"},
        "NO: abstract names only cohorts outside our data": {"named_outside_bundle"},
        "U: abstract names no cohort (ADNI assumed)": {"assumed_ADNI"}}


def e3(pair, dR2, dME):
    O = np.array([float(dR2[c]) for c in pair])
    Qv = np.array([float(dME[c]) for c in pair])
    m, ci = A.cluster_boot_mean(O - Qv, [D["claims"][c]["paper_id"] for c in pair])
    return (f"O (R2) {cp(int(O.sum()), len(pair))}; Q (ME) {cp(int(Qv.sum()), len(pair))}; "
            f"O - Q {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"), m, ci


L = [f"POST HOC SC - label {label} - claims {run}",
     "Primary discoveries: e-BH over the full family (as in the main analysis). Secondary: e-BH re-run within the subset.",
     f"Source rules over confirmation claims: {dict(Counter(rule[c] for c in D['claims']))}", ""]
summary = {}
for name, rs in SETS.items():
    S = {c for c in D["claims"] if rule[c] in rs}
    pair = [c for c in famR2 if c in famME and c in S]
    papers = len({D["claims"][c]["paper_id"] for c in pair})
    L.append(f"=== {name}: confirmation claims {len(S)}; paired claims {len(pair)} from {papers} papers")
    if not pair:
        L.append("   no paired claim")
        continue
    txt, m, ci = e3(pair, famR2, famME)
    L.append(f"E3 primary: {txt}")
    for key in ("R2", "ME"):
        cnt = Counter(D["ver"][c][key] for c in pair)
        L.append(f"   verdicts {key}: " + "; ".join(f"{k} {cp(v, len(pair))}" for k, v in sorted(cnt.items())))
    dR2, _ = A.ebh_flags({c: D["claims"][c]["ev"]["R2"]["e"] for c in pair})
    dME, _ = A.ebh_flags({c: D["claims"][c]["ev"]["ME"]["e"] for c in pair})
    txt2, m2, ci2 = e3(pair, dR2, dME)
    L.append(f"E3 secondary (e-BH within subset): {txt2}")
    bs, n, miss = A.e1(D, subset=S)
    L.append(f"E1: {A.fmt_r(bs) if bs else 'not computed'}; claims {n} (without usable P_i: {miss})")
    summary[name] = dict(pairs=len(pair), papers=papers, diff=m, diff_ci=ci, diff_within=m2, diff_within_ci=ci2,
                         rstar=(bs["point"]["rstar"] if bs else None),
                         rstar_ci=([float(x) for x in bs["ci95"]] if bs else None), e1_claims=n)
    L.append("")
s1 = summary.get("S1 (NB + NO): abstract names >= 1 cohort")
if s1:
    rob_c = s1["diff_ci"][1] < 0 and s1["diff"] <= -0.255
    rob_r = s1["rstar_ci"] is not None and not (s1["rstar_ci"][0] <= 1 <= s1["rstar_ci"][1])
    L.append(f"READING (S1, primary discoveries): contrast robust {rob_c}; r* robust {rob_r}")
out.mkdir(parents=True, exist_ok=True)
(out / "sc.txt").write_text("\n".join(L) + "\n")
json.dump(summary, open(out / "sc_summary.json", "w"), indent=1, default=float)
print("\n".join(L))
