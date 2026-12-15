#!/usr/bin/env python3
"""POST HOC RS-A1 (provenance/posthoc_RS_story_tabulations_20261213_AMENDMENTS.txt): the sealed R2 verdict against the
position of the 90% CI of the first R2 option, oriented by the claimed sign h1 (as plan PH-B1), for the 96 claims whose
association was detected in the named group (RS-1) and for all paired claims. Sealed claim-level results only.
usage: rs_a1.py"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import analyze_main_A1 as A  # noqa: E402

base = MAIN / "confirm/confirm_ensemble_v1"
res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
fv = json.load(open(base / "SEALED/families_verdicts.json"))
famR2, famME, ver = fv["families"]["F-R2"]["discovered"], fv["families"]["F-ME"]["discovered"], fv["verdicts"]
eR1 = {c: res[c]["ev"]["R1"]["e"] for c in famR2 if res.get(c, {}).get("ok") and "R1" in res[c]["ev"] and res[c]["ev"]["R1"].get("e") is not None}
fR1, _ = A.ebh_flags(eR1)
pair = [c for c in famR2 if c in famME]
r1 = [c for c in pair if fR1.get(c)]


def pos(c):
    o = res[c]["ev"]["R2"]["options"][0]
    s, h = o["std"], o["h1"]
    if s.get("b") is None or s.get("lo90") is None:
        return "no_estimate"
    lo, hi = sorted((h * s["lo90"], h * s["hi90"]))
    return "claimed_direction" if lo > 0 else "opposite" if hi < 0 else "includes_zero"


J, L = {}, ["POST HOC RS-A1. Aggregates only.", ""]
for tag, cs in (("R1 discovered (RS-1)", r1), ("all paired claims", pair)):
    t = Counter((ver[c]["R2"], pos(c)) for c in cs)
    J[tag] = {f"{v}|{p}": n for (v, p), n in sorted(t.items())}
    J[tag]["totals"] = dict(Counter(ver[c]["R2"] for c in cs))
    L.append(f"{tag} (n = {len(cs)}): verdict totals {J[tag]['totals']}")
    for v in ("replicated", "bounded_small", "inconclusive"):
        L.append("   %-14s claimed direction %3d | includes zero %3d | opposite %3d | no estimate %d"
                 % (v, t[(v, "claimed_direction")], t[(v, "includes_zero")], t[(v, "opposite")], t[(v, "no_estimate")]))
OUT = MAIN / "results/posthoc/RS"
(OUT / "rs_a1.txt").write_text("\n".join(L) + "\n"); json.dump(J, open(OUT / "rs_a1.json", "w"), indent=1)
print("\n".join(L))
