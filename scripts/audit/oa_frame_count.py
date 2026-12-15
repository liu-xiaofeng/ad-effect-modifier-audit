"""Membership-only frame count for the planned audit of the four single-model annotations: no verdict, e-value or
audit judgment is read (family membership and claim records only)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts")); sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A
ANN = (("claude", "confirm_relay_r2", "full_claude_relay_v1.1_r2"), ("q38", "confirm_q38_r2", "full_q38_v1.1_r2"),
       ("gemma", "confirm_gemma_r2", "full_gemma4_v1.1_r2"), ("q4", "confirm_q4_r2", "full_q4_v1.1_r2"),
       ("ens", "confirm_ensemble_v1", "ensemble_v1"))
def key(c):
    r = c["record"]["readings"]
    return json.dumps([str(c["pmid"]), r.get("R2"), r.get("ME"), sorted(c["sources"])], sort_keys=True, default=list)
K, P = {}, {}
for n, label, run in ANN:
    fv = json.load(open(A.rdir(label) / "families_verdicts.json"))["families"]
    r2, me = set(fv["F-R2"]["discovered"]), set(fv["F-ME"]["discovered"])
    CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl"))}
    K[n] = {key(CL[c]) for c in r2 & me}
    P[n] = {str(CL[c]["pmid"]) for c in r2 & me}
four = ("claude", "q38", "gemma", "q4")
U = set().union(*(K[n] for n in four))
k = {t: sum(t in K[n] for n in four) for t in U}
print("union", len(U), Counter(k.values()))
print("k=1 per model", {n: sum(1 for t in K[n] if k[t] == 1) for n in four})
print("abstracts in union", len({json.loads(t)[0] for t in U}))
print("ensemble tests", len(K["ens"]), "union keys also ensemble keys", len(U & K["ens"]),
      "by k", Counter(k[t] for t in U & K["ens"]))
