"""Claim-level check for the Supplement: the replicated modifications and the paired main effects detected opposite to
the claimed direction, by audit category (plan MA consensus). Aggregates only."""
import json, sys
from collections import Counter
sys.dont_write_bytecode = True
from pathlib import Path
MAIN = Path(__file__).resolve().parents[2]
for p in ("scripts", "engine", "paper/figures"):
    sys.path.insert(0, str(MAIN / p))
import analyze_main_A1 as A
import figdata_claims as FC
D = A.load("confirm_ensemble_v1")
rows = {r["claim_id"]: r for r in FC.build("confirm_ensemble_v1", "ensemble_v1")}
mc = json.load(open(MAIN / "results/posthoc/MA/mapping_consensus.json"))["tests"]
mkey = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
cat = {mkey[t]["claim_id"]: v["Q9"] for t, v in mc.items()}
test = {mkey[t]["claim_id"]: t for t in mc}
q5 = {mkey[t]["claim_id"]: (v["SL"]["Q5 X-Y direction"], v["YB"]["Q5 X-Y direction"]) for t, v in mc.items()}
famR2 = D["fam"]["F-R2"]; famME = D["fam"]["F-ME"]["discovered"]
pair = [c for c in famR2["discovered"] if c in famME]
print("paired", len(pair), "audited", len(cat))
rep = [c for c in pair if float(famR2["discovered"][c]) > 0]
print("replicated", len(rep))
for c in rep:
    r = rows.get(c, {})
    print(" ", test.get(c), cat.get(c), "ME", [round(x, 3) for x in (r.get("me") or [])], "R2", [round(x, 3) for x in (r.get("r2") or [])], "q5", q5.get(c), "ME detected", float(famME[c]))
opp = [c for c in pair if rows.get(c, {}).get("me") and rows[c]["me"][2] < 0]
print("ME 90% CI entirely opposite:", len(opp))
print(" categories", Counter(cat.get(c) for c in opp))
print(" Q5 any reversed", sum("reversed" in q5.get(c, ()) for c in opp), " both reversed", sum(q5.get(c, ("", ""))[0] == q5.get(c, ("", ""))[1] == "reversed" for c in opp))
print(" Q5 values", Counter(q5.get(c) for c in opp).most_common(8))
print(" not_a_test & any reversed", sum(cat.get(c) == "not_a_test" and "reversed" in q5.get(c, ()) for c in opp))
