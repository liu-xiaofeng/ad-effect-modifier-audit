"""Six-decimal print of the fresh-abstract kappas of the prespecified safeguard output (results/safeguard_selection.txt,
results/ensemble_descriptive.txt), from the already compiled claim lists (no recompilation, nothing written)."""
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import safeguard_select as SG  # noqa: E402

key = json.load(open(MAIN / "forms/human_round_v1/_KEY_human_round_v1.json"))["items"]
status = json.load(open(MAIN / "forms/consensus/consensus_status.json"))["status"]
excl = {h for h, s in status.items() if s in ("unresolved", "missing")}
units = [(d["h"], d["corpus_a"], d["source"] == "fresh_S1-P") for d in sorted(key, key=lambda d: d["h"]) if d["h"] not in excl]
A = [u[1] for u in units]
fresh = [u[1] for u in units if u[2]]
cd = MAIN / "results/safeguard_claims"
ind = {k: SG.indicators(cd / k, A) for k in ("human_consensus", "ensemble_v1", "full_q38_v1.1_r2", "full_claude_relay_v1.1_r2", "full_gemma4_v1.1_r2")}
for k in list(ind)[1:]:
    for j, name in ((0, "testable"), (1, "modification")):
        x = [ind["human_consensus"][j][q] for q in fresh]
        y = [ind[k][j][q] for q in fresh]
        kk, lo, hi = SG.kap_ci(x, y)
        print(f"{k:28s} {name:12s} fresh kappa {kk:.6f} [{lo:.6f}, {hi:.6f}] n {len(fresh)} cons {sum(x)} ann {sum(y)}")
