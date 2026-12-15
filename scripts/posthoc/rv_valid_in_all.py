#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan RV (provenance/posthoc_RV_valid_in_all_20261209.txt).
Plan RO restricted to the abstracts with a valid annotation under all four models. Aggregates only.
usage: rv_valid_in_all.py <out dir>"""
import glob, json, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts")); sys.path.insert(0, str(MAIN / "engine")); sys.path.insert(0, str(MAIN / "scripts/posthoc"))
import analyze_main_A1 as A  # noqa: E402
import ro_overlap as RO  # noqa: E402
RUNS = {"claude": "full_claude_relay_v1.1", "q38": "full_q38_v1.1", "gemma": "full_gemma4_v1.1", "q4": "full_q4_v1.1"}

def valid(run):
    out = set()
    for f in glob.glob(str(MAIN / "runs" / run / "a*.json")):
        d = json.load(open(f)); fl = d.get("final")
        if isinstance(fl, dict) and fl.get("valid", fl.get("ok")): out.add(str(d["pmid"]))
    return out

def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    VAL = {n: valid(r) for n, r in RUNS.items()}; V = set.intersection(*VAL.values())
    L = ["POST HOC RV - abstracts valid under all four annotations", "", "valid abstracts: " + "; ".join(f"{n} {len(v)}" for n, v in VAL.items()) + f"; all four {len(V)}", ""]
    J = dict(valid={n: len(v) for n, v in VAL.items()}, all_four=len(V)); K = {}
    for name, label, run in RO.ANN:
        D = A.load(label)
        CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl"))}
        r2, me = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
        cs = [c for c in r2 if c in me and str(CL[c]["pmid"]) in V]
        K[name] = {json.dumps([str(CL[c]["pmid"]), CL[c]["record"]["readings"].get("R2"), CL[c]["record"]["readings"].get("ME"), sorted(CL[c]["sources"])], sort_keys=True, default=list) for c in cs}
        n, a, b = len(cs), sum(bool(r2[c]) for c in cs), sum(bool(me[c]) for c in cs)
        allp = sum(1 for c in r2 if c in me)
        L.append(f"{name:7s} paired claims {allp} -> in V {n}; modifications replicated {a} ({100*a/n:.1f}%); main effects detected {b} ({100*b/n:.1f}%); distinct tests {len(K[name])}")
        J[name] = dict(paired_all=allp, paired=n, replicated=a, detected=b, tests=len(K[name]))
    U = set().union(*K.values()); I = set.intersection(*K.values()); cnt = Counter(sum(k in K[n] for n in K) for k in U)
    L += ["", f"tests: union {len(U)}; intersection {len(I)}; by number of annotations {dict(sorted(cnt.items()))}"]
    J["tests"] = dict(union=len(U), intersection=len(I), by_count=dict(cnt))
    (out / "rv.txt").write_text("\n".join(L) + "\n"); json.dump(J, open(out / "rv.json", "w"), indent=1); print("\n".join(L))

if __name__ == "__main__":
    main(sys.argv[1])
