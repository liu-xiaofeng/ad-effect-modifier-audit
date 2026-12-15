#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan RO (provenance/posthoc_RO_reader_overlap_20261209.txt).
Which compiled tests the single-model annotations share, and the paired contrast within the shared tests.
Annotations: Claude Opus 5.5, Qwen3.8, Gemma 4 (the three of the design) and Qwen4 (plan NM).
Unit: a paired claim (in both discovery families F-R2 and F-ME). Test key: the PubMed identifier, the compiled R2 and
ME readings of the claim (record.readings, all options) and its excluded source cohorts (the TEST key of plan RB, with
the identifier added). Claim-level sealed results only; aggregates only.
usage: ro_overlap.py <out dir>"""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A  # noqa: E402

ANN = (("claude", "confirm_relay_r2", "full_claude_relay_v1.1_r2"), ("q38", "confirm_q38_r2", "full_q38_v1.1_r2"),
       ("gemma", "confirm_gemma_r2", "full_gemma4_v1.1_r2"), ("q4", "confirm_q4_r2", "full_q4_v1.1_r2"))
FIRST3 = ("claude", "q38", "gemma")


def load(label, run):
    D = A.load(label)
    CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl"))}
    r2, me = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
    keys = defaultdict(list)
    for c in r2:
        if c in me:
            r = CL[c]["record"]["readings"]
            k = json.dumps([str(CL[c]["pmid"]), r.get("R2"), r.get("ME"), sorted(CL[c]["sources"])], sort_keys=True, default=list)
            keys[k].append(c)
    ev = {}
    for k, cs in keys.items():
        es = {(round(D["claims"][c]["ev"]["R2"]["e"], 9), round(D["claims"][c]["ev"]["ME"]["e"] or 0, 9)) for c in cs}
        assert len(es) == 1, ("claims with one key differ in e-values", label, cs)
        c0 = min(cs)
        ev[k] = dict(eR2=D["claims"][c0]["ev"]["R2"]["e"], eME=D["claims"][c0]["ev"]["ME"]["e"] or 0.0,
                     dR2=bool(r2[c0]), dME=bool(me[c0]))
    return dict(paired=sum(len(v) for v in keys.values()), ev=ev)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = {name: load(label, run) for name, label, run in ANN}
    K = {n: set(R[n]["ev"]) for n in R}
    L, J = ["POST HOC RO - shared tests of the single-model annotations", ""], {}
    for n in R:
        L.append(f"{n:7s} paired claims {R[n]['paired']}; distinct tests {len(K[n])}")
        J[n] = dict(paired=R[n]["paired"], tests=len(K[n]))
    for tag, names in (("first three (Claude Opus 5.5, Qwen3.8, Gemma 4)", FIRST3), ("all four (with Qwen4)", tuple(R))):
        U = set().union(*(K[n] for n in names)); I = set.intersection(*(K[n] for n in names))
        cnt = Counter(sum(k in K[n] for n in names) for k in U)
        L += ["", f"{tag}: union {len(U)}; intersection {len(I)}; tests by number of annotations that compiled them "
                  f"{dict(sorted(cnt.items()))}"]
        # code check: a shared test has the same e-values under every annotation
        diff = sum(1 for k in I if len({(round(R[n]["ev"][k]["eR2"], 6), round(R[n]["ev"][k]["eME"], 6)) for n in names}) > 1)
        L.append(f"   shared tests whose e-values differ between annotations: {diff}")
        res = {}
        for n in names:
            ks = sorted(I)
            fR, _ = A.ebh_flags({k: R[n]["ev"][k]["eR2"] for k in ks})
            fM, _ = A.ebh_flags({k: R[n]["ev"][k]["eME"] for k in ks})
            res[n] = dict(ebh_within_R2=int(sum(fR.values())), ebh_within_ME=int(sum(fM.values())),
                          own_family_R2=sum(R[n]["ev"][k]["dR2"] for k in ks), own_family_ME=sum(R[n]["ev"][k]["dME"] for k in ks))
            L.append(f"   {n:7s} e-BH within the shared tests: modifications {res[n]['ebh_within_R2']}, main effects "
                     f"{res[n]['ebh_within_ME']} of {len(ks)}; discovered in the annotation's own families: "
                     f"{res[n]['own_family_R2']}, {res[n]['own_family_ME']}")
        J[tag] = dict(union=len(U), intersection=len(I), by_count=dict(cnt), evalues_differ=diff, within=res)
    pw = {f"{a}-{b}": len(K[a] & K[b]) for a, b in combinations(R, 2)}
    L += ["", "pairwise shared tests: " + "; ".join(f"{k} {v}" for k, v in pw.items())]
    J["pairwise"] = pw
    (out / "ro.txt").write_text("\n".join(L) + "\n"); json.dump(J, open(out / "ro.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
