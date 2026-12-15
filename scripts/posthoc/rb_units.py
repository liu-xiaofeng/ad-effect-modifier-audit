#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan RB (provenance/posthoc_RB_paired_contrast_units_20261202.txt).
The paired contrast (E3) and r* under alternative units (distinct tests, one version per study), thresholds (e >= 10,
e >= 100 for both readings) and claim sets (abstract states the main effect; abstract names a cohort).
Functions of scripts/analyze_main_A1.py, imported unchanged; claim-level sealed inputs only; aggregates only.
usage: rb_units.py <confirm label> <claims run> <out dir>"""
import json
import re
import sys
from collections import Counter, defaultdict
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
CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl"))}
pair_all = [c for c in famR2 if c in famME]
paper = {c: D["claims"][c]["paper_id"] for c in D["claims"]}


def tkey(c):
    r = CL[c]["record"]["readings"]
    return json.dumps([r.get("R2"), r.get("ME"), sorted(CL[c]["sources"])], sort_keys=True, default=list)


# distinct tests (check: identical e-values within a key)
groups = defaultdict(list)
for c in pair_all:
    groups[tkey(c)].append(c)
bad = sum(1 for g in groups.values() if len({(round(D["claims"][c]["ev"]["R2"]["e"], 9), round(D["claims"][c]["ev"]["ME"]["e"] or 0, 9)) for c in g}) > 1)
TEST = {min(g) for g in groups.values()}
# version families by normalized title
corpus = [json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")]
meta = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN.parent / "pilot/lit/abstracts_P4.jsonl")}
fam = defaultdict(list)
for d in corpus:
    fam[re.sub(r"[^a-z0-9]", "", d["title"].lower())].append(str(d["pmid"]))
keep = set()
for ps in fam.values():
    ps = sorted(ps, key=lambda p: ("Preprint" in (meta.get(p, {}).get("pub_types") or []), -int(p)))
    keep.add(ps[0])
STUDY = {c for c in pair_all if str(CL[c]["pmid"]) in keep}
STATED = {c for c in pair_all if CL[c]["annotation"].get("main_effect") == "present"}
NAMED = {c for c in pair_all if CL[c].get("source_rule") in ("named_bundle", "named_outside_bundle")}


def e3(S, dR2, dME):
    P = [c for c in pair_all if c in S]
    O = np.array([float(dR2[c]) for c in P])
    Q = np.array([float(dME[c]) for c in P])
    m, ci = A.cluster_boot_mean(O - Q, [paper[c] for c in P])
    return dict(n=len(P), papers=len({paper[c] for c in P}), O=int(O.sum()), Q=int(Q.sum()), diff=m, ci=ci)


thr = lambda t, fam_: {c: (D["claims"][c]["ev"][fam_]["e"] or 0) >= t for c in pair_all}  # noqa: E731
ROWS = [("ALL", set(pair_all), famR2, famME, True), ("THR10", set(pair_all), thr(10, "R2"), thr(10, "ME"), False),
        ("THR100", set(pair_all), thr(100, "R2"), thr(100, "ME"), False), ("TEST", TEST, famR2, famME, True),
        ("STUDY", STUDY, famR2, famME, True), ("STATED", STATED, famR2, famME, True), ("NAMED", NAMED, famR2, famME, True)]
L = [f"POST HOC RB - label {label} - claims {run}",
     f"paired claims {len(pair_all)}; distinct tests {len(groups)} (keys with differing e-values: {bad}); "
     f"version families with > 1 record {sum(len(v) > 1 for v in fam.values())}; paired claims dropped by STUDY {len(pair_all) - len(STUDY)}", ""]
J = {}
for name, S, dR2, dME, rs in ROWS:
    r = e3(S, dR2, dME)
    if rs and name != "ALL":
        bs, n, miss = A.e1(D, subset=S)
        r["rstar"] = bs["point"]["rstar"] if bs else None
        r["rstar_ci"] = [float(x) for x in bs["ci95"]] if bs else None
        r["rstar_bound"] = bs["point"].get("bound") if bs else None
    J[name] = r
    L.append(f"{name:7s} n {r['n']:3d} papers {r['papers']:3d}  O {cp(r['O'], r['n'])}  Q {cp(r['Q'], r['n'])}  O-Q {r['diff']:+.3f} "
             f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" + (f"  r* {r.get('rstar')} {r.get('rstar_bound') or ''} CI {r.get('rstar_ci')}" if 'rstar_ci' in r else ""))
ok = all(v["ci"][1] < 0 and v["diff"] <= -0.255 for v in J.values())
L += ["", f"READING (rule fixed in the plan): paired contrast holds in every row: {ok}"]
# distinct tests among discoveries
for nm, fam_ in (("R2", famR2), ("ME", famME)):
    hits = [c for c in pair_all if fam_[c]]
    L.append(f"discoveries {nm}: {len(hits)} claims, {len({tkey(c) for c in hits})} distinct tests")
# Fig 4c (F4b): distinct tests
f4 = json.load(open(MAIN / "confirm" / label / "SEALED/f4.json"))
fb = [x for x in f4["f4b"] if x.get("ok")]
J["f4b"] = {}
for g in ("NH_Black", "Hispanic"):
    ev = {x["claim_id"]: x["e"][g] for x in fb if x["e"].get(g) is not None}
    fl, _ = A.ebh_flags(ev)
    mk = lambda c: json.dumps([CL[c]["record"]["readings"].get("ME"), sorted(CL[c]["sources"])], sort_keys=True, default=list)  # noqa: E731
    J["f4b"][g] = dict(claims=len(ev), tests=len({mk(c) for c in ev}), disc=sum(fl.values()), disc_tests=len({mk(c) for c, v in fl.items() if v}))
    L.append(f"F4b {g}: {J['f4b'][g]}")
J["meta"] = dict(paired=len(pair_all), tests=len(groups), bad_keys=bad, holds=ok)
out.mkdir(parents=True, exist_ok=True)
(out / "rb.txt").write_text("\n".join(L) + "\n")
json.dump(J, open(out / "rb.json", "w"), indent=1, default=float)
print("\n".join(L))
