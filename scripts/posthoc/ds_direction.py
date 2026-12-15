#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan DS (provenance/posthoc_DS_direction_default_20261202.txt).
Share of modifications (and paired main effects) in the claimed direction, PH-B1 method unchanged, with and without
the claims whose X-Y direction came from the frozen DEFAULT_DIRECTION table. Claim-level sealed inputs; aggregates only.
usage: ds_direction.py <confirm label> <claims run> <out dir>"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import analyze_main_A1 as AM  # noqa: E402

label, run, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
base = MAIN / "confirm" / label
res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
famR2 = json.load(open(base / "SEALED/families_verdicts.json"))["families"]["F-R2"]
recs = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl")) if c.get("testable")}


def key(o):
    return json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)


rows = []
for cid in famR2["discovered"]:
    r, c = res[cid], recs[cid]
    r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
    r2spec, mespec = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
    assert len(r2o) == len(r2spec) and len(meo) == len(mespec), cid
    o, h1 = r2o[0], r2spec[0]["h1"]
    assert h1 == o["h1"], cid
    b = o["std"]["b"]
    j = next((k for k, m in enumerate(meo) if key(m) == key(o)), None)
    bme = meo[j]["std"]["b"] if j is not None else None
    rows.append(dict(paper=r["paper_id"], default=c["record"]["direction_source"] == "system_default",
                     r2=h1 * b if b is not None else None, me=mespec[j]["s"] * bme if bme is not None else None))

L = [f"POST HOC DS - label {label} - claims {run}; F-R2 claims {len(rows)}; system-default direction {sum(r['default'] for r in rows)}", ""]
J = {}
for name, keep in (("all", lambda r: True), ("no_default", lambda r: not r["default"])):
    for k in ("r2", "me"):
        v = [(r[k] > 0, r["paper"]) for r in rows if keep(r) and r[k] not in (None, 0)]
        x, n = sum(a for a, _ in v), len(v)
        m, ci = AM.cluster_boot_mean([float(a) for a, _ in v], [p for _, p in v])
        J[f"{name}_{k}"] = dict(x=x, n=n, share=m, ci=ci)
        L.append(f"{name:10s} {'modification' if k == 'r2' else 'main effect':12s} {x}/{n} = {m:.3f}  cluster-bootstrap 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
lo = J["no_default_r2"]["ci"][0]
L += ["", f"reading (plan DS): lower 95% limit without default directions {lo:.3f} -> "
      + ("above 0.5: the direction result does not depend on default directions" if lo > 0.5 else "not above 0.5: README only")]
out.mkdir(parents=True, exist_ok=True)
(out / "ds.txt").write_text("\n".join(L) + "\n")
json.dump(J, open(out / "ds.json", "w"), indent=1)
print("\n".join(L))
