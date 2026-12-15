#!/usr/bin/env python3
"""figdata_claims (2026-11-25): per-claim display data for Fig 3c. NO new statistic is computed here.
For every claim of the F-R2 family this lists the pooled standardized estimates that the result files already hold
(SEALED/claims_results.jsonl), oriented by the claimed direction with exactly the row logic of plan PH-B
(scripts/posthoc/ph_fig3_highlights.py, B1 / B2), together with their 90% intervals and verdicts.
Self-check: the share of positive estimates and the direct ratio must reproduce results/posthoc/PH_B_*/ph_fig3.json.
Literature-claim aggregates only (no participant rows). Output: figdata_claims.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[1]


def key(o):
    return json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)


def build(label, claims):
    base = MAIN / "confirm" / label
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    fv = json.load(open(base / "SEALED/families_verdicts.json"))
    famR2, ver = fv["families"]["F-R2"], fv["verdicts"]
    recs = {}
    for line in open(MAIN / "claims" / claims / "claims.jsonl"):
        c = json.loads(line)
        if c.get("testable"):
            recs[c["claim_id"]] = c
    rows = []
    for cid in famR2["discovered"]:
        r, c = res.get(cid), recs.get(cid)
        if not r or not r.get("ok") or c is None:
            continue
        r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
        r2spec, mespec = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
        if len(r2o) != len(r2spec) or len(meo) != len(mespec):
            continue
        o = r2o[0]
        h1 = r2spec[0]["h1"]
        j = next((k for k, m in enumerate(meo) if key(m) == key(o)), None)

        def orient(std, s):
            if std is None or std.get("b") is None:
                return None
            b, lo, hi = s * std["b"], s * std["lo90"], s * std["hi90"]
            return [float(b), float(min(lo, hi)), float(max(lo, hi))]

        rows.append(dict(claim_id=cid, pmid=str(c["pmid"]), binary=r2spec[0]["y_mode"] == "binary", family=r["family"],
                         r2=orient(o["std"], h1), me=orient(meo[j]["std"], mespec[j]["s"]) if j is not None else None,
                         discovered=bool(famR2["discovered"][cid]), verdict_r2=ver.get(cid, {}).get("R2"),
                         verdict_me=ver.get(cid, {}).get("ME")))
    return rows


def check(rows, tag):
    ph = json.load(open(MAIN / f"results/posthoc/PH_B_{tag}/ph_fig3.json"))
    for k in ("r2", "me"):
        v = [r[k][0] > 0 for r in rows if r[k] is not None and r[k][0] != 0]
        assert (sum(v), len(v)) == (ph[f"B1_{k}"]["x"], ph[f"B1_{k}"]["n"]), (k, sum(v), len(v), ph[f"B1_{k}"])
    v = [r for r in rows if not r["binary"] and r["r2"] is not None and r["me"] is not None]
    rd = sum(r["r2"][0] for r in v) / sum(r["me"][0] for r in v)
    assert len(v) == ph["B2_numeric"]["n"] and abs(rd - ph["B2_numeric"]["r_direct"]) < 1e-9, (len(v), rd)
    return dict(n=len(rows), n_numeric=len(v), share_r2=ph["B1_r2"]["share"], share_me=ph["B1_me"]["share"])


def main():
    J = {}
    for tag, label, claims in (("ensemble", "confirm_ensemble_v1", "ensemble_v1"),):   # main-text annotation only
        rows = build(label, claims)
        chk = check(rows, {"ensemble": "ensemble_v1", "q38": "q38_r2"}[tag])
        J[tag] = dict(rows=rows, check=chk)
        num = [r for r in rows if not r["binary"] and r["r2"] is not None and r["me"] is not None]
        q = lambda a: np.round(np.percentile(a, [5, 25, 50, 75, 95]), 3).tolist()  # noqa: E731
        print(tag, chk, "| numeric-outcome claims: R2 quantiles", q([r["r2"][0] for r in num]), "ME quantiles", q([r["me"][0] for r in num]))
    json.dump(J, open(HERE / "figdata_claims.json", "w"))
    print("wrote figdata_claims.json; self-check against PH-B passed")


if __name__ == "__main__":
    main()
