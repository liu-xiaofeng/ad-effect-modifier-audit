#!/usr/bin/env python3
"""Diagnostic for M2 (post hoc, development data D only; reads the existing banks, no new draws).
Question: m12_banks.py's P bank for the noise conditions adds noise to EVERY column that is an outcome of some claim,
while the OBSERVED bank adds noise only to the claim's own outcome. A claim whose exposure / modifier / covariate column
is another claim's outcome therefore has a noisy predictor in the P bank only: its yardstick ME_p is attenuated, its
planted interaction is smaller, P_i(r) is too low and r* is pushed up. This script flags those claims and re-reads the
M2 comparison separately for flagged and unflagged claims (same replicate machinery as m12_analyze.py).
Writes results/methods/m2_diag.txt / .json (claim counts and summaries only)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts/methods"))
import run_confirm as RC  # noqa: E402
import m12_analyze as MA  # noqa: E402

OUT = MAIN / "results/methods"


def strings(o, path=""):
    if isinstance(o, str):
        yield path, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from strings(v, f"{path}.{k}" if path else k)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from strings(v, path)


def main():
    assert RC.gate(["D"]) == "rehearsal"
    DF, _ = RC.load_tables(["D"])
    RC.DF = DF
    claims, _ = RC.load_claims("ensemble_v1", "primary", list(DF.columns))
    CL = {c["claim_id"]: c for c in claims if c["form"] in ("M-sub", "M-cont") and c["rec"]["readings"].get("R2")
          and c["rec"]["readings"].get("ME")}
    ycols = sorted({sp["y"] for c in CL.values() for sp in c["rec"]["readings"]["R2"] if sp["y_mode"] != "binary"})
    noise = {col for col in ycols if col in DF and RC.pc._num(DF[col]).notna().sum() >= 30}
    L = [f"M2 diagnostic (post hoc, D only): {len(noise)} noise columns (as m12_banks.py)"]
    first = next(iter(CL.values()))["rec"]["readings"]["R2"][0]
    L.append("R2 spec keys: " + ", ".join(sorted(first.keys())))
    obs, Pb, meta = MA.load("clean")
    ids = [c["claim_id"] for c in meta["claims"]]
    J = {}
    for cond in ("noise70", "noise50"):
        o2, Pw2, m2 = MA.load(cond)
        ids2 = [c["claim_id"] for c in m2["claims"]]
        roles = []
        for cid in ids2:
            hit = set()
            for fam in ("R2", "ME"):
                for sp in CL[cid]["rec"]["readings"][fam]:
                    for path, s in strings({k: v for k, v in sp.items() if k != "y"}):
                        if s in noise and s != sp["y"]:
                            hit.add(path.split(".")[0])
            roles.append(sorted(hit))
        flag = np.array([bool(r) for r in roles])
        ratio = np.array([abs(c["me_p"]) / max(abs(c["me_obs"]), 1e-12) for c in m2["claims"]])
        from collections import Counter
        rc = Counter(tuple(r) for r in roles if r)
        L.append(f"\n{cond}: {len(ids2)} claims; predictor column noisy in the P bank only: {flag.sum()} "
                 f"(roles {dict(rc)})")
        L.append(f"  |ME_p| / |ME_obs| median: flagged {np.median(ratio[flag]):.3f}, unflagged {np.median(ratio[~flag]):.3f}"
                 f" (outcome-only noise at rho {m2['cfg']['rho']}: expected about sqrt(rho_chunk) <= {np.sqrt(m2['cfg']['rho']):.3f} "
                 f"if ME is standardised by sd(Y))")
        sel = np.array([ids.index(c) for c in ids2])
        pp = np.array([c["paper_id"] for c in m2["claims"]])
        J[cond] = dict(n=len(ids2), n_flagged=int(flag.sum()), roles={"+".join(k): v for k, v in rc.items()},
                       ratio_flag=float(np.median(ratio[flag])), ratio_unflag=float(np.median(ratio[~flag])))
        for name, f in (("unflagged", ~flag), ("flagged", flag)):
            if f.sum() < 10:
                continue
            rcl = MA.run(obs[sel][f], Pb[sel][f], pp[f], np.full(f.sum(), 2), 200, 300, 3000)
            rn = MA.run(o2[f], Pw2[f], pp[f], np.full(f.sum(), 2), 200, 300, 4000)
            a, b = MA.summ(rcl, 0.5), MA.summ(rn, 0.5)
            J[cond][name] = dict(clean=a, noisy=b)
            for d in (a, b):
                d.pop("records", None)
            L.append(f"  {name:9s} ({f.sum()} claims): r* median clean {a['median']:.3f} -> {cond} {b['median']:.3f}; "
                     f"coverage {a['coverage']:.2f} -> {b['coverage']:.2f}; raw rate {a['raw_rate']:.3f} -> {b['raw_rate']:.3f}")
    (OUT / "m2_diag.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "m2_diag.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
