#!/usr/bin/env python3
"""POST-HOC, NOT PRESPECIFIED (written after unsealing on 2026-11-21). Descriptive breakdown that helps read E2 and E3.
Literature-claim aggregates only. Per label, for the E1 population (F-R2 claims with usable P_i), by evidence group:
  - n claims;
  - sum O_i;
  - expected discoveries sum P_i(r) at r = 0.25 / 0.5 / 1 (e-BH depth t);
  - R2 and ME verdict counts.
Also: replicated R2 claims by modifier family.
usage: e2_breakdown.py <label> [<label> ...]"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import analyze_main_A1 as AM  # noqa: E402

GRID = [0.25, 0.5, 0.75, 1.0, 1.5]
for label in sys.argv[1:]:
    D = AM.load(label)
    famR2 = D["fam"]["F-R2"]
    t = famR2["t_depth"]
    grp = lambda c: "interaction_reported" if D["claims"][c]["evidence"] == "interaction_reported" else "other"  # noqa: E731
    rows = {}
    for cid, o in famR2["discovered"].items():
        pw = D["power"].get(cid)
        if not pw or not pw.get("ok") or not pw.get("usable"):
            continue
        P = AM.interp_P(pw["P"], t)
        g = grp(cid)
        r = rows.setdefault(g, dict(n=0, O=0, P=np.zeros(len(GRID)), papers=set(), r2=Counter(), me=Counter()))
        r["n"] += 1
        r["O"] += int(o)
        r["P"] += P
        r["papers"].add(D["claims"][cid]["paper_id"])
        v = D["ver"].get(cid, {})
        r["r2"][v.get("R2")] += 1
        r["me"][v.get("ME")] += 1
    print(f"== {label} (POST-HOC; e-BH depth t = {t:.1f})")
    for g, r in sorted(rows.items()):
        print(f"  {g:22s} claims {r['n']:3d} papers {len(r['papers']):3d}  sum O {r['O']}  expected sum P at r 0.25 / 0.5 / 1: "
              f"{r['P'][0]:.1f} / {r['P'][1]:.1f} / {r['P'][3]:.1f}")
        print(f"  {'':22s} R2 verdicts {dict(r['r2'])}; ME verdicts {dict(r['me'])}")
    rep = Counter(D["claims"][c]["family"] for c, o in famR2["discovered"].items() if o)
    print(f"  replicated R2 (e-BH discoveries) by family: {dict(rep)}")
    fam_all = Counter(D["claims"][c]["family"] for c in famR2["discovered"])
    print(f"  F-R2 claims by family: {dict(fam_all)}")
