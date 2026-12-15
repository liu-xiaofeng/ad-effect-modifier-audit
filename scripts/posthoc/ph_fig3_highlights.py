#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: PH-B of provenance/posthoc_PH_plan_20261121.txt (Fig 3 highlights).
Reads only the result files (claims_results.jsonl, families_verdicts.json, SEALED_A1/power.jsonl) and the stored
compiled claim records (claims/<run>/claims.jsonl; run_confirm verified them equal to the re-compile).
Literature-claim aggregates only.
  B1 sign concordance of the R2 and paired-ME pooled standardised estimates with the claimed direction
  B2 direct relative size r_direct = sum(h1 * b_R2) / sum(s * b_ME) (numeric / ordered outcomes; binary separately)
  B3 by modifier family: n, O, sum P_i(0.5), sum P_i(1), R2 sign concordance, bounded_small share
usage: ph_fig3_highlights.py --label confirm_ensemble_v1 --claims ensemble_v1 [--root confirm] --out <name>"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import analyze_main_A1 as AM  # noqa: E402  (interp_P, cluster bootstrap, cp)

SEED, B = 20261121, 2000
R_GRID = [0.25, 0.5, 0.75, 1.0, 1.5]


def key(o):
    return json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)


def ratio_boot(num, den, papers):
    num, den, papers = np.asarray(num, float), np.asarray(den, float), np.asarray(papers)
    up = np.unique(papers)
    idx = {u: np.flatnonzero(papers == u) for u in up}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(B):
        j = np.concatenate([idx[u] for u in rng.choice(up, len(up))])
        d = den[j].sum()
        bs.append(num[j].sum() / d if d != 0 else np.nan)
    bs = np.array(bs)
    bs = bs[np.isfinite(bs)]
    return float(num.sum() / den.sum()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], int(B - len(bs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--root", default="confirm")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = MAIN / a.root / a.label
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    fv = json.load(open(base / "SEALED/families_verdicts.json"))
    famR2, ver = fv["families"]["F-R2"], fv["verdicts"]
    t = famR2["t_depth"]
    power = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED_A1/power.jsonl")) if not r.get("no_adni")}
    recs = {}
    for line in open(MAIN / "claims" / a.claims / "claims.jsonl"):
        c = json.loads(line)
        if c.get("testable"):
            recs[c["claim_id"]] = c
    rows, skipped = [], defaultdict(int)
    for cid in famR2["discovered"]:
        r, c = res.get(cid), recs.get(cid)
        if not r or not r.get("ok") or c is None:
            skipped["no result / record"] += 1
            continue
        r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
        r2spec, mespec = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
        if len(r2o) != len(r2spec) or len(meo) != len(mespec):
            skipped["option / spec count mismatch"] += 1
            continue
        o = r2o[0]
        h1 = r2spec[0]["h1"]
        assert h1 == o["h1"], cid
        bR2 = o["std"]["b"]
        j = next((k for k, m in enumerate(meo) if key(m) == key(o)), None)
        bME = meo[j]["std"]["b"] if j is not None else None
        sME = mespec[j]["s"] if j is not None else None
        rows.append(dict(cid=cid, paper=r["paper_id"], family=r["family"], binary=r2spec[0]["y_mode"] == "binary",
                         r2=(h1 * bR2 if bR2 is not None else None), me=(sME * bME if bME is not None else None),
                         O=bool(famR2["discovered"][cid]), verdict=ver.get(cid, {}).get("R2"),
                         P=(AM.interp_P(power[cid]["P"], t) if cid in power and power[cid].get("ok") and power[cid].get("usable") else None)))
    L = [f"POST HOC (provenance/posthoc_PH_plan_20261121.txt), PH-B. Label {a.label}; claims {a.claims}.",
         f"F-R2 claims {len(famR2['discovered'])}; analysed {len(rows)}; skipped {dict(skipped)}; e-BH depth t = {t:.1f}", ""]
    J = {}
    # B1
    L.append("B1 sign concordance with the claimed direction (pooled standardised estimate of the first option; ME = same columns):")
    for k, lab in (("r2", "R2 (modification)"), ("me", "ME (paired main effect)")):
        v = [(r[k] > 0, r["paper"]) for r in rows if r[k] is not None and r[k] != 0]
        n, x = len(v), sum(c for c, _ in v)
        m, ci = AM.cluster_boot_mean([float(c) for c, _ in v], [p for _, p in v])
        L.append(f"  {lab:24s} {AM.cp(x, n)}; cluster-bootstrap CI [{ci[0]:.3f}, {ci[1]:.3f}]; excluded (missing / zero) "
                 f"{len(rows) - n}")
        J[f"B1_{k}"] = dict(x=x, n=n, share=x / n if n else None, boot_ci=ci)
    both = [r for r in rows if r["r2"] not in (None, 0) and r["me"] not in (None, 0)]
    d, ci = AM.cluster_boot_mean([float(r["r2"] > 0) - float(r["me"] > 0) for r in both], [r["paper"] for r in both])
    L.append(f"  paired difference R2 - ME over {len(both)} claims: {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    lo = J["B1_r2"]["boot_ci"][0]
    rd = ("modifications present on average in the claimed direction" if lo > 0.5 else
          "no better than chance" if J["B1_r2"]["boot_ci"][0] <= 0.5 <= J["B1_r2"]["boot_ci"][1] else "below chance")
    L.append(f"  reading (rule fixed in the plan): R2 {rd}")
    J["B1_diff"] = dict(n=len(both), mean=d, ci=ci, reading=rd)
    L.append("")
    # B2
    L.append("B2 direct relative size r_direct = sum(h1 b_R2) / sum(s b_ME) (claims with both estimates):")
    for lab, sel in (("numeric / ordered outcome", False), ("binary outcome (log-OR)", True)):
        v = [r for r in rows if r["binary"] == sel and r["r2"] is not None and r["me"] is not None]
        if len(v) < 5:
            L.append(f"  {lab}: {len(v)} claims, not computed")
            continue
        est, ci, und = ratio_boot([r["r2"] for r in v], [r["me"] for r in v], [r["paper"] for r in v])
        L.append(f"  {lab}: claims {len(v)}; r_direct {est:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (undefined resamples {und}); "
                 f"mean aligned R2 {np.mean([r['r2'] for r in v]):+.4f}, mean aligned ME {np.mean([r['me'] for r in v]):+.4f}")
        J[f"B2_{'binary' if sel else 'numeric'}"] = dict(n=len(v), r_direct=est, ci=ci,
                                                        mean_r2=float(np.mean([r['r2'] for r in v])),
                                                        mean_me=float(np.mean([r['me'] for r in v])))
    L.append("")
    # B3
    L.append("B3 by modifier family (descriptive; expected discoveries at the e-BH depth, usable-P claims):")
    J["B3"] = {}
    for fam in sorted({r["family"] for r in rows}):
        v = [r for r in rows if r["family"] == fam]
        vp = [r for r in v if r["P"] is not None]
        P = np.sum([r["P"] for r in vp], axis=0) if vp else np.zeros(len(R_GRID))
        sc = [r["r2"] > 0 for r in v if r["r2"] not in (None, 0)]
        bs = sum(1 for r in v if r["verdict"] == "bounded_small")
        L.append(f"  {fam:18s} claims {len(v):3d}; O {sum(r['O'] for r in v)}; expected at r 0.5 / 1: {P[1]:5.1f} / {P[3]:5.1f} "
                 f"(usable {len(vp)}); R2 concordant {sum(sc)}/{len(sc)}; bounded_small {bs}/{len(v)}")
        J["B3"][fam] = dict(n=len(v), O=int(sum(r["O"] for r in v)), P05=float(P[1]), P1=float(P[3]), usable=len(vp),
                            conc=[int(sum(sc)), len(sc)], bounded=[bs, len(v)])
    out = MAIN / "results/posthoc" / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "ph_fig3.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(out / "ph_fig3.json", "w"), default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
