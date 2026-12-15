#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: MX-1 and MX-2 of provenance/posthoc_MX_mechanism_20261202.txt.
  MX-1  the prespecified R1 reading (effect within the named group), summarized with e-BH at q = 0.10 over the F-R2
        claims, against R2 and ME on the same paired claims
  MX-2  analytic model of selection on significance in the source studies (claim list + pooled claim-level ME)
Reads claim-level sealed results and the claim list only (no participant rows). Nothing frozen or sealed is modified.
Outputs results/posthoc/<out>/mx.txt and mx.json.
usage: mx_mechanism.py --label confirm_ensemble_v1 --claims ensemble_v1 --rstar 0.289 --out MX_ens"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts/posthoc"))
import analyze_main_A1 as AM  # noqa: E402
import ph_fig3_highlights as PH  # noqa: E402

Z = stats.norm.isf(0.025)


def key(o):
    return json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)


def boot_diff(a, b, papers):
    return AM.cluster_boot_mean([float(x) - float(y) for x, y in zip(a, b)], papers)


def sel_model(d, s):
    """Normal model: estimate ~ N(d, s^2), published if estimate > Z s. Returns (power, E[estimate | published])."""
    a = (Z * s - d) / s
    p = float(stats.norm.sf(a))
    m = float(d + s * stats.norm.pdf(a) / p) if p > 0 else float("nan")
    return p, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--rstar", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = MAIN / "confirm" / a.label
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    fv = json.load(open(base / "SEALED/families_verdicts.json"))
    famR2, famME = fv["families"]["F-R2"]["discovered"], fv["families"]["F-ME"]["discovered"]
    recs = {}
    for line in open(MAIN / "claims" / a.claims / "claims.jsonl"):
        c = json.loads(line)
        if c.get("testable"):
            recs[c["claim_id"]] = c
    paper = {cid: res[cid]["paper_id"] for cid in famR2 if cid in res}
    L = [f"POST HOC (provenance/posthoc_MX_mechanism_20261202.txt), MX-1 and MX-2. Label {a.label}; claims {a.claims}.", ""]
    J = {}

    # ---------------------------------------------------------------------------------------------- MX-1
    # check: the e-BH helper reproduces the sealed F-R2 discoveries from the R2 claim e-values
    eR2 = {cid: res[cid]["ev"]["R2"]["e"] for cid in famR2 if res.get(cid, {}).get("ok") and "R2" in res[cid]["ev"]}
    fl, _ = AM.ebh_flags(eR2)
    mism = sum(fl[c] != bool(famR2[c]) for c in fl)
    eR1 = {cid: res[cid]["ev"]["R1"]["e"] for cid in famR2
           if res.get(cid, {}).get("ok") and "R1" in res[cid]["ev"] and res[cid]["ev"]["R1"].get("e") is not None}
    fR1, depth = AM.ebh_flags(eR1)
    pair = [c for c in famR2 if c in famME and c in fR1]
    pp = [paper[c] for c in pair]
    O = [bool(famR2[c]) for c in pair]
    R = [fR1[c] for c in pair]
    Q = [bool(famME[c]) for c in pair]
    R10 = [eR1[c] >= 10 for c in pair]
    n = len(pair)
    dRO, ciRO = boot_diff(R, O, pp)
    dQR, ciQR = boot_diff(Q, R, pp)
    dir1 = []
    for c in pair:
        o = res[c]["ev"]["R1"]["options"][0]
        spec = recs[c]["record"]["readings"].get("R1") or []
        if o["std"].get("b") is not None and spec:
            dir1.append(spec[0]["s"] * o["std"]["b"] > 0)
    L += ["MX-1 effect within the named group (R1)",
          f"  check: e-BH helper vs sealed F-R2 discoveries, mismatches {mism} of {len(fl)}",
          f"  F-R2 claims with an R1 e-value {len(eR1)}; e-BH depth {depth:.1f}; R1 discoveries {sum(fR1.values())}",
          f"  paired claims with R1: {n} (of {sum(1 for c in famR2 if c in famME)})",
          f"    R2 (modification)      {AM.cp(sum(O), n)}",
          f"    R1 (named group)       {AM.cp(sum(R), n)}   (e >= 10: {sum(R10)})",
          f"    ME (main effect)       {AM.cp(sum(Q), n)}",
          f"    R1 - R2 {dRO:+.3f} [{ciRO[0]:+.3f}, {ciRO[1]:+.3f}];  ME - R1 {dQR:+.3f} [{ciQR[0]:+.3f}, {ciQR[1]:+.3f}]",
          f"    pooled R1 estimate in the claimed direction: {sum(dir1)} of {len(dir1)}"]
    ok1 = sum(R) >= sum(Q) / 2 and ciRO[0] > 0
    L += [f"  reading (rule fixed in the plan): R >= Q/2 {'MET' if sum(R) >= sum(Q) / 2 else 'NOT MET'}; CI of R - O above 0 "
          f"{'MET' if ciRO[0] > 0 else 'NOT MET'} -> {'effect present in the named group' if ok1 else 'NOT shown'}", ""]
    J["mx1"] = dict(n=n, O=sum(O), R=sum(R), Q=sum(Q), R_e10=sum(R10), d_RO=dRO, ci_RO=ciRO, d_QR=dQR, ci_QR=ciQR,
                    dir_R1=[sum(dir1), len(dir1)], ebh_check_mismatch=mism, met=bool(ok1))
    # verdict cross-tab of the paired claims with R1 (for a figure row)
    J["mx1"]["cross"] = {f"R2={int(o)}|R1={int(r)}|ME={int(q)}": sum(1 for x in zip(O, R, Q) if x == (o, r, q))
                         for o in (0, 1) for r in (0, 1) for q in (0, 1)}

    # ---------------------------------------------------------------------------------------------- MX-2
    rows = []
    for cid in famR2:
        r, c = res.get(cid), recs.get(cid)
        if not r or not r.get("ok") or c is None or cid not in famME:
            continue
        r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
        r2spec, mespec = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
        if r2spec[0]["y_mode"] == "binary" or len(r2o) != len(r2spec) or len(meo) != len(mespec):
            continue
        o = r2o[0]
        j = next((k for k, m in enumerate(meo) if key(m) == key(o)), None)
        if j is None or o["std"].get("b") is None or meo[j]["std"].get("b") is None:
            continue
        nt = c["annotation"].get("n_total")
        rows.append(dict(cid=cid, paper=r["paper_id"], n=(float(nt) if isinstance(nt, (int, float)) and nt >= 20 else None),
                         two=c["annotation"].get("modifier_type") == "subgroups",
                         me=mespec[j]["s"] * meo[j]["std"]["b"], r2=r2spec[0]["h1"] * o["std"]["b"]))
    use = [x for x in rows if x["n"] is not None]
    out = {}
    for lab, rs in (("rstar", a.rstar), ("zero", 0.0), ("one", 1.0)):
        P, M, ME = [], [], []
        for x in use:
            s = (2.0 if x["two"] else 1.0) / math.sqrt(x["n"])
            p, m = sel_model(rs * max(x["me"], 0.0), s)
            x[f"power_{lab}"], x[f"M_{lab}"] = p, m
            P.append(p)
            if x["me"] > 0:
                M.append(m)
                ME.append(x["me"])
        out[lab] = dict(median_power=float(np.median(P)), rho=float(np.sum(M) / np.sum(ME)), n_rho=len(ME))
    ns = np.array([x["n"] for x in use])
    L += ["MX-2 selection on significance in the source studies (normal model; s = 2/sqrt(n) two groups, 1/sqrt(n) continuous)",
          f"  continuous paired claims {len(rows)}; with source n >= 20: {len(use)}; two-group modifier {sum(x['two'] for x in use)}",
          f"  source n: median {np.median(ns):.0f} (IQR {np.percentile(ns, 25):.0f} to {np.percentile(ns, 75):.0f})"]
    for lab, d in out.items():
        L.append(f"  true size {lab:6s}: median power {d['median_power']:.3f}; predicted published size / main effect rho = "
                 f"{d['rho']:.2f} (claims with ME > 0: {d['n_rho']})")
    ok2 = out["rstar"]["rho"] >= 0.75 and out["rstar"]["median_power"] <= 0.5
    # secondary: direct ratio by tertile of source n
    cut = np.percentile(ns, [100 / 3, 200 / 3])
    tert = []
    for k in range(3):
        sel = [x for x in use if (k == 0 and x["n"] <= cut[0]) or (k == 1 and cut[0] < x["n"] <= cut[1]) or (k == 2 and x["n"] > cut[1])]
        rt, ci, _ = PH.ratio_boot([x["r2"] for x in sel], [x["me"] for x in sel], [x["paper"] for x in sel])
        tert.append(dict(k=k, n_claims=len(sel), n_lo=float(min(x["n"] for x in sel)), n_hi=float(max(x["n"] for x in sel)), ratio=rt, ci=ci))
        L.append(f"  tertile {k + 1}: source n {tert[-1]['n_lo']:.0f}-{tert[-1]['n_hi']:.0f}, {len(sel)} claims, direct ratio "
                 f"{rt:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    sec = tert[0]["ratio"] == min(t["ratio"] for t in tert)
    L += [f"  reading (rule fixed in the plan): rho >= 0.75 {'MET' if out['rstar']['rho'] >= 0.75 else 'NOT MET'}; median power <= 0.5 "
          f"{'MET' if out['rstar']['median_power'] <= 0.5 else 'NOT MET'} -> {'selection can account for the overstatement' if ok2 else 'NOT shown'}; "
          f"secondary (lowest tertile lowest) {'MET' if sec else 'NOT MET'}"]
    J["mx2"] = dict(n_claims=len(use), median_n=float(np.median(ns)), iqr_n=[float(np.percentile(ns, 25)), float(np.percentile(ns, 75))],
                    models=out, tertiles=tert, met=bool(ok2), secondary_met=bool(sec),
                    points=[dict(n=x["n"], two=x["two"], me=x["me"], r2=x["r2"], power=x["power_rstar"], M=x["M_rstar"]) for x in use])
    o = MAIN / "results/posthoc" / a.out
    o.mkdir(parents=True, exist_ok=True)
    (o / "mx.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(o / "mx.json", "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
