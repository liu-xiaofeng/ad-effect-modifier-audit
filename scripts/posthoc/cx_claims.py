#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: CX-1 and CX-2 of provenance/posthoc_CX_cohort_examples_exposure_20261202.txt.
  CX-1  cohort-resolved estimates of the F-R2 claims (chunk estimates of the sealed result file, pooled within cohort
        with sample-size weights; per-cohort sign shares and direct ratio; leave-one-cohort-out direct ratio)
  CX-2  most-tested claim types (every type with >= 3 tested claims from >= 2 papers)
Reads claim-level sealed results only (no participant rows). Nothing frozen or sealed is modified.
Outputs results/posthoc/<out>/cx_claims.txt and cx_claims.json.
usage: cx_claims.py --label confirm_ensemble_v1 --claims ensemble_v1 --out CX_ens"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts/posthoc"))
import analyze_main_A1 as AM  # noqa: E402
import ph_fig3_highlights as PH  # noqa: E402

FAM7 = {"sex", "apoe4", "amyloid", "clinical_stage", "age", "race_ethnicity", "education_reserve"}
MODF = {"M-sub", "M-cont", "U-nodirection"}


def key(o):
    return json.dumps([o.get("x"), o.get("y"), o.get("scale")], default=str)


def pool_n(chunks, drop=None):
    """p4_core.pool with weights 'n' on the chunk rows of the result file (continuous / ordered outcomes)."""
    rows = [c for c in chunks if not c.get("failed") and c.get("se_std") and math.isfinite(c["se_std"]) and c["se_std"] > 0
            and c.get("b_std") is not None and math.isfinite(c["b_std"]) and (drop is None or c["chunk"].split("|")[0] != drop)]
    if not rows:
        return None
    w = np.array([float(c["n"]) for c in rows])
    b = np.array([c["b_std"] for c in rows])
    return float((w * b).sum() / w.sum())


def by_cohort(chunks):
    d = defaultdict(list)
    for c in chunks:
        d[c["chunk"].split("|")[0]].append(c)
    out = {}
    for k, v in d.items():
        b = pool_n(v)
        if b is not None:
            out[k] = (b, int(sum(c["n"] for c in v if not c.get("failed"))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = MAIN / "confirm" / a.label
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    fv = json.load(open(base / "SEALED/families_verdicts.json"))
    famR2, ver = fv["families"]["F-R2"], fv["verdicts"]
    allc = [json.loads(line) for line in open(MAIN / "claims" / a.claims / "claims.jsonl")]
    recs = {c["claim_id"]: c for c in allc if c.get("testable")}
    rows = []
    for cid in famR2["discovered"]:
        r, c = res.get(cid), recs.get(cid)
        if not r or not r.get("ok") or c is None:
            continue
        r2o, meo = r["ev"]["R2"]["options"], r["ev"].get("ME", {}).get("options", [])
        r2spec, mespec = c["record"]["readings"]["R2"], c["record"]["readings"].get("ME", [])
        if len(r2o) != len(r2spec) or len(meo) != len(mespec):
            continue
        o, h1 = r2o[0], r2spec[0]["h1"]
        j = next((k for k, m in enumerate(meo) if key(m) == key(o)), None)
        an = c["annotation"]
        rows.append(dict(cid=cid, paper=r["paper_id"], family=r["family"], binary=r2spec[0]["y_mode"] == "binary",
                         h1=h1, s=(mespec[j]["s"] if j is not None else None), r2=o, me=(meo[j] if j is not None else None),
                         O=bool(famR2["discovered"][cid]), v_r2=ver.get(cid, {}).get("R2"), v_me=ver.get(cid, {}).get("ME"),
                         type=(an["exposure"], an["outcome"], c["family"]), stronger_in=an.get("stronger_in"),
                         modifier_text=an.get("modifier_text"), exposure_text=an.get("exposure_text"),
                         outcome_text=an.get("outcome_text"), xy=an.get("xy_direction")))
    L = [f"POST HOC (provenance/posthoc_CX_cohort_examples_exposure_20261202.txt), CX-1 and CX-2. Label {a.label}; claims {a.claims}.",
         f"F-R2 claims {len(famR2['discovered'])}; with result and record {len(rows)}.", ""]
    J = {}

    # ---------------------------------------------------------------------------------------------- CX-1
    num = [r for r in rows if not r["binary"] and r["me"] is not None and r["r2"]["std"].get("b") is not None
           and r["me"]["std"].get("b") is not None]
    # check: re-pooling all chunks reproduces the stored pooled estimates, and the direct ratio of PH-B2
    dmax = 0.0
    for r in num:
        for k in ("r2", "me"):
            b = pool_n(r[k]["chunks"])
            dmax = max(dmax, abs(b - r[k]["std"]["b"]))
    R2 = np.array([r["h1"] * r["r2"]["std"]["b"] for r in num])
    ME = np.array([r["s"] * r["me"]["std"]["b"] for r in num])
    papers = [r["paper"] for r in num]
    full, ci, _ = PH.ratio_boot(R2, ME, papers)
    L += ["CX-1 cohort-resolved estimates (continuous / ordered outcomes, first R2 option and its paired ME option)",
          f"  claims {len(num)}; check: max |re-pooled - stored pooled estimate| = {dmax:.2e}; direct ratio, all cohorts "
          f"{full:.4f} [{ci[0]:.3f}, {ci[1]:.3f}]", ""]
    J["cx1_full"] = dict(n=len(num), ratio=full, ci=ci, check_max_abs_diff=dmax)
    cohorts = sorted({c["chunk"].split("|")[0] for r in num for c in r["r2"]["chunks"]} |
                     {c["chunk"].split("|")[0] for r in num for c in r["me"]["chunks"]})
    mat = []
    for r in num:
        a2, am = by_cohort(r["r2"]["chunks"]), by_cohort(r["me"]["chunks"])
        mat.append(dict(family=r["family"], replicated=r["O"], r2_pooled=float(r["h1"] * r["r2"]["std"]["b"]),
                        me_pooled=float(r["s"] * r["me"]["std"]["b"]),
                        r2={k: r["h1"] * v[0] for k, v in a2.items()}, me={k: r["s"] * v[0] for k, v in am.items()},
                        n={k: v[1] for k, v in a2.items()}))
    J["cx1_matrix"] = mat
    L.append("  per cohort: claims with both estimates | share in the claimed direction, ME | R2 | direct ratio [95% CI] | median n per claim")
    J["cx1_cohort"] = {}
    for k in cohorts:
        ii = [i for i, m in enumerate(mat) if k in m["r2"] and k in m["me"]]
        if not ii:
            continue
        r2 = np.array([mat[i]["r2"][k] for i in ii])
        me = np.array([mat[i]["me"][k] for i in ii])
        pp = [papers[i] for i in ii]
        s_me, ci_me = AM.cluster_boot_mean((me > 0).astype(float), pp)
        s_r2, ci_r2 = AM.cluster_boot_mean((r2 > 0).astype(float), pp)
        rt, rci, nbad = PH.ratio_boot(r2, me, pp)
        mn = float(np.median([mat[i]["n"][k] for i in ii]))
        L.append(f"    {k:10s} {len(ii):4d} | {s_me:.3f} [{ci_me[0]:.3f}, {ci_me[1]:.3f}] | {s_r2:.3f} [{ci_r2[0]:.3f}, {ci_r2[1]:.3f}] | "
                 f"{rt:+.3f} [{rci[0]:+.3f}, {rci[1]:+.3f}] | {mn:.0f}")
        J["cx1_cohort"][k] = dict(n=len(ii), share_me=s_me, ci_me=ci_me, share_r2=s_r2, ci_r2=ci_r2, ratio=rt, ratio_ci=rci,
                                  mean_r2=float(r2.mean()), mean_me=float(me.mean()), median_n=mn)
    L += ["", "  leave one cohort out: claims that keep both estimates | direct ratio [95% CI]"]
    J["cx1_loo"] = {}
    for k in cohorts:
        v = []
        for r in num:
            b2, bm = pool_n(r["r2"]["chunks"], drop=k), pool_n(r["me"]["chunks"], drop=k)
            if b2 is not None and bm is not None:
                v.append((r["h1"] * b2, r["s"] * bm, r["paper"]))
        rt, rci, _ = PH.ratio_boot([x[0] for x in v], [x[1] for x in v], [x[2] for x in v])
        L.append(f"    without {k:10s} {len(v):4d} | {rt:+.3f} [{rci[0]:+.3f}, {rci[1]:+.3f}]")
        J["cx1_loo"][k] = dict(n=len(v), ratio=rt, ci=rci)
    a_ok = all(v["ci"][1] < 1 and ci[0] <= v["ratio"] <= ci[1] for v in J["cx1_loo"].values())
    big = {k: v for k, v in J["cx1_cohort"].items() if v["n"] >= 30}
    b_ok = all(v["share_me"] > v["share_r2"] for v in big.values())
    J["cx1_reading"] = dict(a_leave_one_out=bool(a_ok), b_sign_shares=bool(b_ok), cohorts_30=len(big),
                            consistent=bool(a_ok and b_ok))
    L += ["", f"  reading (rule fixed in the plan): (a) leave-one-out {'MET' if a_ok else 'NOT MET'}; (b) ME share > R2 share in "
              f"all {len(big)} cohorts with >= 30 claims {'MET' if b_ok else 'NOT MET'} -> "
              f"{'consistent across cohorts' if a_ok and b_ok else 'NOT consistent across cohorts'}", ""]

    # ---------------------------------------------------------------------------------------------- CX-2
    corp = defaultdict(set)
    for c in allc:
        if c["form"] in MODF and c["family"] in FAM7:
            corp[(c["annotation"]["exposure"], c["annotation"]["outcome"], c["family"])].add(c["paper_id"])
    tested, tp = Counter(), defaultdict(set)
    for r in rows:
        tested[r["type"]] += 1
        tp[r["type"]].add(r["paper"])
    types = sorted([t for t in tested if tested[t] >= 3 and len(tp[t]) >= 2], key=lambda t: (-tested[t], -len(corp[t]), t))
    L.append(f"CX-2 most-tested claim types: {len(types)} types with >= 3 tested claims from >= 2 papers "
             f"(of {len(tested)} types among the tested claims; {len(corp)} types in the corpus)")
    J["cx2"] = []
    for t in types:
        cl = [r for r in rows if r["type"] == t]
        items = []
        for r in cl:
            def orient(std, s):
                if std is None or std.get("b") is None:
                    return None
                lo, hi = s * std["lo90"], s * std["hi90"]
                return [float(s * std["b"]), float(min(lo, hi)), float(max(lo, hi))]
            items.append(dict(claim_id=r["cid"], pmid=str(r["paper"]), binary=r["binary"], r2=orient(r["r2"]["std"], r["h1"]),
                              me=orient(r["me"]["std"], r["s"]) if r["me"] is not None else None, replicated=r["O"],
                              v_r2=r["v_r2"], v_me=r["v_me"], stronger_in=r["stronger_in"], modifier_text=r["modifier_text"],
                              exposure_text=r["exposure_text"], outcome_text=r["outcome_text"], xy=r["xy"]))
        cont = [i for i in items if not i["binary"] and i["r2"] and i["me"]]
        m2 = float(np.mean([i["r2"][0] for i in cont])) if cont else None
        mm = float(np.mean([i["me"][0] for i in cont])) if cont else None
        L.append(f"  {str(t):62s} tested {tested[t]} (papers {len(tp[t])}; corpus papers {len(corp[t])}); continuous {len(cont)}; "
                 f"mean ME {mm if mm is None else round(mm, 3)}, mean R2 {m2 if m2 is None else round(m2, 3)}; "
                 f"ME replicated {sum(i['v_me'] == 'replicated' for i in items)}, R2 replicated {sum(i['replicated'] for i in items)}")
        for i in items:
            L.append(f"        stronger in: {str(i['stronger_in'])[:38]:38s} | X: {str(i['exposure_text'])[:34]:34s} | Y: {str(i['outcome_text'])[:30]:30s} | "
                     f"ME {i['me'][0] if i['me'] else None!s:.6} R2 {i['r2'][0] if i['r2'] else None!s:.6}{' (binary)' if i['binary'] else ''}")
        J["cx2"].append(dict(type=list(t), tested=tested[t], papers=len(tp[t]), corpus_papers=len(corp[t]), mean_r2=m2, mean_me=mm,
                             claims=items))
    J["cx2_corpus"] = dict(types_in_corpus=len(corp), max_papers_per_type=max(len(v) for v in corp.values()),
                           types_tested=len(tested), types_shown=len(types))
    out = MAIN / "results/posthoc" / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "cx_claims.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(out / "cx_claims.json", "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
