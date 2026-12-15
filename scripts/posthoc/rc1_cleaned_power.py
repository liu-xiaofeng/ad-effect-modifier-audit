#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan RC-1 (provenance/posthoc_RC_review_checks_20261212.txt).
Source-cleaned implied size with re-simulated power. The 19 paired claims (ensemble) whose tests used a cohort that the
full text shows the paper used (plan MA) get their power simulated again with the frozen worker of
scripts/run_power_A1.py (imported unchanged; its gate runs first), with those cohorts added to the excluded sources, at
the frozen draws, seed, grid and n_verify plus the source-cleaned e-BH depth. r* with the E1 code of
scripts/analyze_main_A1.py and the source-cleaned discoveries and depth of plan MA (scripts/posthoc/ma_audit.py
cleaned_flags, fitted, contrast; imported unchanged), for all paired claims and for the 185 judged strict or related.
Aggregates only. Output results/posthoc/RC/rc1.{txt,json}.
usage: PYTHONPATH=scratch/pylib_openpyxl rc1_cleaned_power.py [--workers N]"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A  # noqa: E402
import ma_audit as MA  # noqa: E402
import run_power_A1 as P1  # noqa: E402

OUT = MAIN / "results/posthoc/RC"
ROLES = ["C1", "C2", "E"]


def rs(bs, n, miss):
    if not bs:
        return dict(claims=n, without_P=miss, text="not computed")
    pt = bs["point"]
    lo, hi = bs["ci95"]
    return dict(claims=n, without_P=miss, rstar=pt["rstar"], bound=pt["bound"], O=pt["O"], ci=[float(lo), float(hi)],
                text=A.fmt_r(bs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    mode, hashes = P1.a1_gate(ROLES, None)
    D = A.load("confirm_ensemble_v1")
    CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
    famR2, famME = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
    pair = sorted(famR2)
    mc = json.load(open(MAIN / "results/posthoc/MA/mapping_consensus.json"))["tests"]
    mkey = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
    cat = {mkey[t]["claim_id"]: v["Q9"] for t, v in mc.items()}
    src = json.load(open(MAIN / "results/posthoc/MA/source_consensus.json"))["papers"]
    pmid = {c: str(CL[c]["pmid"]) for c in pair}
    conf = {c: sorted(set(src[pmid[c]]["used"] or ()) & MA.fitted(D["claims"][c])) for c in pair}
    affected = sorted(c for c in pair if conf[c])
    fl, info = MA.cleaned_flags(D, pair, conf)
    assert len(affected) == 19 and (info["R2"]["R"], info["ME"]["R"]) == (6, 145), (len(affected), info)
    dec = {c for c in pair if cat[c] in ("strict", "related")}
    assert len(dec) == 185

    P1.rc.DF, counts = P1.rc.load_tables(ROLES)
    P1.rc.CLAIMS, integ = P1.rc.load_claims("ensemble_v1", "primary", list(P1.rc.DF.columns))
    t_clean = info["R2"]["t"]
    t_orig = D["fam"]["F-R2"]["t_depth"]
    thr = sorted(set(P1.rc.THR_GRID + [round(t_orig, 6), round(t_clean, 6)]))
    idx = []
    for i, c in enumerate(P1.rc.CLAIMS):
        if c["claim_id"] in affected and c["claim_id"] in D["power"]:
            c["sources"] = sorted(set(c["sources"]) | set(conf[c["claim_id"]]))   # confirmed sources excluded too
            idx.append(i)
    with Pool(a.workers) as pool:
        new = pool.map(P1._power_one_A1, [(i, thr, 1000, False) for i in idx], chunksize=1)
    newp = {r["claim_id"]: r for r in new}
    merged = dict(D["power"])
    merged.update(newp)

    J = dict(plan="RC-1", mode=mode, affected=len(affected), affected_with_power=len(idx),
             power_ok=sum(r["ok"] for r in new), power_usable=sum(bool(r.get("usable")) for r in new),
             verify_max_dp=max([r.get("verify_max_dp", 0) for r in new if r["ok"]] or [0]),
             t_orig=t_orig, t_clean=t_clean, cleaned=info, sets={})
    L = ["POST HOC RC-1 - source-cleaned implied size with re-simulated power (ensemble; confirmation roles C1, C2, E)",
         f"claims with a confirmed source cohort {len(affected)} (with a power record {len(idx)}); new power records ok "
         f"{J['power_ok']}, usable {J['power_usable']}; self-check max |dp| {J['verify_max_dp']:.2e}",
         f"e-BH depth R2: published {t_orig:.1f} -> source-cleaned {t_clean:.1f}; discoveries R2 {info['R2']['R']}, ME {info['ME']['R']}", ""]
    for name, S in (("(i) all paired claims", set(pair)), ("(ii) strict or related", dec)):
        con = MA.contrast(D, S, fl["R2"], fl["ME"])
        r_new = rs(*A.e1(D, subset=S, t=t_clean, O_override=fl["R2"], power_override=merged))
        r_old = rs(*A.e1(D, subset=S - set(affected), t=t_clean, O_override=fl["R2"]))
        r_ma = rs(*A.e1(D, subset=S - set(affected)))           # as reported by plan MA (code check)
        J["sets"][name] = dict(contrast=con, rstar_resimulated=r_new, rstar_without_affected=r_old, rstar_plan_MA=r_ma)
        L.append(f"{name}: n {con['n']} ({con['papers']} papers); modifications {con['O']}, main effects {con['Q']}; "
                 f"difference {con['diff']:+.3f} [{con['ci'][0]:+.3f}, {con['ci'][1]:+.3f}]")
        L.append(f"   r* with re-simulated power for the 19: {r_new['text']}; claims {r_new['claims']} (without P {r_new['without_P']})")
        L.append(f"   r* without the 19 (plan MA approach, cleaned depth): {r_old['text']}; claims {r_old['claims']}")
        L.append(f"   r* as reported by plan MA (without the 19, published depth and discoveries): {r_ma['text']}")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(J, open(OUT / "rc1.json", "w"), indent=1, default=float)
    with open(OUT / "rc1_power.jsonl", "w") as f:
        for r in new:
            f.write(json.dumps(r, default=float) + "\n")
    (OUT / "rc1.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
