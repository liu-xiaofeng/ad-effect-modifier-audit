#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan RC-3 (provenance/posthoc_RC_review_checks_20261212.txt).
(a) The replicated modifications of the ensemble annotation: per-chunk estimates of the first option of the R2 reading
(cohort, tracer, n, standardized estimate and SE, one-sided P in the claimed direction) and leave-one-cohort-out (the
claim's e-value, the minimum over its options as in the frozen family construction, without each cohort, against the
published e-BH depth). (b) e-BH at q = 0.05 instead of 0.10 on the sealed e-values (ensemble and Qwen3.8): discoveries,
paired contrast (cluster bootstrap over papers) and r* at the q = 0.05 depth (E1 code of scripts/analyze_main_A1.py
with the threshold given; power interpolated as in the main analysis). Functions of analyze_main_A1.py and
ma_audit.py imported unchanged. Aggregates only. Output results/posthoc/RC/rc3.{txt,json}.
usage: PYTHONPATH=scratch/pylib_openpyxl rc3_discoveries_q05.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A  # noqa: E402
import ma_audit as MA  # noqa: E402
EV = A.ev   # the e-BH module of the frozen pipeline (analyze_main_A1.ev = p4_core.ev), used by ebh_flags

OUT = MAIN / "results/posthoc/RC"


def claim_e(c, k, drop=()):
    es = [A.option_e(o, tuple(drop)) for o in c["ev"][k]["options"]]
    es = [x for x in es if x is not None]
    return min(es) if es else 1.0


def ebh_q(evals, q):
    ids = [k for k, v in evals.items() if v is not None]
    rej = EV.ebh([evals[k] for k in ids], q)
    R = int(np.sum(rej))
    return {k: bool(r) for k, r in zip(ids, rej)}, (len(ids) / (q * max(R, 1)))


def main():
    J, L = {}, ["POST HOC RC-3", ""]
    D = A.load("confirm_ensemble_v1")
    famR2 = D["fam"]["F-R2"]
    t = famR2["t_depth"]
    hits = sorted(c for c, v in famR2["discovered"].items() if v)
    L.append(f"(a) replicated modifications, ensemble: {len(hits)}; published e-BH depth (R2) {t:.1f}")
    J["a"] = {}
    for cid in hits:
        c = D["claims"][cid]
        e0 = claim_e(c, "R2")
        assert abs(np.log(e0) - np.log(c["ev"]["R2"]["e"])) < 1e-6, (cid, e0, c["ev"]["R2"]["e"])
        opt = c["ev"]["R2"]["options"][0]
        chunks = [dict(chunk=r["chunk"], n=r["n"], b_std=r.get("b_std"), se_std=r.get("se_std"), p=r["p"])
                  for r in opt["chunks"] if not r["failed"]]
        cohorts = sorted({r["chunk"].split("|")[0] for o in c["ev"]["R2"]["options"] for r in o["chunks"] if not r["failed"]})
        loo = {co: claim_e(c, "R2", (co,)) for co in cohorts}
        J["a"][cid] = dict(family=c["family"], e=e0, options=len(c["ev"]["R2"]["options"]), pooled=opt["std"],
                           chunks=chunks, loo=loo, survives_all=all(v >= t for v in loo.values()),
                           cohorts_whose_removal_drops=[co for co, v in loo.items() if v < t])
        L.append(f"  claim {hits.index(cid) + 1} ({c['family']}): e {e0:.3g}; pooled std b {opt['std']['b']:.3f} "
                 f"(SE {opt['std']['se']:.3f}, n {opt['std']['n']}, chunks {opt['std']['k']}); options {len(c['ev']['R2']['options'])}")
        for r in chunks:
            L.append(f"      {r['chunk']:24s} n {r['n']:5d}  b_std {r['b_std']:+.3f}  SE {r['se_std']:.3f}  one-sided P {r['p']:.2g}")
        L.append(f"      leave one cohort out: " + "; ".join(f"{co} {v:.3g}" for co, v in loo.items())
                 + f" -> below the depth without: {J['a'][cid]['cohorts_whose_removal_drops'] or 'none'}")
    L += ["", "(b) e-BH at q = 0.05 (sealed e-values; families as frozen)"]
    J["b"] = {}
    for lab in ("confirm_ensemble_v1", "confirm_q38_r2"):
        Dl = A.load(lab)
        pair = sorted(Dl["fam"]["F-R2"]["discovered"])
        fl, th = {}, {}
        for k, fam in (("R2", "F-R2"), ("ME", "F-ME")):
            ev = {c: Dl["claims"][c]["ev"][k]["e"] for c in Dl["fam"][fam]["discovered"]}
            f10, t10 = A.ebh_flags(ev)
            assert f10 == {c: bool(v) for c, v in Dl["fam"][fam]["discovered"].items()}, (lab, k)   # code check
            fl[k], th[k] = ebh_q(ev, 0.05)
        paired = [c for c in pair if c in Dl["fam"]["F-ME"]["discovered"]]
        con = MA.contrast(Dl, paired, fl["R2"], fl["ME"])
        bs, n, miss = A.e1(Dl, t=th["R2"], O_override=fl["R2"])
        pt = bs["point"] if bs else {}
        J["b"][lab] = dict(t_R2=th["R2"], t_ME=th["ME"], R2=sum(fl["R2"].values()), ME=sum(fl["ME"].values()),
                           contrast=con, rstar=dict(text=A.fmt_r(bs) if bs else "not computed", claims=n, without_P=miss,
                                                    rstar=pt.get("rstar"), ci=[float(x) for x in bs["ci95"]] if bs else None))
        L.append(f"  {lab}: depth R2 {th['R2']:.1f}, ME {th['ME']:.1f}; discoveries R2 {J['b'][lab]['R2']}, ME {J['b'][lab]['ME']}; "
                 f"paired n {con['n']}: modifications {con['O']}, main effects {con['Q']}, difference {con['diff']:+.3f} "
                 f"[{con['ci'][0]:+.3f}, {con['ci'][1]:+.3f}]; {J['b'][lab]['rstar']['text']} (claims {n})")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(J, open(OUT / "rc3.json", "w"), indent=1, default=float)
    (OUT / "rc3.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
