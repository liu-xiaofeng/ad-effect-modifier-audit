#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan RC-2 (provenance/posthoc_RC_review_checks_20261212.txt).
Claim-level agreement of each annotation with the two human references. Claim lines are matched to the consensus with
scripts/build_adjudication.py (match, norm; imported unchanged through scripts/safeguard_select.py, as in nm_kappa.py and
hr2_kappa.py); an invalid or missing annotation has no lines. Precision = matched / annotation lines, recall = matched /
consensus lines, for all lines and for lines in the seven modifier families; among matched lines, agreement on exposure,
outcome, modifier, stronger group, direction, form and evidence; abstract-level counts. Reference 1: 60 abstracts,
unweighted; reference 2: 60 abstracts with the design weights of plan HR2 (bootstrap within strata). 95% CIs by
percentile bootstrap over abstracts (2,000 resamples, seed 20261121). Public abstracts only; aggregates only.
Output results/posthoc/RC/rc2.{txt,json}.
usage: rc2_claim_level.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
import safeguard_select as SS  # noqa: E402
import nm_kappa as NM  # noqa: E402

OUT = MAIN / "results/posthoc/RC"
ANN = (("Ensemble (main text)", "ensemble_v1"), ("Qwen3.8 (prespecified)", "full_q38_v1.1_r2"),
       ("Claude Opus 5.5", "full_claude_relay_v1.1_r2"), ("Gemma 4", "full_gemma4_v1.1_r2"), ("Qwen4", "full_q4_v1.1_r2"),
       ("Gemini 4 Carbon", "full_gem4_v1.1_r2"), ("GPT 6.2 Sol", "full_gpt6_codex_v1.1_r2"))
SEVEN = {"sex", "apoe4", "race_ethnicity", "age", "education_reserve", "amyloid", "clinical_stage"}
FIELDS = ("exposure", "outcome", "modifier", "stronger_in", "xy_direction", "form", "evidence")


def per_abstract(cons, run, A):
    """per abstract: [cons lines, ann lines, matched] for all and seven-family lines, field agreement counts."""
    rows = []
    for a in A:
        lc, lk = SS.lines_of(cons, a), SS.lines_of(run, a)
        pairs, _, _ = SS.BA.match(lc, lk)
        c7 = [x for x in lc if x.get("modifier") in SEVEN]
        k7 = [x for x in lk if x.get("modifier") in SEVEN]
        p7, _, _ = SS.BA.match(c7, k7)
        agree = {f: sum(SS.BA.norm(lc[i].get(f)) == SS.BA.norm(lk[j].get(f)) for i, j in pairs) for f in FIELDS}
        rows.append(dict(nc=len(lc), nk=len(lk), m=len(pairs), nc7=len(c7), nk7=len(k7), m7=len(p7), agree=agree))
    return rows


def ratio(rows, w, num, den):
    n = sum(wi * r[num] for r, wi in zip(rows, w))
    d = sum(wi * r[den] for r, wi in zip(rows, w))
    return n / d if d else float("nan")


def boot(rows, w, strata, num, den):
    rng = np.random.default_rng(SS.SEED)
    strata = np.asarray(strata)
    idx = {s: np.flatnonzero(strata == s) for s in sorted(set(strata.tolist()))}
    vals = []
    for _ in range(SS.B):
        take = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx.values()])
        v = ratio([rows[i] for i in take], [w[i] for i in take], num, den)
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]


def main():
    A1, _, excl = NM.units()
    key2 = json.load(open(MAIN / "forms/human_round_v2_internal/_KEY_human_round_v2.json"))
    items = sorted(key2["items"], key=lambda d: d["k"])
    A2 = [d["corpus_a"] for d in items]
    S2 = [d["stratum"] for d in items]
    nS = {s: S2.count(s) for s in set(S2)}
    W2 = [key2["frame"][s] / nS[s] for s in S2]
    refs = (("Reference 1 (S.L. + Y.G.)", "human_consensus", A1, [1.0] * len(A1), ["all"] * len(A1)),
            ("Reference 2 (F.Z. + X.Y., weighted)", "human2_consensus", A2, W2, S2))
    J, L = {}, ["POST HOC RC-2 - claim-level agreement with the human references (precision = matched / annotation "
                "lines; recall = matched / consensus lines; 95% CI bootstrap over abstracts)", ""]
    for rname, cons, A, W, S in refs:
        J[rname] = {}
        L.append(rname)
        for name, run in ANN:
            rows = per_abstract(cons, run, A)
            d = dict(precision=ratio(rows, W, "m", "nk"), precision_ci=boot(rows, W, S, "m", "nk"),
                     recall=ratio(rows, W, "m", "nc"), recall_ci=boot(rows, W, S, "m", "nc"),
                     precision7=ratio(rows, W, "m7", "nk7"), recall7=ratio(rows, W, "m7", "nc7"),
                     lines=dict(consensus=sum(r["nc"] for r in rows), annotation=sum(r["nk"] for r in rows),
                                matched=sum(r["m"] for r in rows)),
                     agree={f: sum(r["agree"][f] for r in rows) for f in FIELDS},
                     abstracts=dict(both=sum(r["nc"] > 0 and r["nk"] > 0 for r in rows),
                                    neither=sum(r["nc"] == 0 and r["nk"] == 0 for r in rows),
                                    reference_only=sum(r["nc"] > 0 and r["nk"] == 0 for r in rows),
                                    annotation_only=sum(r["nc"] == 0 and r["nk"] > 0 for r in rows)))
            J[rname][name] = d
            f2 = lambda v: f"{v:.2f}"  # noqa: E731
            m = d["lines"]["matched"]
            L.append(f"  {name:24s} precision {f2(d['precision'])} [{f2(d['precision_ci'][0])}, {f2(d['precision_ci'][1])}]  "
                     f"recall {f2(d['recall'])} [{f2(d['recall_ci'][0])}, {f2(d['recall_ci'][1])}]  "
                     f"(seven families {f2(d['precision7'])} / {f2(d['recall7'])}); lines consensus {d['lines']['consensus']}, "
                     f"annotation {d['lines']['annotation']}, matched {m}; matched lines agreeing: "
                     + ", ".join(f"{f} {d['agree'][f]}" for f in FIELDS) + f"; abstracts {d['abstracts']}")
        L.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(J, open(OUT / "rc2.json", "w"), indent=1)
    (OUT / "rc2.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
