#!/usr/bin/env python3
"""P4 main, WP2 step 3: agreement of the local-model annotation (Qwen3.8-27B, guideline v1) with the pilot's model
annotation (Claude subagents, guideline v0, batches b1-b8) on the 300 pilot abstracts.
Implements main/provenance/prespecified_WP2_agreement.txt. Public abstracts only; counts and agreement statistics only.

Reference : pilot/lit/batches/ann_b1..b8.jsonl, loaded and derived by the pilot's frozen analyze_pilot.py (load / derive,
            imported read-only; its own format repairs apply). Batch 9 (second coder) is not used.
Test      : main/runs/pilot300_q38_v1/a<index>.json, final lines. Mapped to v0 codes before derive():
              evidence interaction_reported, interaction_methods_only -> interaction_test
              modifier clinical_stage -> other          (so 'six-family' and 'testable' are defined exactly as in the pilot)
            Out-of-list codes after the client's single retry get the pilot's repair rules (form -> U-vague,
            exposure / outcome -> other, modifier -> other), logged. An abstract without a result file counts as no claim
            (logged).
Primary   : abstract-level 'any testable (ext) claim', Cohen kappa over the 300 abstracts. Gate: kappa >= 0.80.
CIs       : percentile bootstrap over abstracts (2,000 resamples, seed 20261121); Clopper-Pearson for proportions.
usage: agree_pilot.py [--run pilot300_q38_v1] [--out main/results/WP2_agreement.txt]"""
import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
PILOT = MAIN.parent / "pilot"
sys.path.insert(0, str(PILOT / "scripts"))
import analyze_pilot as ap  # noqa: E402  (frozen pilot analysis, read-only import; main() is not called)

SEED, B, GATE = 20261121, 2000, 0.80
EVMAP = {"interaction_reported": "interaction_test", "interaction_methods_only": "interaction_test"}
LOG = []


def qwen_claims(run, valid_a):
    rows, missing, status = [], [], Counter()
    for a in sorted(valid_a):
        f = MAIN / "runs" / run / f"a{a:05d}.json"
        if not f.exists():
            missing.append(a)
            continue
        r = json.load(open(f))
        fin = r["final"]
        status["valid_first_try" if fin["valid"] and not fin["retried"] else
               "valid_after_retry" if fin["valid"] else "invalid_after_retry"] += 1
        for o in fin["lines"]:
            if not isinstance(o, dict) or "no_claim" in o:
                if isinstance(o, dict) and str(o.get("no_claim", "")).strip().lower().startswith("non-human"):
                    status["no_claim_non_human"] += 1
                continue
            c = copy.deepcopy(o)
            c["a"] = a
            c["v1_evidence"], c["v1_modifier"] = c.get("evidence"), c.get("modifier")
            c["evidence"] = EVMAP.get(c.get("evidence"), c.get("evidence"))
            if c.get("modifier") == "clinical_stage":
                c["modifier"] = "other"
            if c.get("form") not in ap.FORMS:
                LOG.append(f"qwen a={a}: form '{c.get('form')}' -> U-vague")
                c["form"] = "U-vague"
            for k in ("exposure", "outcome"):
                if c.get(k) not in ap.QCODES:
                    LOG.append(f"qwen a={a}: {k} '{c.get(k)}' -> other")
                    c[k] = "other"
            if c.get("modifier") not in ap.SIX + ["other"]:
                LOG.append(f"qwen a={a}: modifier '{c.get('modifier')}' -> other")
                c["modifier"] = "other"
            rows.append(ap.derive(c))
    if missing:
        LOG.append(f"qwen: abstracts with no result file (counted as no claim): {missing}")
    return rows, status, missing


def per_abstract(claims, A):
    d = {a: dict(mod=0, six=0, test=0) for a in A}
    for c in claims:
        d[c["a"]]["mod"] += c["modification"]
        d[c["a"]]["six"] += c["six"]
        d[c["a"]]["test"] += c["testable_ext"]
    return d


def kap_ci(x, y, rng):
    x, y = np.asarray(x), np.asarray(y)
    k = ap.kappa(x, y)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        bs.append(ap.kappa(x[i], y[i]))
    bs = np.array([v for v in bs if np.isfinite(v)])
    return k, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot300_q38_v1")
    p.add_argument("--out", default=str(MAIN / "results/WP2_agreement.txt"))
    a = p.parse_args()
    smp = json.load(open(PILOT / "lit/sample_P4.json"))
    cell = {it["a"]: it["cell"] for it in smp["items"]}
    A = sorted(cell)
    ref = ap.load(range(1, 9), set(cell))
    LOG.extend(f"pilot (frozen load): {x}" for x in ap.REPAIRS)
    test, status, missing = qwen_claims(a.run, set(cell))
    R, Q = per_abstract(ref, A), per_abstract(test, A)
    rng = np.random.default_rng(SEED)
    L = [f"P4 WP2 AGREEMENT: Qwen3.8-27B (guideline v1, run {a.run}) vs pilot Claude annotation (guideline v0, b1-b8)",
         "Prespecification: main/provenance/prespecified_WP2_agreement.txt. Both are MODEL annotations; neither is human.",
         f"Abstracts: {len(A)} ({dict(Counter(cell.values()))}); Qwen result files missing: {len(missing)}; "
         f"Qwen validity: {dict(status)}", ""]

    def block(name, key, subset=None):
        aa = [x for x in A if subset is None or cell[x] in subset]
        x = [int(R[i][key] > 0) for i in aa]
        y = [int(Q[i][key] > 0) for i in aa]
        k, lo, hi = kap_ci(x, y, rng)
        tab = Counter(zip(x, y))
        L.append(f"  {name}: kappa {k:.3f} [{lo:.3f}, {hi:.3f}]; raw agreement {np.mean(np.array(x) == np.array(y)):.3f}; "
                 f"n {len(aa)}; pilot yes {sum(x)}, Qwen yes {sum(y)}; table (pilot, Qwen): "
                 f"yes/yes {tab[(1, 1)]}, yes/no {tab[(1, 0)]}, no/yes {tab[(0, 1)]}, no/no {tab[(0, 0)]}")
        return k

    L.append("1. PRIMARY (gate): abstract-level 'any testable (ext) claim', all 300 abstracts")
    k = block("any testable (ext) claim", "test")
    verdict = "PASS" if k >= GATE else "FAIL"
    L.append(f"  GATE kappa >= {GATE:.2f}: {verdict}")
    L.append("")
    L.append("2. SECONDARY (no gate)")
    block("any modification claim (M-sub / M-cont / M-null), all 300", "mod")
    block("any six-family modification claim, all 300", "six")
    block("any testable (ext) claim, S1-P only", "test", {"S1-P"})
    block("any modification claim, S1-P only", "mod", {"S1-P"})
    nr = sum(c["testable_ext"] for c in ref)
    nq = sum(c["testable_ext"] for c in test)
    L.append(f"  testable (ext) claim lines: pilot {nr}, Qwen {nq}; modification claim lines: pilot "
             f"{sum(c['modification'] for c in ref)}, Qwen {sum(c['modification'] for c in test)}; all claim lines: "
             f"pilot {len(ref)}, Qwen {len(test)}")
    one_r = {x: [c for c in ref if c["a"] == x and c["six"]] for x in A}
    one_q = {x: [c for c in test if c["a"] == x and c["six"]] for x in A}
    both = [x for x in A if len(one_r[x]) == 1 and len(one_q[x]) == 1]
    L.append(f"  abstracts where both found exactly one six-family claim: n = {len(both)}")
    for f in ("modifier", "form", "evidence", "exposure", "outcome"):
        s = sum(one_r[x][0].get(f) == one_q[x][0].get(f) for x in both)
        lo, hi = ap.cp(s, len(both))
        L.append(f"     same {f:9s} {s}/{len(both)} = {s / max(len(both), 1):.2f} [{lo:.2f}, {hi:.2f}]")
    L.append("")
    L.append("3. v1-only fields (Qwen, six-family modification claims; descriptive, all 300 abstracts)")
    six = [c for c in test if c["six"]]
    L.append(f"  n = {len(six)}")
    L.append(f"  evidence (v1 codes): {dict(Counter(c['v1_evidence'] for c in six))}")
    dirs = Counter("worse in <group>" if str(c.get("xy_direction", "")).startswith("worse in") else c.get("xy_direction")
                   for c in six)
    L.append(f"  xy_direction: {dict(dirs)}")
    L.append(f"  main_effect: {dict(Counter(c.get('main_effect') for c in six))}")
    L.append(f"  effect_reported: {dict(Counter(c.get('effect_reported') for c in six))}")
    kn = sum(isinstance(c.get("n_total"), int) for c in six)
    lo, hi = ap.cp(kn, len(six))
    L.append(f"  n_total stated: {kn}/{len(six)} = {kn / max(len(six), 1):.2f} [{lo:.2f}, {hi:.2f}]")
    allmod = [c for c in test if c["modification"]]
    L.append(f"  modification claims with modifier clinical_stage (v1 only; counted as 'other' above): "
             f"{sum(c['v1_modifier'] == 'clinical_stage' for c in allmod)} of {len(allmod)}")
    L.append("")
    L.append(f"4. Repairs and mapping log: {len(LOG)} entries")
    L += ["  " + x for x in LOG]
    out = Path(a.out)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
