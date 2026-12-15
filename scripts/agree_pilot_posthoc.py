#!/usr/bin/env python3
"""P4 main, WP2: POST HOC diagnostic of the agreement check (written after main/results/WP2_agreement.txt existed;
the prespecified gate result is not changed by anything here). Counts only.
For each abstract where the two annotators disagree on 'any testable (ext) claim', classify the first reason in this
order:
  qwen_non_human        Qwen coded the whole abstract as non-human (v1 exclusion), the pilot did not
  no_mod_one_side       one side has no modification claim at all
  modifier_family       both have modification claims, but only one side has a six-family one (e.g. clinical_stage)
  six_but_not_testable  both have six-family claims, but only one side has a testable one (X / Y codes or cohorts)
Also: the same decomposition for 'any modification claim'.
usage: agree_pilot_posthoc.py   -> main/results/WP2_agreement_posthoc.txt"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import agree_pilot as ag  # noqa: E402

ap = ag.ap


def main():
    smp = json.load(open(ag.PILOT / "lit/sample_P4.json"))
    cell = {it["a"]: it["cell"] for it in smp["items"]}
    A = sorted(cell)
    ref = ap.load(range(1, 9), set(cell))
    test, _, _ = ag.qwen_claims("pilot300_q38_v1", set(cell))
    nh = set()
    for a in A:
        r = json.load(open(MAIN / f"runs/pilot300_q38_v1/a{a:05d}.json"))
        if any(isinstance(o, dict) and str(o.get("no_claim", "")).lower().startswith("non-human") for o in r["final"]["lines"]):
            nh.add(a)
    R, Q = ag.per_abstract(ref, A), ag.per_abstract(test, A)
    L = ["P4 WP2 AGREEMENT - POST HOC DIAGNOSTIC (not prespecified; does not change the gate result)", ""]
    for key, lab in (("test", "any testable (ext) claim"), ("mod", "any modification claim")):
        why = Counter()
        for a in A:
            r, q = R[a][key] > 0, Q[a][key] > 0
            if r == q:
                continue
            side = "pilot_yes_qwen_no" if r else "pilot_no_qwen_yes"
            if a in nh and r:
                why[(side, "qwen_non_human")] += 1
            elif R[a]["mod"] == 0 or Q[a]["mod"] == 0:
                why[(side, "no_mod_one_side")] += 1
            elif (R[a]["six"] > 0) != (Q[a]["six"] > 0):
                why[(side, "modifier_family")] += 1
            else:
                why[(side, "six_but_not_testable")] += 1
        L.append(f"{lab}: discordant abstracts {sum(why.values())}")
        for (s, w), n in sorted(why.items()):
            L.append(f"  {s:18s} {w:22s} {n}")
        L.append("")
    L.append(f"Qwen 'non-human' abstracts: {len(nh)} (by cell {dict(Counter(cell[a] for a in nh))}); of these, the pilot "
             f"had >= 1 modification claim in {sum(R[a]['mod'] > 0 for a in nh)} and >= 1 testable claim in "
             f"{sum(R[a]['test'] > 0 for a in nh)}")
    (MAIN / "results/WP2_agreement_posthoc.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
