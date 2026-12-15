#!/usr/bin/env python3
"""Addendum A3.4, the two DESCRIPTIVE items. Written after the safeguard selection had run and before any unsealing.
This script does not change the safeguard decision.

(a) ensemble_v1 vs the adjudicated human consensus, on the same 60 abstracts and with the same statistics as
    safeguard_select.py. The helpers (compile_into, indicators, kap_ci, lines_of) are imported unchanged from it,
    and the compile uses the same strict grammar.
(b) relay r2 vs the Claude Code subagent annotation on the 869 disagreeing abstracts (ensemble/agree_disagree.json).
    Kappa on 'any testable claim' and on 'any modification claim', with a 95% bootstrap CI.
    Also the share of abstracts with an identical testable-key set. The key definition is the one in A3.2,
    taken from ensemble_split.py.
Prints counts and agreement statistics only.
usage: ensemble_descriptive.py [--out results/ensemble_descriptive.txt]"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import safeguard_select as SS  # noqa: E402
import analyze_pilot as AP  # noqa: E402  (already on the path through safeguard_select)
import build_adjudication as BA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", default="ensemble_v1")
    ap.add_argument("--relay", default="full_claude_relay_v1.1_r2")
    ap.add_argument("--consensus-run", default="human_consensus")
    ap.add_argument("--claims-dir", default=str(MAIN / "results/safeguard_claims"))
    ap.add_argument("--out", default=str(MAIN / "results/ensemble_descriptive.txt"))
    a = ap.parse_args()
    L = ["Addendum A3.4, descriptive items (no decision depends on these numbers).", ""]

    # (a) the 60 human-round abstracts
    key = json.load(open(MAIN / "forms/human_round_v1/_KEY_human_round_v1.json"))["items"]
    status = json.load(open(MAIN / "forms/consensus/consensus_status.json"))["status"]
    excl = sorted(h for h, s in status.items() if s in ("unresolved", "missing"))
    units = [(d["corpus_a"], d["source"] == "fresh_S1-P") for d in sorted(key, key=lambda d: d["h"]) if d["h"] not in excl]
    A = [u[0] for u in units]
    fresh = [u[0] for u in units if u[1]]
    dc = SS.compile_into(a.consensus_run, a.claims_dir)
    de = SS.compile_into(a.ensemble, a.claims_dir)
    ic, ie = SS.indicators(dc, A), SS.indicators(de, A)
    L.append(f"(a) {a.ensemble} vs adjudicated consensus ({a.consensus_run}); abstracts {len(A)} (fresh {len(fresh)}); "
             f"left out {len(excl)}")
    for j, name in ((0, "any testable claim"), (1, "any modification claim")):
        for lab, sub in (("all", A), ("fresh", fresh)):
            x = [ic[j][q] for q in sub]
            y = [ie[j][q] for q in sub]
            k, lo, hi = SS.kap_ci(x, y)
            L.append(f"  {name:24s} {lab:5s} kappa {k:.3f} [{lo:.3f}, {hi:.3f}]  n {len(sub)}; consensus yes {sum(x)}, "
                     f"ensemble yes {sum(y)}")
    agree, n = {f: 0 for f in ("modifier", "form", "evidence")}, 0
    for q in A:
        lc, lk = SS.lines_of(a.consensus_run, q), SS.lines_of(a.ensemble, q)
        pairs, _, _ = BA.match(lc, lk)
        for i, j in pairs:
            n += 1
            for f in agree:
                agree[f] += BA.norm(lc[i].get(f)) == BA.norm(lk[j].get(f))
    L.append(f"  claim level, matched lines {n}: " + "; ".join(
        f"{f} {v}/{n} [{AP.cp(v, n)[0]:.2f}, {AP.cp(v, n)[1]:.2f}]" for f, v in agree.items()))
    srcs = {}
    for q in A:
        d = json.load(open(MAIN / "runs" / a.ensemble / f"a{q:05d}.json"))
        s = "agree_relay" if d.get("source") == "agree_relay" else "subagent"
        srcs[s] = srcs.get(s, 0) + 1
    L.append(f"  source of the ensemble annotation on these abstracts: {srcs}")
    L.append("")

    # (b) the 869 disagreeing abstracts
    ad = json.load(open(MAIN / "ensemble/agree_disagree.json"))
    D = sorted(int(x["a"]) for x in ad["disagree"])
    assert len(D) == 869 == len(set(D)), len(D)
    dr = SS.compile_into(a.relay, a.claims_dir)
    ir, ie2 = SS.indicators(dr, D), SS.indicators(de, D)
    L.append(f"(b) relay r2 vs Claude Code subagent (= {a.ensemble} on these abstracts); disagreeing abstracts {len(D)}")
    for j, name in ((0, "any testable claim"), (1, "any modification claim")):
        x = [ir[j][q] for q in D]
        y = [ie2[j][q] for q in D]
        k, lo, hi = SS.kap_ci(x, y)
        L.append(f"  {name:24s} kappa {k:.3f} [{lo:.3f}, {hi:.3f}]  n {len(D)}; relay yes {sum(x)}, subagent yes {sum(y)}")
    out = Path(a.out)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
