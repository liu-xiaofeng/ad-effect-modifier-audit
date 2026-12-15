#!/usr/bin/env python3
"""Plan NM (provenance/posthoc_NM_newer_model_20261209.txt): agreement of an added annotator with the human reference.

The statistics of scripts/safeguard_select.py, computed by IMPORTING its functions (compile_into, indicators, kap_ci,
lines_of) and the same units: the 60 human-round abstracts, the 20 fresh ones, abstracts with an unresolved or missing
consensus left out. Cohen's kappa for 'any testable claim' and 'any modification claim' against the adjudicated
consensus (strict frozen compile into a private folder), percentile bootstrap over abstracts (2,000 resamples, seed
20261121), and the claim-level agreement of modifier / form / evidence on matched lines. Descriptive only: the
safeguard decision was fixed on 2026-11-21 and is not recomputed.
Code check: the script first recomputes the Qwen3.8 run (full_q38_v1.1_r2) and must reproduce every kappa and CI that
results/safeguard_selection.txt reports for it (three decimals); otherwise it stops.
Public abstracts only; prints agreement statistics only.
usage: nm_kappa.py <run> [<run> ...]   (e.g. full_q4_v1.1_r2)"""
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import safeguard_select as SS  # noqa: E402

OUT = MAIN / "results/posthoc/NM"
CHECK_RUN = "full_q38_v1.1_r2"


def units():
    key = json.load(open(MAIN / "forms/human_round_v1/_KEY_human_round_v1.json"))["items"]
    status = json.load(open(MAIN / "forms/consensus/consensus_status.json"))["status"]
    excl = sorted(h for h, s in status.items() if s in ("unresolved", "missing"))
    u = [(d["h"], d["corpus_a"], d["source"] == "fresh_S1-P") for d in sorted(key, key=lambda d: d["h"]) if d["h"] not in excl]
    return [x[1] for x in u], [x[1] for x in u if x[2]], excl


def stats(run, ind_cons, A, fresh, claims_dir):
    ind = SS.indicators(SS.compile_into(run, claims_dir), A)
    r = {}
    for lab, sub in (("all", A), ("fresh", fresh)):
        for j, name in ((0, "testable"), (1, "modification")):
            x = [ind_cons[j][q] for q in sub]
            y = [ind[j][q] for q in sub]
            r[f"{name}_{lab}"] = (*SS.kap_ci(x, y), len(sub), sum(x), sum(y))
    agree, n = {f: 0 for f in ("modifier", "form", "evidence")}, 0
    for q in A:
        lc, lk = SS.lines_of("human_consensus", q), SS.lines_of(run, q)
        pairs, _, _ = SS.BA.match(lc, lk)
        for i, j in pairs:
            n += 1
            for f in agree:
                agree[f] += SS.BA.norm(lc[i].get(f)) == SS.BA.norm(lk[j].get(f))
    r["claim_level"] = (n, agree)
    return r


def stored_qwen():
    """kappa and CI of the Qwen3.8 run as printed in results/safeguard_selection.txt (sections 1 and 2)."""
    txt = (MAIN / "results/safeguard_selection.txt").read_text().splitlines()
    num = r"(-?\d+\.\d+|nan)"
    got, sec = {}, None
    for ln in txt:
        if ln.startswith("1. PRIMARY"):
            sec = "testable"
        elif ln.startswith("2. 'any modification claim'"):
            sec = "modification"
        elif ln.startswith("3. "):
            sec = None
        m = re.match(r"\s+qwen\s+(?:\S+\s+)?(all|fresh)\s+kappa " + num + r" \[" + num + ", " + num + r"\]", ln)
        if m and sec:
            got[f"{sec}_{m.group(1)}"] = tuple(m.group(i) for i in (2, 3, 4))
    assert len(got) == 4, got
    return got


def fmt(v):
    return "nan" if v != v else f"{v:.3f}"


def main(runs):
    A, fresh, excl = units()
    claims_dir = OUT / "claims"
    claims_dir.mkdir(parents=True, exist_ok=True)
    ind_cons = SS.indicators(SS.compile_into("human_consensus", claims_dir), A)
    chk = stats(CHECK_RUN, ind_cons, A, fresh, claims_dir)
    want = stored_qwen()
    bad = [k for k, v in want.items() if tuple(fmt(x) for x in chk[k][:3]) != v]
    if bad:
        raise SystemExit(f"CODE CHECK FAILED: {CHECK_RUN} does not reproduce results/safeguard_selection.txt for {bad}")
    L = [f"PLAN NM: agreement with the adjudicated human consensus (functions of scripts/safeguard_select.py, sha256 "
         f"{SS.sha(MAIN / 'scripts/safeguard_select.py')[:16]}; this script {SS.sha(Path(__file__))[:16]}).",
         f"Abstracts: {len(A)} of 60 (fresh {len(fresh)}); left out: {len(excl)} {excl}. "
         f"Code check: {CHECK_RUN} reproduces the stored kappa and CIs (4 of 4).", ""]
    for run in [CHECK_RUN] + list(runs):
        r = chk if run == CHECK_RUN else stats(run, ind_cons, A, fresh, claims_dir)
        L.append(f"{run}{'  (code check)' if run == CHECK_RUN else ''}")
        for name in ("testable", "modification"):
            for lab in ("all", "fresh"):
                k, lo, hi, n, sx, sy = r[f"{name}_{lab}"]
                L.append(f"  any {name} claim  {lab:5s} kappa {fmt(k)} [{fmt(lo)}, {fmt(hi)}]  n {n}; consensus yes {sx}, "
                         f"annotator yes {sy}")
        n, ag = r["claim_level"]
        L.append(f"  matched lines {n}: " + "; ".join(f"{f} {v}/{n}" for f, v in ag.items()))
        L.append("")
    (OUT / "nm_kappa.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
