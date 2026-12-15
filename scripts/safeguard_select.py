#!/usr/bin/env python3
"""Safeguard selection of the PRODUCTION annotator (addendum_WP2_annotator.txt section 7; addendum_A2_safeguard.txt).
Written before the adjudicated consensus exists. Public abstracts only; counts and agreement statistics only.

Units: the 60 human-round abstracts (H01-H60 -> corpus index via the human-round key; 'fresh' = the 20 abstracts not
in the pilot sample). Abstracts whose consensus is UNRESOLVED or MISSING (forms/consensus/consensus_status.json) are
left out of every statistic; their number is reported. With none, n = 60.
Frozen strict compile: the consensus run and the three r2 runs are compiled HERE with scripts/compile_corpus.py and the
strict grammar (its default), into one private folder (--claims-dir), so that all four use the same compiler; the
sha256 of compile_corpus.py, engine/p4_core.py and the grammar files are written to the output.
Abstract-level indicators: 'any testable claim' = >= 1 compiled claim line with testable true; 'any modification claim'
= >= 1 claim line with form M-sub / M-cont / M-null. An annotator abstract that is invalid or missing counts as no claim.
Primary: Cohen kappa (pilot analyze_pilot.kappa) on 'any testable claim', each annotator vs the consensus.
95% CI: percentile bootstrap over abstracts, 2,000 resamples, seed 20261121 (a fresh generator per statistic).
Also: kappa on the 20 fresh abstracts; kappa for 'any modification claim' (all, fresh); claim-level agreement of
modifier / form / evidence on lines matched to the consensus (build_adjudication.match: same ref or claim-text
similarity >= 0.6; build_adjudication.norm), with Clopper-Pearson CIs.
DECISION RULE (section 7, applied to the primary point estimates):
  best local = the local model (Qwen r2, Gemma r2) with the higher kappa; a tie goes to Qwen (reproducibility);
  an undefined (NaN) kappa never wins.
  switch to the best local model if  relay kappa < 0.60  or  (best local kappa - relay kappa) > 0.10  or relay kappa is
  undefined; otherwise production stays with relay r2. Comparisons use values rounded to 10 decimals.
Output: --out (default main/results/safeguard_selection.txt), the decision line first.
usage: safeguard_select.py [--consensus-run human_consensus] [--relay R] [--qwen Q] [--gemma G] [--status F]
                           [--claims-dir D] [--out F]"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN.parent / "pilot/scripts"))
import analyze_pilot as AP  # noqa: E402  (kappa, cp: the same definitions as every earlier P4 kappa)
import build_adjudication as BA  # noqa: E402  (match, norm: the same matching as the adjudication pack)

SEED, B = 20261121, 2000
ENV = Path("/path/to/envs")
MOD_FORMS = {"M-sub", "M-cont", "M-null"}
FLOOR, MARGIN = 0.60, 0.10


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def decide(k_relay, k_qwen, k_gemma):
    """Section 7 rule. Returns (production, reason, best_local)."""
    def val(k):
        return -math.inf if k is None or (isinstance(k, float) and math.isnan(k)) else round(k, 10)
    best = "qwen" if val(k_qwen) >= val(k_gemma) else "gemma"           # tie -> Qwen
    kb = val(k_qwen if best == "qwen" else k_gemma)
    kr = val(k_relay)
    if kr == -math.inf:
        return best, "relay kappa undefined", best
    if kr < FLOOR:
        return best, f"relay kappa {k_relay:.3f} < {FLOOR:.2f}", best
    if round(kb - kr, 10) > MARGIN:
        return best, f"relay kappa {k_relay:.3f} is {kb - kr:.3f} below the best local model ({best}, {kb:.3f}) (> {MARGIN:.2f})", best
    return "relay", (f"relay kappa {k_relay:.3f} >= {FLOOR:.2f} and not more than {MARGIN:.2f} below the best local model "
                     f"({best}, {kb:.3f})"), best


def compile_into(run, claims_dir):
    out = Path(claims_dir) / run
    r = subprocess.run([str(ENV / "ana/bin/python"), "-B", str(MAIN / "scripts/compile_corpus.py"), run, "--out", str(out)],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"compile_corpus failed for {run}: {r.stderr[-400:]}")
    s = json.load(open(out / "summary.json"))
    assert s.get("grammar_file") == "concept_columns_P4.json", f"{run}: not the strict grammar"
    return out


def indicators(claims_dir, A):
    test = {a: 0 for a in A}
    mod = {a: 0 for a in A}
    for x in open(Path(claims_dir) / "claims.jsonl"):
        c = json.loads(x)
        if c["a"] in test:
            test[c["a"]] |= int(bool(c.get("testable")))
            mod[c["a"]] |= int(c.get("form") in MOD_FORMS)
    return test, mod


def kap_ci(x, y):
    x, y = np.asarray(x), np.asarray(y)
    k = AP.kappa(x, y)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        bs.append(AP.kappa(x[i], y[i]))
    bs = np.array([v for v in bs if np.isfinite(v)])
    lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if len(bs) else (float("nan"), float("nan"))
    return float(k), float(lo), float(hi)


def lines_of(run, a):
    f = MAIN / "runs" / run / f"a{a:05d}.json"
    if not f.exists():
        return []
    d = json.load(open(f))
    if not d["final"].get("valid"):
        return []
    return [o for o in d["final"]["lines"] if isinstance(o, dict) and "no_claim" not in o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--consensus-run", default="human_consensus")
    ap.add_argument("--relay", default="full_claude_relay_v1.1_r2")
    ap.add_argument("--qwen", default="full_q38_v1.1_r2")
    ap.add_argument("--gemma", default="full_gemma4_v1.1_r2")
    ap.add_argument("--status", default=str(MAIN / "forms/consensus/consensus_status.json"))
    ap.add_argument("--claims-dir", default=str(MAIN / "results/safeguard_claims"))
    ap.add_argument("--out", default=str(MAIN / "results/safeguard_selection.txt"))
    a = ap.parse_args()
    key = json.load(open(MAIN / "forms/human_round_v1/_KEY_human_round_v1.json"))["items"]
    status = json.load(open(a.status))["status"]
    excl = sorted(h for h, s in status.items() if s in ("unresolved", "missing"))
    units = [(d["h"], d["corpus_a"], d["source"] == "fresh_S1-P") for d in sorted(key, key=lambda d: d["h"]) if d["h"] not in excl]
    A = [u[1] for u in units]
    fresh = [u[1] for u in units if u[2]]
    runs = {"consensus": a.consensus_run, "relay": a.relay, "qwen": a.qwen, "gemma": a.gemma}
    cdirs = {k: compile_into(r, a.claims_dir) for k, r in runs.items()}
    ind = {k: indicators(d, A) for k, d in cdirs.items()}
    res, L = {}, []
    for k in ("relay", "qwen", "gemma"):
        r = {}
        for lab, sub in (("all", A), ("fresh", fresh)):
            for j, name in ((0, "testable"), (1, "modification")):
                x = [ind["consensus"][j][q] for q in sub]
                y = [ind[k][j][q] for q in sub]
                r[f"{name}_{lab}"] = (*kap_ci(x, y), len(sub), sum(x), sum(y))
        agree, n = {f: 0 for f in ("modifier", "form", "evidence")}, 0
        for q in A:
            lc, lk = lines_of(a.consensus_run, q), lines_of(runs[k], q)
            pairs, _, _ = BA.match(lc, lk)
            for i, j in pairs:
                n += 1
                for f in agree:
                    agree[f] += BA.norm(lc[i].get(f)) == BA.norm(lk[j].get(f))
        r["claim_level"] = (n, agree)
        res[k] = r
    prod, why, best = decide(res["relay"]["testable_all"][0], res["qwen"]["testable_all"][0], res["gemma"]["testable_all"][0])
    prod_run = runs[prod]
    L.append(f"DECISION: production annotation = {prod_run} ({'relay unchanged' if prod == 'relay' else 'SWITCH from relay to ' + prod}); "
             f"rule: {why}.")
    L.append("Safeguard of addendum_WP2_annotator.txt section 7, implemented by scripts/safeguard_select.py "
             "(addendum_A2_safeguard.txt). Reference = adjudicated human consensus (run " + a.consensus_run + ").")
    L.append(f"Abstracts: {len(A)} of 60 (fresh {len(fresh)}); left out as unresolved / missing: {len(excl)} {excl}")
    L.append("")
    L.append("1. PRIMARY: kappa, abstract-level 'any testable claim' (strict frozen compile), vs consensus, "
             "95% bootstrap CI (2,000, seed 20261121)")
    for k in ("relay", "qwen", "gemma"):
        for lab in ("all", "fresh"):
            kk, lo, hi, n, sx, sy = res[k][f"testable_{lab}"]
            L.append(f"  {k:6s} {runs[k]:28s} {lab:5s} kappa {kk:.3f} [{lo:.3f}, {hi:.3f}]  n {n}; consensus yes {sx}, annotator yes {sy}")
    L.append("")
    L.append("2. 'any modification claim' kappa (M-sub / M-cont / M-null)")
    for k in ("relay", "qwen", "gemma"):
        for lab in ("all", "fresh"):
            kk, lo, hi, n, sx, sy = res[k][f"modification_{lab}"]
            L.append(f"  {k:6s} {lab:5s} kappa {kk:.3f} [{lo:.3f}, {hi:.3f}]  n {n}; consensus yes {sx}, annotator yes {sy}")
    L.append("")
    L.append("3. Claim-level agreement on lines matched to the consensus (same ref or claim-text similarity >= 0.6)")
    for k in ("relay", "qwen", "gemma"):
        n, ag = res[k]["claim_level"]
        L.append(f"  {k:6s} matched lines {n}: " + "; ".join(
            f"{f} {v}/{n} [{AP.cp(v, n)[0]:.2f}, {AP.cp(v, n)[1]:.2f}]" for f, v in ag.items()))
    L.append("")
    L.append(f"4. Rule inputs: relay {res['relay']['testable_all'][0]:.4f}; qwen {res['qwen']['testable_all'][0]:.4f}; "
             f"gemma {res['gemma']['testable_all'][0]:.4f}; best local = {best} (tie -> qwen); floor {FLOOR}; margin {MARGIN}.")
    L.append("5. Provenance (sha256): " + "; ".join(f"{p} {sha(MAIN / p)[:16]}" for p in (
        "scripts/safeguard_select.py", "scripts/compile_corpus.py", "engine/p4_core.py", "grammar/concept_columns_P4.json",
        "grammar/polarity_P4.json", "grammar/availability_P4_main.json")))
    L.append("   claims.jsonl: " + "; ".join(f"{k} {sha(cdirs[k] / 'claims.jsonl')[:16]}" for k in cdirs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
