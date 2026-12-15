#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan HR2 step 6 (provenance/posthoc_HR2_second_reference_20261211.txt).
Agreement of every annotation with the second human reference (60 abstracts K01-K60 coded by F.Z. and X.Y., adjudicated
consensus runs/human2_consensus), with the functions of scripts/safeguard_select.py as used by
scripts/posthoc/nm_kappa.py (compile_into, indicators, kap_ci, lines_of; build_adjudication match / norm; strict frozen
compile into a private folder). Imported unchanged.
  H1 (primary). Cohen's kappa for 'any testable claim' and 'any modification claim', each annotation against the
     consensus, with design weights (stratum size / stratum sample size: T 268/30, R 1969/30) and a 95% CI from a
     percentile bootstrap over abstracts within strata (2,000 resamples, seed 20261121); the unweighted kappa on the 60
     abstracts beside it (safeguard_select.kap_ci, as for the first reference). The weighted kappa is Cohen's kappa
     with weighted proportions; with equal weights it equals analyze_pilot.kappa (checked here on every pair).
  H2. Claim-level agreement of modifier, form and evidence on lines matched to the consensus (as nm_kappa.py).
  H3. F.Z. against X.Y. before adjudication: kappa for the two indicators (weighted and unweighted); abstracts that went
     to adjudication (forms/human_round_v2_internal/build_log_adjudication.txt).
  H4. Kappa against the first reference (scripts/posthoc/nm_kappa.py, units() and stats() imported unchanged; code
     check: Qwen3.8 reproduces results/safeguard_selection.txt) and against this one, side by side.
An annotator abstract that is invalid or missing counts as no claim (as for the first reference); their number among the
60 is reported. Public abstracts only; agreement statistics only.
usage: hr2_kappa.py"""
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

OUT = MAIN / "results/posthoc/HR2"
CONS = "human2_consensus"
ANN = (("Ensemble (main text)", "ensemble_v1"), ("Qwen3.8 (prespecified)", "full_q38_v1.1_r2"),
       ("Claude Opus 5.5", "full_claude_relay_v1.1_r2"), ("Gemma 4", "full_gemma4_v1.1_r2"),
       ("Qwen4 (plan NM)", "full_q4_v1.1_r2"), ("Gemini 4 (plan NF)", "full_gem4_v1.1_r2"),
       ("GPT 6 (plan NF)", "full_gpt6_codex_v1.1_r2"))


def wkappa(x, y, w):
    x, y, w = np.asarray(x), np.asarray(y), np.asarray(w, float)
    w = w / w.sum()
    po = float(np.sum(w * (x == y)))
    pe = sum(float(np.sum(w * (x == c))) * float(np.sum(w * (y == c))) for c in set(x.tolist()) | set(y.tolist()))
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def wkap_ci(x, y, w, strata):
    x, y, w, strata = map(np.asarray, (x, y, w, strata))
    k = wkappa(x, y, w)
    rng = np.random.default_rng(SS.SEED)
    idx = {s: np.flatnonzero(strata == s) for s in sorted(set(strata.tolist()))}
    bs = []
    for _ in range(SS.B):
        i = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx.values()])
        bs.append(wkappa(x[i], y[i], w[i]))
    bs = np.array([v for v in bs if np.isfinite(v)])
    lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if len(bs) else (float("nan"), float("nan"))
    return float(k), float(lo), float(hi), len(bs)


def claim_level(cons_run, run, A):
    agree, n = {f: 0 for f in ("modifier", "form", "evidence")}, 0
    for q in A:
        lc, lk = SS.lines_of(cons_run, q), SS.lines_of(run, q)
        pairs, _, _ = SS.BA.match(lc, lk)
        for i, j in pairs:
            n += 1
            for f in agree:
                agree[f] += SS.BA.norm(lc[i].get(f)) == SS.BA.norm(lk[j].get(f))
    return n, agree


def invalid_among(run, A):
    bad = 0
    for q in A:
        f = MAIN / "runs" / run / f"a{q:05d}.json"
        bad += (not f.exists()) or (not json.load(open(f))["final"].get("valid"))
    return bad


def fmt(v):
    return "nan" if v != v else f"{v:.3f}"


def main():
    key = json.load(open(MAIN / "forms/human_round_v2_internal/_KEY_human_round_v2.json"))
    frame = key["frame"]
    items = sorted(key["items"], key=lambda d: d["k"])
    status = json.load(open(MAIN / "forms/consensus_v2/consensus_status.json"))["status"]
    excl = sorted(k for k, s in status.items() if s in ("unresolved", "missing"))
    items = [d for d in items if d["k"] not in excl]
    A = [d["corpus_a"] for d in items]
    S = [d["stratum"] for d in items]
    nS = {s: S.count(s) for s in ("T", "R")}
    W = [frame[s] / nS[s] for s in S]
    cdir = OUT / "claims"
    cdir.mkdir(parents=True, exist_ok=True)
    ic = SS.indicators(SS.compile_into(CONS, cdir), A)
    J = dict(n=len(A), excluded=excl, strata=nS, frame=frame, H1={}, H2={}, H3={}, H4={})
    checks = 0

    def both(x, y):
        nonlocal checks
        assert abs(wkappa(x, y, [1.0] * len(x)) - SS.AP.kappa(np.asarray(x), np.asarray(y))) < 1e-12 or \
            (np.isnan(wkappa(x, y, [1.0] * len(x))) and np.isnan(SS.AP.kappa(np.asarray(x), np.asarray(y))))
        checks += 1
        kw, lw, hw, nb = wkap_ci(x, y, W, S)
        ku, lu, hu = SS.kap_ci(x, y)
        byS = {s: (sum(a for a, t in zip(x, S) if t == s), sum(b for b, t in zip(y, S) if t == s)) for s in ("T", "R")}
        return dict(weighted=[kw, lw, hw], boot_finite=nb, unweighted=[ku, lu, hu], ref_yes=sum(x), ann_yes=sum(y), by_stratum=byS)

    for lab, run in ANN:
        ia = SS.indicators(SS.compile_into(run, cdir), A)
        J["H1"][lab] = {name: both([ic[j][q] for q in A], [ia[j][q] for q in A])
                        for j, name in ((0, "testable"), (1, "modification"))}
        J["H1"][lab]["invalid_among_60"] = invalid_among(run, A)
        J["H2"][lab] = claim_level(CONS, run, A)
    fz, xy = (SS.indicators(SS.compile_into(r, cdir), A) for r in ("human2_FZ", "human2_XY"))
    J["H3"] = {name: both([fz[j][q] for q in A], [xy[j][q] for q in A]) for j, name in ((0, "testable"), (1, "modification"))}
    J["H3"]["adjudication"] = json.load(open(MAIN / "forms/human_round_v2_internal/build_log_adjudication.txt"))
    J["H3"]["consensus_status"] = json.load(open(MAIN / "forms/consensus_v2/consensus_status.json"))["counts"]
    # H4: the first reference, recomputed with nm_kappa.py (code check on Qwen3.8 first)
    A1, fresh1, excl1 = NM.units()
    c1dir = OUT / "claims_ref1"
    c1dir.mkdir(parents=True, exist_ok=True)
    ic1 = SS.indicators(SS.compile_into("human_consensus", c1dir), A1)
    want = NM.stored_qwen()
    for lab, run in ANN:
        r = NM.stats(run, ic1, A1, fresh1, c1dir)
        if run == NM.CHECK_RUN:
            bad = [k for k, v in want.items() if tuple(fmt(x) for x in r[k][:3]) != v]
            if bad:
                raise SystemExit(f"CODE CHECK FAILED for {bad}")
        J["H4"][lab] = {"ref1_testable": list(r["testable_all"][:3]), "ref1_modification": list(r["modification_all"][:3]),
                        "ref1_n": r["testable_all"][3], "ref1_yes_testable": r["testable_all"][4],
                        "ref2_testable_w": J["H1"][lab]["testable"]["weighted"], "ref2_modification_w": J["H1"][lab]["modification"]["weighted"]}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(J, open(OUT / "hr2.json", "w"), indent=1)
    k3 = lambda v: f"{fmt(v[0])} [{fmt(v[1])}, {fmt(v[2])}]"  # noqa: E731
    L = [f"POST HOC HR2 - agreement with the second human reference (F.Z. + X.Y., adjudicated): {len(A)} abstracts "
         f"(T {nS['T']} of {frame['T']}, R {nS['R']} of {frame['R']}); left out {excl}. Design weights T {frame['T'] / nS['T']:.2f}, "
         f"R {frame['R'] / nS['R']:.2f}. Functions of safeguard_select.py (sha256 {SS.sha(MAIN / 'scripts/safeguard_select.py')[:16]}); "
         f"this script {SS.sha(Path(__file__))[:16]}. Weighted = unweighted with equal weights: checked on {checks} pairs.", "",
         "H1 (primary): kappa against the consensus; weighted [stratified bootstrap CI]; unweighted on 60 [bootstrap CI]"]
    for lab, _ in ANN:
        d = J["H1"][lab]
        L.append(f"  {lab}  (invalid or missing among the 60: {d['invalid_among_60']})")
        for name in ("testable", "modification"):
            e = d[name]
            L.append(f"    any {name:12s} weighted {k3(e['weighted'])}  unweighted {k3(e['unweighted'])}  "
                     f"reference yes {e['ref_yes']} (T {e['by_stratum']['T'][0]}, R {e['by_stratum']['R'][0]}), "
                     f"annotation yes {e['ann_yes']} (T {e['by_stratum']['T'][1]}, R {e['by_stratum']['R'][1]})")
    L += ["", "H2: matched lines (modifier / form / evidence agree)"]
    for lab, _ in ANN:
        n, ag = J["H2"][lab]
        L.append(f"  {lab:24s} matched {n}: " + "; ".join(f"{f} {v}/{n}" for f, v in ag.items()))
    L += ["", "H3: F.Z. vs X.Y. before adjudication"]
    for name in ("testable", "modification"):
        e = J["H3"][name]
        L.append(f"  any {name:12s} weighted {k3(e['weighted'])}  unweighted {k3(e['unweighted'])}  F.Z. yes {e['ref_yes']}, X.Y. yes {e['ann_yes']}")
    ad = J["H3"]["adjudication"]
    L.append(f"  abstracts to adjudication {ad['disagree']} of {ad['abstracts']} (by kind {ad['abstracts_by_kind']}); "
             f"consensus {J['H3']['consensus_status']}")
    L += ["", f"H4: first reference (S.L. + Y.G., {len(A1)} abstracts, unweighted) vs second reference (weighted)"]
    for lab, _ in ANN:
        d = J["H4"][lab]
        L.append(f"  {lab:24s} testable: ref1 {k3(d['ref1_testable'])}  ref2 {k3(d['ref2_testable_w'])} | "
                 f"modification: ref1 {k3(d['ref1_modification'])}  ref2 {k3(d['ref2_modification_w'])}")
    (OUT / "hr2.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
