"""POST HOC NR-1a (provenance/posthoc_NR_nature_review_20261207.txt, sha256 5ab345a0..., approved by the author and hashed
on 2026-12-07 before any NR code existed). Planned after unsealing, in answer to a review that saw the primary results.
Claim-to-test fidelity with the population of the claim respected; existing claim-level results only (no new test).
  Set: the paired claims whose plan-MA consensus (Q9) is strict or related AND whose population item (Q7) is respected or
       no_limit AND whose exposure, outcome and modifier items (Q2-Q4) are same; confirmed source cohorts removed as in
       plan MA (functions of scripts/posthoc/ma_audit.py and scripts/analyze_main_A1.py imported unchanged).
  Statistics: replicated / detected counts and the paired difference (cluster bootstrap over papers, 2,000 resamples,
       seed 20261121) with e-BH (q = 0.10) re-run within each family (F-R2, F-ME) of the subset; r* from the existing
       P_i(r) of the subset claims, without the claims that lost a cohort (as plan MA).
  Also: the per-item audit table (agreement before consensus and consensus, ten items, by modifier family).
Operational choices not spelled out in the plan:
  - Plan MA settled Q9 and Q8 jointly; items Q1-Q7 and Q10 were kept per annotator (finalize_mapping_consensus.py). For
    them the plan-MA rule for unresolved disagreements is applied: the less faithful answer is recorded (orders below;
    a blank, allowed only after Q1 = no, ranks lowest; Q10 = the union of both annotators' reason codes). Q2-Q4 'same'
    and Q7 'respected' / 'no_limit' therefore require both annotators to give them.
  - The Qwen3.8 annotation enters through its claims shared with the ensemble by test key (PMID, compiled R2 and ME
    readings, source cohorts), as plan MA S1; a claim matching several audited tests takes the less faithful answer.
  - r* uses the replications and the depth t = m / (q R) of the e-BH run within the subset (P_i(r) are stored on a
    threshold grid and interpolated in log t, as analyze_main_A1.e1 does). For comparison the same set is also shown
    with the flags and the depth of plan MA (e-BH over all paired claims).
Aggregates only.
usage (PYTHONPATH=scratch/pylib_openpyxl):
  nr1_fidelity.py check                                   reproduces sealed plan-MA numbers; computes no NR quantity
  nr1_fidelity.py dev --label L --claims C --out DIR      full pipeline on a development (role D) rehearsal label
  nr1_fidelity.py run                                     single run on the confirmation results (refuses unless the
                                                          script's SHA-256 is in the NR-1a record)"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
sys.path.insert(0, str(MAIN / "scripts/posthoc"))
sys.path.insert(0, str(MAIN / "scripts/audit"))
import analyze_main_A1 as A  # noqa: E402
import ma_audit as MA  # noqa: E402
import agree_mapping as AG  # noqa: E402
from compile_corpus import cp  # noqa: E402

RECORD = MAIN / "provenance/posthoc_NR_record_20261207_NR1a.txt"
ANN = {"ens": ("confirm_ensemble_v1", "ensemble_v1"), "q38": ("confirm_q38_r2", "full_q38_v1.1_r2")}
ITEMS = ["Q1 claim", "Q2 exposure", "Q3 outcome", "Q4 modifier", "Q5 X-Y direction", "Q6 stronger in", "Q7 population",
         "Q8 own cohort in test", "Q9 OVERALL", "Q10 reasons"]
# less faithful first; '' (blank, only after Q1 = no) ranks lowest
_V = ["", "different", "close", "same"]
_D = ["", "reversed", "not_stated", "agrees"]
ORDER = {"Q1 claim": ["", "no", "yes"], "Q2 exposure": _V, "Q3 outcome": _V, "Q4 modifier": _V,
         "Q5 X-Y direction": _D, "Q6 stronger in": _D, "Q7 population": ["", "different", "broader", "respected", "no_limit"]}
FIT = ("Q2 exposure", "Q3 outcome", "Q4 modifier")
POP_OK = ("respected", "no_limit")
CAT_OK = ("strict", "related")


# ------------------------------------------------------------------------------------------------ audit ratings
def codes(s):
    return frozenset(x.strip() for x in (s or "").replace(",", ";").split(";") if x.strip())


def consensus_items(rec):
    """consensus answer per item: Q9 / Q8 from the plan-MA consensus, the other items by the less-faithful rule."""
    out = {}
    for it in ITEMS:
        if it == "Q9 OVERALL":
            out[it] = rec["Q9"]
        elif it == "Q8 own cohort in test":
            out[it] = rec["Q8"]
        elif it == "Q10 reasons":
            out[it] = ";".join(sorted(codes(rec["SL"][it]) | codes(rec["YB"][it])))
        else:
            a, b = rec["SL"][it], rec["YB"][it]
            assert a in ORDER[it] and b in ORDER[it], (it, a, b)
            out[it] = min(a, b, key=ORDER[it].index)
    return out


def steps(cons):
    """the three conditions of the NR-1a set, in order."""
    return (cons["Q9 OVERALL"] in CAT_OK, all(cons[i] == "same" for i in FIT), cons["Q7 population"] in POP_OK)


def eligible(cons):
    return all(steps(cons))


def audit():
    mc = json.load(open(MAIN / "results/posthoc/MA/mapping_consensus.json"))["tests"]
    mkey = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
    T = {t: dict(claim=mkey[t]["claim_id"], abstract=v["abstract"], SL=v["SL"], YB=v["YB"], cons=consensus_items(v))
         for t, v in mc.items()}
    assert len(T) == 281 and len({v["claim"] for v in T.values()}) == 281
    return T


def tkey(C, c):
    """test key of plan MA S1 (ma_audit.py, S1)."""
    return json.dumps([str(C[c]["pmid"]), C[c]["record"]["readings"].get("R2"), C[c]["record"]["readings"].get("ME"),
                       sorted(C[c]["sources"])], sort_keys=True, default=list)


def load_claims(run):
    return {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl"))}


def sources():
    """plan-MA source consensus (ma_audit.source_consensus, read from the sheets), checked against the stored file."""
    src, how = MA.source_consensus()
    stored = json.load(open(MAIN / "results/posthoc/MA/source_consensus.json"))
    assert stored["papers"] == src and stored["how"] == dict(how), "source consensus differs from results/posthoc/MA"
    return src, how


# ------------------------------------------------------------------------------------------------ per-item table
def item_table(T, fam_of):
    """agreement before consensus (both annotators answered; Q10: exact set of reason codes, blank = no code) and the
    consensus answers, for the ten items, by modifier family and over all tests."""
    out = {}
    for f in sorted(set(fam_of.values())) + ["all"]:
        ts = sorted(t for t in T if f == "all" or fam_of[t] == f)
        R = dict(n_tests=len(ts), n_abstracts=len({T[t]["abstract"] for t in ts}), items={})
        for it in ITEMS:
            if it == "Q10 reasons":
                keep = ts
                a = [";".join(sorted(codes(T[t]["SL"][it]))) for t in keep]
                b = [";".join(sorted(codes(T[t]["YB"][it]))) for t in keep]
                cons = Counter(x for t in ts for x in (T[t]["cons"][it].split(";") if T[t]["cons"][it] else ["(none)"]))
            else:
                keep = [t for t in ts if T[t]["SL"][it] and T[t]["YB"][it]]
                a, b = [T[t]["SL"][it] for t in keep], [T[t]["YB"][it] for t in keep]
                cons = Counter(T[t]["cons"][it] or "(blank)" for t in ts)
            g = [T[t]["abstract"] for t in keep]
            k = AG.kappa(a, b) if keep else float("nan")
            R["items"][it] = dict(n=len(keep), agree=float(np.mean(np.array(a) == np.array(b))) if keep else None,
                                  kappa=None if not np.isfinite(k) else float(k),
                                  kappa_ci=AG.boot(a, b, g, AG.kappa) if keep else [None, None],
                                  consensus=dict(cons.most_common()))
        for name, lvl in (("Q9 strict vs other", "strict"), ("Q9 not_a_test vs other", "not_a_test")):
            a = [T[t]["SL"]["Q9 OVERALL"] == lvl for t in ts]
            b = [T[t]["YB"]["Q9 OVERALL"] == lvl for t in ts]
            g = [T[t]["abstract"] for t in ts]
            k = AG.kappa(a, b)
            R["items"][name] = dict(n=len(ts), agree=float(np.mean(np.array(a) == np.array(b))),
                                    kappa=None if not np.isfinite(k) else float(k), kappa_ci=AG.boot(a, b, g, AG.kappa))
        out[f] = R
    return out


def check_items_all(tab):
    """the 'all' rows must reproduce results/posthoc/MA/agreement.json (plan MA step 4)."""
    ref = json.load(open(MAIN / "results/posthoc/MA/agreement.json"))["items"]
    for it, r in ref.items():
        m = tab["all"]["items"][it]
        assert m["n"] == r["n"] and abs(m["agree"] - r["agree"]) < 1e-12 and abs(m["kappa"] - r["kappa"]) < 1e-12, it
        assert all(abs(x - y) < 1e-12 for x, y in zip(m["kappa_ci"], r["kappa_ci"])), it
    return len(ref)


def fmt_items(tab):
    L = []
    for f, R in tab.items():
        L.append(f"-- modifier family {f}: {R['n_tests']} tests, {R['n_abstracts']} abstracts")
        for it, d in R["items"].items():
            k = "n/a" if d["kappa"] is None else f"{d['kappa']:.2f}"
            ci = d["kappa_ci"]
            cis = f"{ci[0]:.2f} to {ci[1]:.2f}" if ci[0] is not None else "n/a"
            ag = "n/a" if d["agree"] is None else f"{d['agree']:.3f}"
            cons = "" if "consensus" not in d else "; consensus " + ", ".join(f"{k_} {v}" for k_, v in d["consensus"].items())
            L.append(f"   {it:24s} n {d['n']:3d}  agree {ag}  kappa {k} ({cis}){cons}")
    return L


# ------------------------------------------------------------------------------------------------ analysis helpers
def rstar_at(D, S, t=None, O=None):
    """r* (analyze_main_A1.e1) on claims S; t / O default to the sealed family depth and flags (= ma_audit.rstar)."""
    bs, n, miss = A.e1(D, subset=set(S), t=t, O_override=O)
    if not bs:
        return dict(claims=n, without_P=miss, text="not computed")
    pt = bs["point"]
    lo, hi = bs["ci95"]
    return dict(claims=n, without_P=miss, rstar=pt["rstar"], bound=pt["bound"], O=pt["O"], expected_r1=float(pt["S"][3]),
                ci=[float(lo), float(hi)], text=A.fmt_r(bs), t=(D["fam"]["F-R2"]["t_depth"] if t is None else t))


def fmt_ebh(info):
    return "; ".join(f"{k}: m {v['m']}, discoveries {v['R']}, depth t {v['t']:.1f}" for k, v in info.items())


def annotation(D, CL, CLe, T, src, direct):
    """the claim-level inputs of one annotation: paired claims, their audit answers, confirmed source cohorts."""
    famR2, famME = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
    pair = sorted(c for c in famR2 if c in famME)
    assert set(pair) == set(famR2), "every F-R2 claim is paired (as plan MA)"
    if direct:                                   # the ensemble: the audited tests are its own claims
        cons_of = {v["claim"]: [v["cons"]] for v in T.values()}
        assert set(cons_of) == set(pair), "281 paired claims = audited claims"
    else:                                        # other annotations: shared with the ensemble by test key (plan MA S1)
        ek = defaultdict(list)
        for v in T.values():
            ek[tkey(CLe, v["claim"])].append(v["cons"])
        cons_of = {c: ek[tkey(CL, c)] for c in pair if tkey(CL, c) in ek}
    pm = {c: str(CL[c]["pmid"]) for c in pair}
    conf = {c: sorted(set((src.get(pm[c]) or {}).get("used") or ()) & MA.fitted(D["claims"][c])) for c in pair}
    cat = {c: min((x["Q9 OVERALL"] for x in v), key=MA.RANK.get) for c, v in cons_of.items()}
    return pair, cons_of, cat, conf


def nr1a(D, pair, cons_of, cat, conf):
    """the NR-1a set and its statistics; plan-MA decision set (ii) alongside for the reproduction check."""
    shared = set(cons_of)
    S = {c for c in shared if all(eligible(x) for x in cons_of[c])}
    dec = {c for c in shared if cat[c] in CAT_OK}
    affected = {c for c in pair if conf[c]}
    J = dict(paired=len(pair), audited=len(shared))
    # attrition (a claim passes a step only if every audited test it matches passes it)
    s1 = {c for c in shared if all(steps(x)[0] for x in cons_of[c])}
    s2 = {c for c in s1 if all(steps(x)[1] for x in cons_of[c])}
    s3 = {c for c in s2 if all(steps(x)[2] for x in cons_of[c])}
    assert s3 == S and s1 == dec
    J["attrition"] = {"audited": len(shared), "Q9 strict or related": len(s1), "and Q2-Q4 same": len(s2),
                      "and Q7 respected or no_limit (NR-1a set)": len(s3),
                      "Q7 respected or no_limit among Q9 strict or related": sum(all(steps(x)[2] for x in cons_of[c]) for c in s1),
                      "NR-1a set by Q9": dict(Counter(cat[c] for c in S)),
                      "NR-1a set by Q7": dict(Counter(min((x["Q7 population"] for x in cons_of[c]),
                                                          key=ORDER["Q7 population"].index) for c in S))}
    J["family_counts"] = dict(Counter(D["claims"][c]["family"] for c in sorted(S)).most_common())
    # plan MA flags: e-BH over all paired claims after source cleaning
    flA, infoA = MA.cleaned_flags(D, pair, conf)
    J["MA_flags_ebh"] = infoA
    J["MA_decision_set"] = dict(contrast=MA.contrast(D, dec, flA["R2"], flA["ME"]), rstar=MA.rstar(D, dec - affected))
    # NR-1a primary: e-BH re-run within each family of the subset (source-cleaned e-values)
    flS, infoS = MA.cleaned_flags(D, sorted(S), conf)
    J["NR1a"] = dict(n=len(S), affected=len(S & affected), ebh=infoS,
                     contrast=MA.contrast(D, S, flS["R2"], flS["ME"]),
                     rstar=rstar_at(D, S - affected, t=infoS["R2"]["t"], O=flS["R2"]))
    J["NR1a_with_MA_flags"] = dict(contrast=MA.contrast(D, S, flA["R2"], flA["ME"]), rstar=rstar_at(D, S - affected))
    return J


def report(tag, label, claims, J, direct):
    L = [f"POST HOC NR-1a (provenance/posthoc_NR_nature_review_20261207.txt) - planned after unsealing - label {label}; "
         f"claims {claims}", ""]
    a = J["attrition"]
    L.append(f"paired claims {J['paired']}; with an audit answer {J['audited']}"
             + ("" if direct else " (shared with the ensemble's audited tests by test key, as plan MA S1)"))
    L.append("attrition: " + "; ".join(f"{k} {v}" for k, v in a.items() if not isinstance(v, dict)))
    L.append(f"NR-1a set by consensus Q9 {a['NR-1a set by Q9']}; by Q7 {a['NR-1a set by Q7']}")
    L.append(f"NR-1a set by modifier family: {J['family_counts']}")
    r = J["NR1a"]
    L += ["", "=== NR-1a (e-BH re-run within each family of the subset; source-cleaned) ===",
          f"claims {r['n']} (claims whose tests used a confirmed source cohort: {r['affected']}); e-BH {fmt_ebh(r['ebh'])}",
          f"paired contrast: {MA.fmt_c(r['contrast'])}",
          f"implied size (P_i(r) at the subset depth; claims that lost a cohort left out): {MA.fmt_r(r['rstar'])}"]
    r = J["NR1a_with_MA_flags"]
    L += ["", "--- the same set with the flags of plan MA (e-BH over all paired claims, full-family depth), for comparison ---",
          f"paired contrast: {MA.fmt_c(r['contrast'])}", f"implied size: {MA.fmt_r(r['rstar'])}"]
    r = J["MA_decision_set"]
    L += ["", "--- plan-MA decision set (ii), strict + related (reproduction) ---",
          f"e-BH after source cleaning over all paired claims: {fmt_ebh(J['MA_flags_ebh'])}",
          f"paired contrast: {MA.fmt_c(r['contrast'])}", f"implied size: {MA.fmt_r(r['rstar'])}"]
    rr = J["NR1a"]["rstar"]
    up = rr.get("ci", [None, None])[1]
    L += ["", "=== READING ===",
          "The plan fixes its reading ('holds' / 'unchanged') on NR-1b; NR-1a is reported as it is.",
          f"For information: NR-1a modification rate below main-effect rate with the 95% CI of the difference below 0: "
          f"{bool(J['NR1a']['contrast'].get('n') and J['NR1a']['contrast']['ci'][1] < 0)}; "
          f"upper 95% limit of r* below 1: {bool(up is not None and up < 1)} (CI {rr.get('ci')})"]
    return L


# ------------------------------------------------------------------------------------------------ commands
def reproduce(Dd, src, T):
    """sealed plan-MA numbers (results/posthoc/MA_ens/ma.json) from this script's inputs and code paths."""
    ma = json.load(open(MAIN / "results/posthoc/MA_ens/ma.json"))
    CLe = load_claims("ensemble_v1")
    out = {}
    pair, cons_of, cat, conf = annotation(Dd["ens"], CLe, CLe, T, src, True)
    D = Dd["ens"]
    affected = {c for c in pair if conf[c]}
    dec = {c for c in cons_of if cat[c] in CAT_OK}
    flA, infoA = MA.cleaned_flags(D, pair, conf)
    c2 = MA.contrast(D, dec, flA["R2"], flA["ME"])
    r2 = MA.rstar(D, dec - affected)
    ref_c, ref_r = ma["A3"]["(ii) strict + related (decision set), source-cleaned"], ma["A4"]["(ii) strict + related (decision set)"]
    assert (c2["n"], c2["O"], c2["Q"]) == (ref_c["n"], ref_c["O"], ref_c["Q"]) == (185, 3, 102), c2
    assert abs(c2["diff"] - ref_c["diff"]) < 1e-12 and np.allclose(c2["ci"], ref_c["ci"]), c2
    assert r2["claims"] == ref_r["claims"] and abs(r2["rstar"] - ref_r["rstar"]) < 1e-12 and np.allclose(r2["ci"], ref_r["ci"]), r2
    out["ens (ii)"] = f"{MA.fmt_c(c2)} | {MA.fmt_r(r2)}"
    # subset-scope code path on the full set = plan MA (i) source-cleaned (same family, same depth)
    flS, infoS = MA.cleaned_flags(D, sorted(set(pair)), conf)
    cS = MA.contrast(D, set(pair), flS["R2"], flS["ME"])
    rS = rstar_at(D, set(pair) - affected, t=infoS["R2"]["t"], O=flS["R2"])
    ref_c1, ref_r1 = ma["A3"]["(i) all 281, source-cleaned"], ma["A4"]["(i) all 281"]
    assert (cS["O"], cS["Q"]) == (ref_c1["O"], ref_c1["Q"]) == (6, 145) and np.allclose(cS["ci"], ref_c1["ci"]), cS
    assert rS["claims"] == ref_r1["claims"] and abs(rS["rstar"] - ref_r1["rstar"]) < 1e-12 and np.allclose(rS["ci"], ref_r1["ci"]), rS
    out["ens (i) via subset path"] = f"{MA.fmt_c(cS)} | {MA.fmt_r(rS)}"
    # Qwen3.8: plan MA S1
    D = Dd["q38"]
    CLq = load_claims("full_q38_v1.1_r2")
    pair, cons_of, cat, conf = annotation(D, CLq, CLe, T, src, False)
    dec = {c for c in cons_of if cat[c] in CAT_OK}
    flA, _ = MA.cleaned_flags(D, pair, conf)
    c1 = MA.contrast(D, dec, flA["R2"], flA["ME"])
    r1 = MA.rstar(D, dec - {c for c in pair if conf[c]})
    s1 = ma["S"]["S1 Qwen3.8"]
    assert (len(pair), len(cons_of)) == (s1["paired"], s1["shared"]) == (272, 179), (len(pair), len(cons_of))
    assert (c1["n"], c1["O"], c1["Q"]) == (s1["contrast"]["n"], s1["contrast"]["O"], s1["contrast"]["Q"]) == (123, 1, 64), c1
    assert np.allclose(c1["ci"], s1["contrast"]["ci"]) and r1["claims"] == s1["rstar"]["claims"] and np.allclose(r1["ci"], s1["rstar"]["ci"]), r1
    out["q38 S1"] = f"{MA.fmt_c(c1)} | {MA.fmt_r(r1)}"
    return out


def cmd_check():
    T = audit()
    src, how = sources()
    tab = item_table(T, {t: "x" for t in T})          # no family split here: the 'all' rows only
    n = check_items_all(tab)
    Dd = {k: A.load(v[0]) for k, v in ANN.items()}
    out = reproduce(Dd, src, T)
    print(f"check: source consensus = results/posthoc/MA/source_consensus.json ({dict(how)})")
    print(f"check: per-item agreement over all 281 tests reproduces results/posthoc/MA/agreement.json ({n} items)")
    for k, v in out.items():
        print(f"check: plan MA {k} reproduced: {v}")
    print("CHECK PASSED")


def cmd_dev(a):
    """full pipeline on a development rehearsal (role D) label through the test-key path; per-item table with
    pseudo-families (test id modulo 7) so that no real family split is computed here."""
    T = audit()
    src, _ = sources()
    D = A.load(a.label)
    J = nr1a(D, *annotation(D, load_claims(a.claims), load_claims("ensemble_v1"), T, src, False))
    tab = item_table(T, {t: f"pseudo{int(t[1:4]) % 7}" for t in T})
    check_items_all(tab)
    L = report("dev", a.label, a.claims, J, False) + ["", "=== per-item audit table (PSEUDO families, code test) ==="] + fmt_items(tab)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "nr1a_dev.txt").write_text("\n".join(L) + "\n")
    json.dump(dict(J, items=tab), open(out / "nr1a_dev.json", "w"), indent=1, default=float)
    print("\n".join(L))


def cmd_run():
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if h not in RECORD.read_text():
        raise SystemExit(f"SHA-256 {h} of this script is not in {RECORD.name}: record it before the run")
    outs = {k: MAIN / f"results/posthoc/NR_1a_{k}" for k in ANN}
    for d in outs.values():
        if (d / "nr1a.txt").exists():
            raise SystemExit(f"{d} exists: the run is made once")
    T = audit()
    src, how = sources()
    CLe = load_claims("ensemble_v1")
    Dd = {k: A.load(v[0]) for k, v in ANN.items()}
    rep = reproduce(Dd, src, T)
    fam_res = {c: r["family"] for c, r in Dd["ens"]["claims"].items()}
    fam_of = {t: CLe[v["claim"]]["family"] for t, v in T.items()}
    assert all(fam_of[t] == fam_res[T[t]["claim"]] for t in T), "family: claim list = results"
    tab = item_table(T, fam_of)
    check_items_all(tab)
    for k, (label, claims) in ANN.items():
        D = Dd[k]
        CL = CLe if k == "ens" else load_claims(claims)
        J = nr1a(D, *annotation(D, CL, CLe, T, src, k == "ens"))
        L = report(k, label, claims, J, k == "ens")
        L += ["", "code checks passed: plan-MA source consensus, agreement (all tests) and " + "; ".join(rep)]
        if k == "ens":
            L += ["", "=== per-item audit table: agreement before consensus (both annotators answered; Q10 exact set of codes) "
                  "and consensus answers (Q9, Q8 plan-MA consensus; other items the less faithful answer; Q10 codes named by "
                  "either annotator), by modifier family ==="] + fmt_items(tab)
            J["items"] = tab
        else:
            L += ["", "per-item audit table: the audit rated the ensemble's tests; see results/posthoc/NR_1a_ens"]
        outs[k].mkdir(parents=True, exist_ok=True)
        (outs[k] / "nr1a.txt").write_text("\n".join(L) + "\n")
        json.dump(J, open(outs[k] / "nr1a.json", "w"), indent=1, default=float)
        print("\n".join(L))
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "dev", "run"])
    ap.add_argument("--label")
    ap.add_argument("--claims")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "check":
        cmd_check()
    elif a.cmd == "dev":
        cmd_dev(a)
    else:
        cmd_run()


if __name__ == "__main__":
    main()
