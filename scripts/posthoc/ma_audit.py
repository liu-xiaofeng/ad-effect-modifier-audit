#!/usr/bin/env python3
"""POST HOC MA (provenance/posthoc_MA_mapping_source_audit_20261202.txt, sha256 2e2f2412..., approved 2026-12-02 and
hashed before any rating existed): analyses A1-A5 and sensitivity analyses S1-S3 of the mapping-fidelity audit and the
full-text source check, on the consensus ratings of the two human annotators.
Functions of scripts/analyze_main_A1.py imported unchanged (option_e, ebh_flags, cluster_boot_mean, e1, fmt_r);
claim-level sealed results only; no new test on C1 / C2 / E; aggregates only.
Operational choices not spelled out in the plan (logged in the authors' internal notes):
  - a claim 'used' a confirmed source cohort if that cohort has a non-failed chunk in any R2 or ME option;
  - a reading left with no chunk after cleaning gets e = 1 (not discoverable; the family size m stays 281);
  - S1 matches Qwen3.8 claims to ensemble claims by test key (PMID, compiled R2 and ME readings, excluded cohorts);
  - S2 ('unclear' treated as confirmed): the papers whose source could not be determined name no cohort, so any of
    the ten may be the source; their claims are removed from the set;
  - S3 ('version families merged', as plan RB): confirmed cohorts are pooled within a version family and one record per
    family is kept (the plan RB STUDY rule).
usage: PYTHONPATH=scratch/pylib_openpyxl ma_audit.py"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A  # noqa: E402
from compile_corpus import cp  # noqa: E402

OUT = MAIN / "results/posthoc/MA_ens"
RANK = {"not_a_test": 0, "related": 1, "strict": 2}
CODES = {"ADNI", "ADNI_DOD", "A4LEARN", "AIBL", "HABS", "HABS_HD", "MCSA", "OASIS", "POINTER", "SCAN"}


# ------------------------------------------------------------------------------------------------ consensus inputs
def sheet(p, name):
    ws = load_workbook(p)[name]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: {h: (str(v).strip() if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]}


def parse_used(s):
    cs = [c.strip() for c in re.split(r"[;,]", s or "") if c.strip()]
    if not cs:
        return None
    if [c.lower() for c in cs] == ["none"]:
        return frozenset()
    assert set(cs) <= CODES, cs
    return frozenset(cs)


def source_consensus():
    S = sheet(MAIN / "forms/source_check_SL/source_check_sheet_SL.xlsx", "papers")
    Y = sheet(MAIN / "forms/source_check_YB/source_check_sheet_YB.xlsx", "papers")
    J = sheet(MAIN / "forms/source_consensus_sheet_joint.xlsx", "source_consensus")
    key = json.load(open(MAIN / "forms/source_check_v1_internal/source_check_v1_key.json"))["papers"]
    out, how = {}, Counter()
    for sid, k in key.items():
        a, b = parse_used(S[sid]["cohorts_used"]), parse_used(Y[sid]["cohorts_used"])
        if sid in J:
            assert J[sid]["JOINT: resolved"] == "yes"
            u, h = parse_used(J[sid]["JOINT: cohorts_used"]), "joint"
        elif a == b:
            u, h = a, ("agreed" if a is not None else "undetermined_both")
        else:
            raise SystemExit(f"{sid}: raters differ and no joint entry")
        out[str(k["pmid"])] = dict(sid=sid, used=None if u is None else sorted(u), how=h)
        how[h] += 1
    return out, how


# ------------------------------------------------------------------------------------------------ analysis helpers
def fitted(c):
    return {r["chunk"].split("|")[0] for k in ("R2", "ME") for o in c["ev"][k]["options"] for r in o["chunks"]
            if not r["failed"]}


def cleaned_flags(D, ids, drop_of):
    """e-BH within F-R2 and F-ME (frozen family = all ids) after removing drop_of[c] cohorts from claim c."""
    flags, info = {}, {}
    for fam, k in (("F-R2", "R2"), ("F-ME", "ME")):
        e, empty = {}, 0
        for c in ids:
            drop = drop_of.get(c) or ()
            if not drop:
                e[c] = D["claims"][c]["ev"][k]["e"]
                continue
            es = [A.option_e(o, tuple(drop)) for o in D["claims"][c]["ev"][k]["options"]]
            es = [x for x in es if x is not None]
            if not es:
                empty += 1
            e[c] = min(es) if es else 1.0
        fl, t = A.ebh_flags(e)
        flags[k], info[k] = fl, dict(m=len(e), R=int(sum(fl.values())), t=t, readings_without_chunk=empty)
    return flags, info


def contrast(D, S, fR2, fME):
    P = sorted(S)
    if not P:
        return dict(n=0)
    O = np.array([float(fR2[c]) for c in P])
    Q = np.array([float(fME[c]) for c in P])
    m, ci = A.cluster_boot_mean(O - Q, [D["claims"][c]["paper_id"] for c in P])
    return dict(n=len(P), papers=len({D["claims"][c]["paper_id"] for c in P}), O=int(O.sum()), Q=int(Q.sum()),
                diff=m, ci=ci)


def rstar(D, S):
    bs, n, miss = A.e1(D, subset=set(S))
    if not bs:
        return dict(claims=n, without_P=miss, text="not computed")
    pt = bs["point"]
    lo, hi = bs["ci95"]
    return dict(claims=n, without_P=miss, rstar=pt["rstar"], bound=pt["bound"], O=pt["O"],
                expected_r1=float(pt["S"][3]), ci=[float(lo), float(hi)], text=A.fmt_r(bs))


def fmt_c(r):
    if not r.get("n"):
        return "no claims"
    return (f"n {r['n']} ({r['papers']} papers): modifications {cp(r['O'], r['n'])}; main effects {cp(r['Q'], r['n'])}; "
            f"difference {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]")


def fmt_r(r):
    if "rstar" not in r and "bound" not in r:
        return f"r* {r['text']} (claims {r['claims']})"
    return f"{r['text']}; claims {r['claims']} (without P: {r['without_P']}); expected replications at r = 1: {r['expected_r1']:.1f}"


# ------------------------------------------------------------------------------------------------ main
def main():
    L, J = [], {}
    mc = json.load(open(MAIN / "results/posthoc/MA/mapping_consensus.json"))["tests"]
    mkey = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
    cat = {mkey[t]["claim_id"]: v["Q9"] for t, v in mc.items()}
    q5 = {mkey[t]["claim_id"]: (v["SL"]["Q5 X-Y direction"], v["YB"]["Q5 X-Y direction"]) for t, v in mc.items()}
    src, how = source_consensus()
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(how=dict(how), papers=src), open(MAIN / "results/posthoc/MA/source_consensus.json", "w"), indent=1)

    D = A.load("confirm_ensemble_v1")
    CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
    famR2, famME = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
    pair = sorted(famR2)
    assert set(pair) == set(famME) == set(cat), "281 paired claims = families = audited claims"
    pmid = {c: str(CL[c]["pmid"]) for c in pair}
    assert all(pmid[c] in src for c in pair)
    paper = {c: D["claims"][c]["paper_id"] for c in pair}
    L += ["POST HOC MA - label confirm_ensemble_v1 - claims ensemble_v1 - consensus ratings of the two human annotators",
          f"source consensus: {dict(how)} (papers)", ""]

    # code check: no cleaning reproduces the published flags
    f0, i0 = cleaned_flags(D, pair, {})
    assert f0["R2"] == {c: bool(v) for c, v in famR2.items()} and f0["ME"] == {c: bool(v) for c, v in famME.items()}
    pub = contrast(D, pair, famR2, famME)
    assert (pub["O"], pub["Q"]) == (6, 149)
    L.append(f"code check: e-BH without cleaning reproduces the published discoveries (R2 {i0['R2']['R']}, ME {i0['ME']['R']})")

    # ---------------- A1
    L += ["", "=== A1. Consensus categories (281 tests; cluster bootstrap over papers) ==="]
    J["A1"] = {}
    for k in ("strict", "related", "not_a_test"):
        ind = [float(cat[c] == k) for c in pair]
        m, ci = A.cluster_boot_mean(ind, [paper[c] for c in pair])
        J["A1"][k] = dict(n=int(sum(ind)), share=m, ci=ci)
        L.append(f"{k:11s} {int(sum(ind)):3d}/281 = {m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    for k in ("strict", "related"):
        S = [c for c in pair if cat[c] == k]
        both = sum(q5[c][0] == "not_stated" and q5[c][1] == "not_stated" for c in S)
        either = sum("not_stated" in q5[c] for c in S)
        J["A1"][f"{k}_Q5_not_stated"] = dict(both=both, either=either, n=len(S))
        L.append(f"   within {k}: X-Y direction not stated in the abstract (system default) - both raters {both}, "
                 f"either rater {either} of {len(S)}")

    # ---------------- A2
    conf = {c: sorted(set(src[pmid[c]]["used"] or ()) & fitted(D["claims"][c])) for c in pair}
    affected = {c for c in pair if conf[c]}
    fl, info = cleaned_flags(D, pair, conf)
    L += ["", "=== A2. Source cleaning ==="]
    L.append(f"papers with a confirmed source cohort among the ten: "
             f"{sum(1 for v in src.values() if v['used'])} of {len(src)}; undetermined {sum(v['used'] is None for v in src.values())}")
    L.append(f"claims whose tests used a confirmed source cohort: {len(affected)} of 281 "
             f"({len({paper[c] for c in affected})} papers); by cohort: "
             f"{dict(Counter(x for c in affected for x in conf[c]).most_common())}")
    for k in ("R2", "ME"):
        L.append(f"   {k}: discoveries {i0[k]['R']} -> {info[k]['R']}; e-BH depth t {i0[k]['t']:.1f} -> {info[k]['t']:.1f}; "
                 f"readings left with no chunk {info[k]['readings_without_chunk']}")
    lostR2 = sorted(c for c in pair if famR2[c] and not fl["R2"][c])
    gainR2 = sorted(c for c in pair if fl["R2"][c] and not famR2[c])
    L.append(f"   replicated modifications lost {len(lostR2)}, gained {len(gainR2)}")
    J["A2"] = dict(affected=len(affected), affected_papers=len({paper[c] for c in affected}),
                   by_cohort=dict(Counter(x for c in affected for x in conf[c])), before=i0, after=info,
                   lost_R2=len(lostR2), gained_R2=len(gainR2))

    # ---------------- A3 / A4
    sets = {"(i) all 281": set(pair),
            "(ii) strict + related (decision set)": {c for c in pair if cat[c] in ("strict", "related")},
            "(iii) strict only": {c for c in pair if cat[c] == "strict"}}
    L += ["", "=== A3. Paired contrast (modification replicated vs main effect detected) ==="]
    J["A3"], J["A4"] = {}, {}
    J["A3"]["(i) all 281, as published"] = pub
    L.append(f"(i) all 281, as published:          {fmt_c(pub)}")
    for name, S in sets.items():
        r = contrast(D, S, fl["R2"], fl["ME"])
        J["A3"][name + ", source-cleaned"] = r
        L.append(f"{name}, source-cleaned: {fmt_c(r)}")
    L += ["", "=== A4. Implied size r* (power not re-simulated; claims with a confirmed source cohort excluded) ==="]
    r_pub = rstar(D, pair)
    J["A4"]["(i) all 281, as published"] = r_pub
    L.append(f"(i) all 281, as published: {fmt_r(r_pub)}")
    for name, S in sets.items():
        r = rstar(D, S - affected)
        J["A4"][name] = r
        L.append(f"{name}, without source-affected claims: {fmt_r(r)}")

    # ---------------- A5
    L += ["", "=== A5. Replicated modifications ==="]
    for lab, f_ in (("as published", {c: bool(famR2[c]) for c in pair}), ("source-cleaned", fl["R2"])):
        hits = [c for c in pair if f_[c]]
        L.append(f"{lab}: {len(hits)}; by consensus category {dict(Counter(cat[c] for c in hits))}; "
                 f"with a confirmed source cohort among the fitted cohorts {sum(c in affected for c in hits)}")
        J.setdefault("A5", {})[lab] = dict(n=len(hits), by_category=dict(Counter(cat[c] for c in hits)),
                                           with_source=sum(c in affected for c in hits))

    # ---------------- S1-S3 (decision set)
    dec = sets["(ii) strict + related (decision set)"]
    L += ["", "=== Sensitivity (decision set (ii)) ==="]
    J["S"] = {}
    # S1 Qwen3.8
    Dq = A.load("confirm_q38_r2")
    CLq = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/full_q38_v1.1_r2/claims.jsonl"))}
    tk = lambda C, c: json.dumps([str(C[c]["pmid"]), C[c]["record"]["readings"].get("R2"),  # noqa: E731
                                  C[c]["record"]["readings"].get("ME"), sorted(C[c]["sources"])], sort_keys=True, default=list)
    ekey = defaultdict(set)
    for c in pair:
        ekey[tk(CL, c)].add(cat[c])
    pq = sorted(Dq["fam"]["F-R2"]["discovered"])
    shared = {c for c in pq if tk(CLq, c) in ekey}
    catq = {c: min(ekey[tk(CLq, c)], key=RANK.get) for c in shared}      # conflicting categories: the less faithful
    pmq = {c: str(CLq[c]["pmid"]) for c in pq}
    confq = {c: sorted(set((src.get(pmq[c]) or {}).get("used") or ()) & fitted(Dq["claims"][c])) for c in pq}
    flq, infoq = cleaned_flags(Dq, pq, confq)
    decq = {c for c in shared if catq[c] in ("strict", "related")}
    r1 = contrast(Dq, decq, flq["R2"], flq["ME"])
    rs1 = rstar(Dq, decq - {c for c in pq if confq[c]})
    J["S"]["S1 Qwen3.8"] = dict(paired=len(pq), shared=len(shared), contrast=r1, rstar=rs1, ebh=infoq)
    L.append(f"S1 Qwen3.8 (paired {len(pq)}; shared with the ensemble by test key {len(shared)}; in set (ii) {len(decq)}):")
    L.append(f"   {fmt_c(r1)}")
    L.append(f"   {fmt_r(rs1)}")
    # S2 undetermined papers removed
    und = {c for c in pair if src[pmid[c]]["used"] is None}
    r2_ = contrast(D, dec - und, fl["R2"], fl["ME"])
    rs2 = rstar(D, dec - und - affected)
    J["S"]["S2 undetermined removed"] = dict(removed=len(dec & und), contrast=r2_, rstar=rs2)
    L.append(f"S2 'unclear' as confirmed (claims of the {len({pmid[c] for c in und})} undetermined papers removed; "
             f"{len(dec & und)} in set (ii)):")
    L.append(f"   {fmt_c(r2_)}")
    L.append(f"   {fmt_r(rs2)}")
    # S3 version families
    corpus = [json.loads(x) for x in open(MAIN / "lit/corpus_S1P.jsonl")]
    meta = {str(json.loads(x)["pmid"]): json.loads(x) for x in open(MAIN.parent / "pilot/lit/abstracts_P4.jsonl")}
    famv = defaultdict(list)
    for d in corpus:
        famv[re.sub(r"[^a-z0-9]", "", d["title"].lower())].append(str(d["pmid"]))
    fam_of, keep = {}, set()
    for k, ps in famv.items():
        for p in ps:
            fam_of[p] = k
        keep.add(sorted(ps, key=lambda p: ("Preprint" in (meta.get(p, {}).get("pub_types") or []), -int(p)))[0])
    pooled = defaultdict(set)
    for p, v in src.items():
        pooled[fam_of.get(p, p)] |= set(v["used"] or ())
    conf3 = {c: sorted(pooled[fam_of.get(pmid[c], pmid[c])] & fitted(D["claims"][c])) for c in pair}
    fl3, info3 = cleaned_flags(D, pair, conf3)
    dec3 = {c for c in dec if pmid[c] in keep}
    r3 = contrast(D, dec3, fl3["R2"], fl3["ME"])
    rs3 = rstar(D, dec3 - {c for c in pair if conf3[c]})
    J["S"]["S3 version families"] = dict(families_merged=sum(len(v) > 1 for v in famv.values()),
                                         dropped=len(dec - dec3), contrast=r3, rstar=rs3)
    L.append(f"S3 version families merged (sources pooled within a family, one record per family; {len(dec - dec3)} "
             f"claims of set (ii) dropped):")
    L.append(f"   {fmt_c(r3)}")
    L.append(f"   {fmt_r(rs3)}")

    # ---------------- reading rule (plan MA section 8)
    d = J["A3"]["(ii) strict + related (decision set), source-cleaned"]
    rr = J["A4"]["(ii) strict + related (decision set)"]
    c1 = d["O"] / d["n"] < d["Q"] / d["n"] and d["ci"][1] < 0
    c2 = rr.get("ci") is not None and rr["ci"][1] < 1
    J["reading"] = dict(contrast=c1, rstar_upper_below_1=c2, stands=c1 and c2)
    L += ["", "=== READING (plan MA section 8, fixed before any rating) ===",
          f"set (ii): modification rate below main-effect rate with the 95% CI of the difference below 0: {c1}",
          f"set (ii): upper 95% limit of r* below 1: {c2} (CI {rr.get('ci')})",
          f"THE PAIRED CONTRAST STANDS: {c1 and c2}"]
    (OUT / "ma.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "ma.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
