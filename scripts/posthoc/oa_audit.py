#!/usr/bin/env python3
"""POST HOC OA (provenance/posthoc_OA_test_audit_20261210.txt, sha256 3508e571..., approved 2026-12-10 and hashed before
the sample was drawn; amendments OA-A1 and OA-A2): analyses O1-O6 and S1-S2 of the human audit of the tests compiled
under the four single-model annotations. Run once, after both rating sheets and the adjudication form were back and
checked (forms/test_audit_v2_received/RECEIPTS.txt).
Functions imported unchanged: cluster_boot_mean and the percentile rule of scripts/analyze_main_A1.py; kappa and the
abstract bootstrap of scripts/audit/agree_mapping.py; the annotations and the test key of scripts/posthoc/ro_overlap.py.
Claim-level sealed results only (discovery flags of each annotation's own families); no e-BH is re-run.
Operational choices not spelled out in the plan (logged in the authors' internal notes):
  - consensus: the raters' common Q1 and Q9 where they agree on both; the adjudicator's Q1 and Q9 otherwise (OA-A2);
  - Q10 is kept per rater, as in plan MA (not part of the consensus); adjudicated tests also show the adjudicator's codes;
  - O1: CIs of the shares by A.cluster_boot_mean within each k; the k = 1 minus k = 4 difference by a cluster bootstrap
    over all sampled abstracts (same seed and percentile rule);
  - O2, O3: weight N_h / n_h; estimator sum_h N_h mean_h(y * 1[a]) / sum_h N_h mean_h(1[a]) (ratio estimator);
    stratified cluster bootstrap = within each stratum, its abstracts are resampled with replacement (each abstract with
    its sampled tests of that stratum);
  - O4: item agreement over the tests both raters answered (as plan MA); a sampled test with the key of an ensemble test
    is compared with every plan-MA claim of that key;
  - O6: a test's modifier family = the field 'family' of the claims that compiled it;
  - added, not in the plan, labelled as such: weighted shares over the whole k = 1 stratum and over all 574 tests.
Aggregates only (per-test output: audit id, abstract id, k, stratum and ratings; no identifier, no result).
usage: PYTHONPATH=paper/_pylib oa_audit.py"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
for _p in ("scripts", "engine", "scripts/posthoc", "scripts/audit"):
    sys.path.insert(0, str(MAIN / _p))
import analyze_main_A1 as A  # noqa: E402
import agree_mapping as AG  # noqa: E402
import ro_overlap as RO  # noqa: E402
from compile_corpus import cp  # noqa: E402

PLAN = MAIN / "provenance/posthoc_OA_test_audit_20261210.txt"
PLAN_SHA = "3508e571e177384e423c1042b325e4cbb6066d8a21f94be77d3620bb33cc1213"
REC = MAIN / "forms/test_audit_v2_received"
KEY = MAIN / "forms/test_audit_v2_internal/test_audit_v2_key.json"
OUT = MAIN / "results/posthoc/OA"
ITEMS = ["Q1 claim", "Q2 exposure", "Q3 outcome", "Q4 modifier", "Q5 X-Y direction", "Q6 stronger in", "Q7 population",
         "Q8 own cohort in test", "Q9 OVERALL"]
LEVELS = ("strict", "related", "not_a_test")
VALID = ("strict", "related")
NAMES = {"claude": "Claude Opus 5.5", "q38": "Qwen3.8", "gemma": "Gemma 4", "q4": "Qwen4"}
REASONS = ("region", "measure", "construct", "time", "coding", "population", "direction", "no_claim", "other")
B, SEED = A.B, A.SEED


def q(bs):
    return [A.ep._q(bs, 0.025, "lower"), A.ep._q(bs, 0.975, "higher")]


def sheet(p, name):
    ws = load_workbook(p)[name]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: {h: (str(v).strip() if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]}


def codes(s):
    return sorted({c.strip() for c in re.split(r"[;,]", s or "") if c.strip()})


def tkey(c):
    r = c["record"]["readings"]
    return json.dumps([str(c["pmid"]), r.get("R2"), r.get("ME"), sorted(c["sources"])], sort_keys=True, default=list)


def records(label, run):
    """paired test keys of one annotation: own-family flags (via ro_overlap.load), pmid and modifier families."""
    ev = RO.load(label, run)["ev"]
    D = A.load(label)
    CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl"))}
    r2, me = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
    fam, pm = defaultdict(set), {}
    for c in r2:
        if c in me:
            k = tkey(CL[c])
            fam[k].add(CL[c]["family"])
            pm[k] = str(CL[c]["pmid"])
    assert set(fam) == set(ev)
    by_pmid = defaultdict(set)
    for k, p in pm.items():
        by_pmid[p].add(k)
    return dict(ev=ev, fam=fam, by_pmid=by_pmid)


# ------------------------------------------------------------------------------------------------ estimators
class Design:
    def __init__(self, K, frame, strata):
        self.K, self.N, self.n = K, frame, strata
        self.H = list(frame)
        self.by_h = {h: sorted(t for t in K if K[t]["stratum"] == h) for h in self.H}
        assert all(len(self.by_h[h]) == strata[h] for h in self.H)
        self.cl = {h: defaultdict(list) for h in self.H}
        for h in self.H:
            for t in self.by_h[h]:
                self.cl[h][K[t]["abstract"]].append(t)

    def ratio(self, y, m, take=None):
        take = take or self.by_h
        num = sum(self.N[h] * np.mean([y[t] * m[t] for t in take[h]]) for h in self.H)
        den = sum(self.N[h] * np.mean([m[t] for t in take[h]]) for h in self.H)
        return num / den if den > 0 else float("nan")

    def boot(self, y, m, seed=SEED):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(B):
            take = {}
            for h in self.H:
                ab = sorted(self.cl[h])
                take[h] = [t for a in rng.choice(ab, len(ab)) for t in self.cl[h][a]]
            out.append(self.ratio(y, m, take))
        return self.ratio(y, m), q(out)

    def total(self, m):
        return sum(self.N[h] * np.mean([m[t] for t in self.by_h[h]]) for h in self.H)


def diff_k(K, rat):
    """share strict or related, k = 1 minus k = 4; cluster bootstrap over all sampled abstracts."""
    T = sorted(K)
    ab = np.array([K[t]["abstract"] for t in T])
    kk = np.array([K[t]["k"] for t in T])
    y = np.array([float(rat[t] in VALID) for t in T])
    up = np.unique(ab)
    idx = {u: np.flatnonzero(ab == u) for u in up}

    def stat(ii):
        a, b = kk[ii] == 1, kk[ii] == 4
        return float(y[ii][a].mean() - y[ii][b].mean()) if a.any() and b.any() else float("nan")

    rng = np.random.default_rng(SEED)
    bs = [stat(np.concatenate([idx[u] for u in rng.choice(up, len(up))])) for _ in range(B)]
    return stat(np.arange(len(T))), q(bs)


# ------------------------------------------------------------------------------------------------ analyses
def o1(K, rat):
    res = {}
    for k in (1, 2, 3, 4):
        T = sorted(t for t in K if K[t]["k"] == k)
        g = [K[t]["abstract"] for t in T]
        res[k] = dict(n=len(T), abstracts=len(set(g)))
        for lev in LEVELS + ("valid",):
            ok = VALID if lev == "valid" else (lev,)
            v = [float(rat[t] in ok) for t in T]
            m, ci = A.cluster_boot_mean(v, g)
            res[k][lev] = dict(count=int(sum(v)), share=m, ci=ci)
    d, ci = diff_k(K, rat)
    res["diff_k1_k4_valid"] = dict(diff=d, ci=ci)
    return res


def o2(Dz, K, rat, REC_):
    res = {}
    for a in NAMES:
        m = {t: float(a in K[t]["annotations"]) for t in K}
        res[a] = dict(sampled=int(sum(m.values())), est_tests=Dz.total(m), actual_tests=len(REC_[a]["ev"]))
        for lev in LEVELS + ("valid",):
            ok = VALID if lev == "valid" else (lev,)
            y = {t: float(rat[t] in ok) for t in K}
            pt, ci = Dz.boot(y, m)
            res[a][lev] = dict(count=int(sum(y[t] * m[t] for t in K)), share=pt, ci=ci)
    return res


def o3(Dz, K, rat, REC_):
    res = {}
    for a in NAMES:
        ev = REC_[a]["ev"]
        m_all = {t: float(a in K[t]["annotations"]) for t in K}
        m_val = {t: m_all[t] * float(rat[t] in VALID) for t in K}
        yR = {t: float(ev[K[t]["test_key"]]["dR2"]) if m_all[t] else 0.0 for t in K}
        yM = {t: float(ev[K[t]["test_key"]]["dME"]) if m_all[t] else 0.0 for t in K}
        yD = {t: yM[t] - yR[t] for t in K}
        r = {}
        for tag, m in (("valid", m_val), ("all", m_all)):
            n = int(sum(m.values()))
            r[tag] = dict(n=n, replicated=int(sum(yR[t] * m[t] for t in K)), detected=int(sum(yM[t] * m[t] for t in K)))
            if n:
                for nm, y in (("w_replicated", yR), ("w_detected", yM), ("w_detected_minus_replicated", yD)):
                    pt, ci = Dz.boot(y, m)
                    r[tag][nm] = dict(est=pt, ci=ci)
        r["holds"] = r["valid"]["replicated"] < r["valid"]["detected"]
        res[a] = r
    return res


def o4(K, FZ, XY, CON, ens_ma):
    T = sorted(K)
    res = {"items": {}}
    for it in ITEMS:
        keep = [t for t in T if FZ[t][it] and XY[t][it]]
        a, b = [FZ[t][it] for t in keep], [XY[t][it] for t in keep]
        g = [K[t]["abstract"] for t in keep]
        res["items"][it] = dict(n=len(keep), agree=float(np.mean(np.array(a) == np.array(b))), kappa=AG.kappa(a, b),
                                kappa_ci=AG.boot(a, b, g, AG.kappa))
    a, b = [codes(FZ[t]["Q10 reasons"]) for t in T], [codes(XY[t]["Q10 reasons"]) for t in T]
    res["items"]["Q10 reasons (same set)"] = dict(n=len(T), agree=float(np.mean([x == y for x, y in zip(a, b)])))
    res["Q9_cross_FZ_by_XY"] = {f"{x}|{y}": v for (x, y), v in
                                sorted(Counter((FZ[t]["Q9 OVERALL"], XY[t]["Q9 OVERALL"]) for t in T).items())}
    pairs, keys_multi, keys_mixed = [], 0, 0
    for t in T:
        ma = ens_ma.get(K[t]["test_key"])
        if ma is None:
            continue
        keys_multi += len(ma) > 1
        keys_mixed += len(set(ma)) > 1
        pairs += [(CON[t]["Q9"], x, K[t]["abstract"], K[t]["k"]) for x in ma]
    ov = [t for t in T if K[t]["test_key"] in ens_ma]
    a, b, g = [p[0] for p in pairs], [p[1] for p in pairs], [p[2] for p in pairs]
    res["vs_MA"] = dict(tests=len(ov), by_k=dict(Counter(K[t]["k"] for t in ov)), pairs=len(pairs),
                        tests_with_several_MA_claims=keys_multi, tests_whose_MA_claims_differ=keys_mixed,
                        agree=float(np.mean(np.array(a) == np.array(b))) if pairs else None,
                        kappa=AG.kappa(a, b) if pairs else None, kappa_ci=AG.boot(a, b, g, AG.kappa) if pairs else None,
                        cross_OA_by_MA={f"{x}|{y}": v for (x, y), v in sorted(Counter(zip(a, b)).items())},
                        valid_OA=sum(x in VALID for x in a), valid_MA=sum(x in VALID for x in b))
    return res


def o5(K, FZ, XY, CON):
    res = {}
    for k in (1, 2, 3, 4):
        T = sorted(t for t in K if K[t]["k"] == k)
        r = dict(n=len(T), Q1_no=sum(CON[t]["Q1"] == "no" for t in T))
        for nm, S in (("FZ", FZ), ("XY", XY)):
            c = Counter(x for t in T for x in codes(S[t]["Q10 reasons"]))
            r[nm] = {x: c.get(x, 0) for x in REASONS}
        c = Counter(x for t in T if CON[t]["how"] == "adjudicated" for x in CON[t]["Q10_adj"])
        r["adjudicated_tests"] = sum(CON[t]["how"] == "adjudicated" for t in T)
        r["adjudicator"] = {x: c.get(x, 0) for x in REASONS if c.get(x)}
        res[k] = r
    res["all"] = dict(n=len(K), Q1_no=sum(CON[t]["Q1"] == "no" for t in K))
    return res


def o6(K, CON, REC_):
    cells, per_test = Counter(), Counter()
    for t in sorted(K):
        if K[t]["k"] == 4:
            continue
        key, pmid = K[t]["test_key"], str(K[t]["pmid"])
        fams = set().union(*(REC_[a]["fam"][key] for a in K[t]["annotations"]))
        best = "none"
        for a in NAMES:
            if a in K[t]["annotations"]:
                continue
            ks = REC_[a]["by_pmid"].get(pmid, set())
            assert key not in ks
            if not ks:
                cat = "none"
            elif any(REC_[a]["fam"][x] & fams for x in ks):
                cat = "same_family"
            else:
                cat = "other_family_only"
            cells[(cat, CON[t]["Q1"])] += 1
            best = cat if (cat == "same_family" or (cat == "other_family_only" and best == "none")) else best
        per_test[(best, CON[t]["Q1"])] += 1
    f = lambda C: {f"{c}|Q1={y}": C.get((c, y), 0) for c in ("same_family", "other_family_only", "none") for y in ("yes", "no")}  # noqa: E731
    return dict(pairs=f(cells), tests_best=f(per_test), n_tests=sum(per_test.values()), n_pairs=sum(cells.values()))


# ------------------------------------------------------------------------------------------------ text
def ci_s(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def ci_k(ci):
    return "[n/a]" if ci is None or ci[0] is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def text_o1(r, tag):
    L = [f"O1 {tag}: shares by k (cluster bootstrap over abstracts)"]
    for k in (1, 2, 3, 4):
        d = r[k]
        L.append(f"  k={k}: n {d['n']} ({d['abstracts']} abstracts); " + "; ".join(
            f"{lev} {d[lev]['count']} = {d[lev]['share']:.3f} {ci_s(d[lev]['ci'])}" for lev in LEVELS + ("valid",)))
    d = r["diff_k1_k4_valid"]
    L.append(f"  strict or related, k=1 minus k=4: {d['diff']:+.3f} {ci_s(d['ci'])}")
    return L


def text_o2(r, tag):
    L = [f"O2 {tag}: weighted shares per annotation (ratio estimator, stratified cluster bootstrap)"]
    for a in NAMES:
        d = r[a]
        L.append(f"  {NAMES[a]:16s} sampled {d['sampled']} (tests estimated {d['est_tests']:.0f}, actual {d['actual_tests']}); " + "; ".join(
            f"{lev} {d[lev]['share']:.3f} {ci_s(d[lev]['ci'])}" for lev in LEVELS + ("valid",)))
    return L


def text_o3(r, tag):
    L = [f"O3 {tag}: own-family results among the annotation's sampled tests judged strict or related (and all sampled)"]
    for a in NAMES:
        for sub in ("valid", "all"):
            d = r[a][sub]
            s = (f"  {NAMES[a]:16s} {sub:5s} n {d['n']}: replicated {d['replicated']}, detected {d['detected']}")
            if d["n"]:
                s += (f"; weighted replicated {d['w_replicated']['est']:.3f} {ci_s(d['w_replicated']['ci'])}, detected "
                      f"{d['w_detected']['est']:.3f} {ci_s(d['w_detected']['ci'])}, detected minus replicated "
                      f"{d['w_detected_minus_replicated']['est']:+.3f} {ci_s(d['w_detected_minus_replicated']['ci'])}")
            L.append(s)
        L.append(f"  {'':16s} question (c) holds (replicated < detected among strict or related): {r[a]['holds']}")
    return L


def main():
    assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == PLAN_SHA, "plan changed"
    if (OUT / "oa.txt").exists():
        raise SystemExit("plan OA analysis already run; results/posthoc/OA/oa.txt exists")
    KJ = json.load(open(KEY))
    K = KJ["tests"]
    assert len(K) == 150 and KJ["plan"] == PLAN.name
    FZ = sheet(REC / "FZ/rating_sheet_test_audit_v2_FZ.xlsx", "ratings")
    XY = sheet(REC / "XY/rating_sheet_test_audit_v2_XY.xlsx", "ratings")
    ADJ = sheet(REC / "XL/ADJ_FORM_test_audit_v2_review.xlsx", "adjudication")
    assert set(FZ) == set(XY) == set(K)
    akey = json.load(open(MAIN / "forms/test_audit_v2_internal/adjudication_key.json"))
    assert akey["rater_letters"] == {"FZ": "A", "XY": "B"} and sorted(ADJ) == sorted(akey["tests"])

    # consensus
    CON = {}
    for t in sorted(K):
        f, x = FZ[t], XY[t]
        assert f["abstract"] == x["abstract"] == K[t]["abstract"]
        if f["Q9 OVERALL"] == x["Q9 OVERALL"] and f["Q1 claim"] == x["Q1 claim"]:
            assert t not in ADJ
            CON[t] = dict(Q1=f["Q1 claim"], Q9=f["Q9 OVERALL"], how="agreed")
        else:
            a = ADJ[t]
            assert (a["A Q9"], a["B Q9"], a["A Q1"], a["B Q1"]) == (f["Q9 OVERALL"], x["Q9 OVERALL"], f["Q1 claim"], x["Q1 claim"])
            CON[t] = dict(Q1=a["ADJ Q1 claim"], Q9=a["ADJ Q9 OVERALL"], how="adjudicated", Q10_adj=codes(a["ADJ Q10 reasons"]))
    assert {t for t in CON if CON[t]["how"] == "adjudicated"} == set(ADJ)
    assert all(CON[t]["Q9"] in LEVELS and CON[t]["Q1"] in ("yes", "no") for t in CON)

    # records of the four annotations; each sampled test is compiled by exactly its listed annotations
    REC_ = {name: records(label, run) for name, label, run in RO.ANN}
    for t, v in K.items():
        have = {a for a in NAMES if v["test_key"] in REC_[a]["ev"]}
        assert have == set(v["annotations"]) and len(have) == v["k"], t
    U = set().union(*(REC_[a]["ev"] for a in NAMES))
    assert len(U) == 574

    # ensemble keys -> plan-MA consensus Q9 of every MA claim with that key
    De = A.load("confirm_ensemble_v1")
    CLe = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
    mc = json.load(open(MAIN / "results/posthoc/MA/mapping_consensus.json"))["tests"]
    mkey = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
    ma_by_claim = {mkey[t]["claim_id"]: v["Q9"] for t, v in mc.items()}
    r2e, mee = De["fam"]["F-R2"]["discovered"], De["fam"]["F-ME"]["discovered"]
    ens_ma = defaultdict(list)
    for c in sorted(r2e):
        if c in mee:
            ens_ma[tkey(CLe[c])].append(ma_by_claim[c])
    assert sum(map(len, ens_ma.values())) == 281 and len(ens_ma) == 272
    assert sum(k in ens_ma for k in U) == 232

    Dz = Design(K, KJ["frame"], KJ["strata"])
    rat = {"consensus": {t: CON[t]["Q9"] for t in K}, "F.Z. alone (S1)": {t: FZ[t]["Q9 OVERALL"] for t in K},
           "X.Y. alone (S2)": {t: XY[t]["Q9 OVERALL"] for t in K}}
    J = dict(plan=PLAN.name, plan_sha256=PLAN_SHA, n_tests=len(K), n_abstracts=len({K[t]["abstract"] for t in K}),
             consensus_how=dict(Counter(CON[t]["how"] for t in K)), consensus_Q9=dict(Counter(CON[t]["Q9"] for t in K)),
             consensus_Q1=dict(Counter(CON[t]["Q1"] for t in K)))
    L = ["POST HOC OA - human audit of the tests compiled under the four single-model annotations",
         f"plan {PLAN.name} (sha256 {PLAN_SHA[:8]}...), amendments OA-A1, OA-A2; aggregates only", "",
         f"sample {len(K)} tests, {J['n_abstracts']} abstracts; strata {KJ['strata']} of frame {KJ['frame']}",
         f"consensus: {J['consensus_how']}; Q9 {J['consensus_Q9']}; Q1 {J['consensus_Q1']}", ""]
    for tag, R_ in rat.items():
        J[f"O1 {tag}"] = r1 = o1(K, R_)
        J[f"O2 {tag}"] = r2 = o2(Dz, K, R_, REC_)
        J[f"O3 {tag}"] = r3 = o3(Dz, K, R_, REC_)
        L += text_o1(r1, tag) + [""] + text_o2(r2, tag) + [""] + text_o3(r3, tag) + [""]
        if tag == "consensus":
            mq = json.load(open(MAIN / "results/posthoc/MA/mapping_consensus.json"))["Q9"]
            n = sum(mq.values())
            L.append("  ensemble annotation, plan MA consensus (281 paired claims): " +
                     "; ".join(f"{lev} {cp(mq[lev], n)}" for lev in LEVELS) + f"; strict or related "
                     f"{cp(mq['strict'] + mq['related'], n)}")
            # added, not in the plan
            add = {}
            for nm, m in (("whole k = 1 stratum (313 tests)", {t: float(K[t]["k"] == 1) for t in K}),
                          ("all 574 tests", {t: 1.0 for t in K})):
                y = {t: float(R_[t] in VALID) for t in K}
                pt, ci = Dz.boot(y, m)
                add[nm] = dict(est_tests=Dz.total(m), valid=pt, ci=ci)
                L.append(f"  ADDED, not in the plan: weighted share strict or related, {nm}: {pt:.3f} {ci_s(ci)}")
            J["added_not_in_plan"] = add
            L.append("")

    J["O4"] = r4 = o4(K, FZ, XY, CON, ens_ma)
    L.append("O4 agreement before adjudication, F.Z. vs X.Y. (kappa CI: bootstrap over abstracts)")
    for it, d in r4["items"].items():
        if "kappa" in d:
            ci = d["kappa_ci"]
            L.append(f"  {it:26s} n {d['n']:3d} agree {d['agree']:.3f} kappa {d['kappa']:.2f} {ci_k(ci)}")
        else:
            L.append(f"  {it:26s} n {d['n']:3d} agree {d['agree']:.3f}")
    L.append("  Q9 cross-table (FZ|XY): " + json.dumps(r4["Q9_cross_FZ_by_XY"]))
    v = r4["vs_MA"]
    L.append(f"  consensus vs plan-MA consensus: {v['tests']} sampled tests have an ensemble key (by k {v['by_k']}); "
             f"{v['pairs']} test-claim pairs; tests with several MA claims {v['tests_with_several_MA_claims']}, of which "
             f"MA claims differ {v['tests_whose_MA_claims_differ']}; agree {v['agree']:.3f}, kappa {v['kappa']:.2f} "
             f"{ci_k(v['kappa_ci'])}; strict or related: OA {v['valid_OA']}, MA {v['valid_MA']}")
    L.append("  cross-table (OA|MA): " + json.dumps(v["cross_OA_by_MA"]))
    L.append("")

    J["O5"] = r5 = o5(K, FZ, XY, CON)
    L.append("O5 Q10 reason codes by k (per rater, as plan MA; count of tests with the code) and consensus Q1 = no")
    for k in (1, 2, 3, 4):
        d = r5[k]
        L.append(f"  k={k} n {d['n']}: Q1 = no {cp(d['Q1_no'], d['n'])}")
        for nm in ("FZ", "XY"):
            L.append(f"     {nm}: " + ", ".join(f"{x} {d[nm][x]}" for x in REASONS))
        L.append(f"     adjudicated tests {d['adjudicated_tests']}; adjudicator codes {d['adjudicator']}")
    L.append(f"  all: Q1 = no {cp(r5['all']['Q1_no'], r5['all']['n'])}")
    L.append("")

    J["O6"] = r6 = o6(K, CON, REC_)
    L.append(f"O6 records only: for each sampled test with k < 4 ({r6['n_tests']}) and each annotation that did not compile "
             f"it ({r6['n_pairs']} pairs): another paired test from the same abstract in the same modifier family, in "
             f"other families only, or none; by consensus Q1")
    L.append("  pairs: " + json.dumps(r6["pairs"]))
    L.append("  tests (closest category over the non-compiling annotations): " + json.dumps(r6["tests_best"]))
    L.append("")

    d = J["O1 consensus"]["diff_k1_k4_valid"]
    lower = d["diff"] < 0 and d["ci"][1] < 0
    k1 = J["O1 consensus"][1]
    L.append("READING (plan section 8)")
    L.append(f"  (a) strict or related, k=1 {k1['valid']['share']:.3f} vs k=4 {J['O1 consensus'][4]['valid']['share']:.3f}; "
             f"difference {d['diff']:+.3f} {ci_s(d['ci'])} -> " +
             (f"tests compiled under one model only were less often tests of their claims; no claim in the abstract "
              f"(Q1 = no) among k=1 tests: {cp(r5[1]['Q1_no'], r5[1]['n'])}" if lower else
              "the share was similar whatever the number of models"))
    for a in NAMES:
        r = J["O3 consensus"][a]["valid"]
        L.append(f"  (c) {NAMES[a]:16s} replicated {r['replicated']} vs detected {r['detected']} of {r['n']} -> "
                 f"{'holds' if J['O3 consensus'][a]['holds'] else 'does not hold'}")
    J["reading"] = dict(a_lower=lower, c={a: J["O3 consensus"][a]["holds"] for a in NAMES})

    OUT.mkdir(parents=True, exist_ok=True)
    per = {t: dict(abstract=K[t]["abstract"], k=K[t]["k"], stratum=K[t]["stratum"], Q1=CON[t]["Q1"], Q9=CON[t]["Q9"],
                   how=CON[t]["how"], FZ_Q9=FZ[t]["Q9 OVERALL"], XY_Q9=XY[t]["Q9 OVERALL"]) for t in sorted(K)}
    json.dump(per, open(OUT / "oa_consensus.json", "w"), indent=1)
    json.dump(J, open(OUT / "oa.json", "w"), indent=1, default=float)
    (OUT / "oa.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
