#!/usr/bin/env python3
"""P4 pilot analysis: implements sections 6-8 of provenance/prespecified_P4_pilot.txt.

Written and hashed before any annotation file was opened. Public text only; no person-level data.
usage: analyze_pilot.py   -> results/pilot_summary.txt, results/pilot_claims.csv, results/pilot_by_abstract.csv,
                             results/annotation_repairs.txt
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SEED, B = 20261120, 2000
SIX = ["sex", "apoe4", "race_ethnicity", "age", "education_reserve", "amyloid"]
MOD_FORMS = ["M-sub", "M-cont", "M-null"]
FORMS = MOD_FORMS + ["S-only", "U-nodirection", "U-form", "U-vague"]
EVID = ["interaction_test", "subgroup_contrast", "comparative_unspecified", "null_test", "null_similar", "stratum_only"]
ATTRITION = 203 / 266
AV = json.load(open(ROOT / "grammar/availability_P4.json"))
CONCEPTS = AV["concepts"]
QCODES = set(CONCEPTS) | {"imaging_other", "fluid_other", "treatment", "genetic_other", "neuropathology", "other"}
REPAIRS = []


def cp(k, n, a=0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return (lo, hi)


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in set(x) | set(y))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def sources(cohorts):
    """Bundle cohorts named in the abstract; nothing named at all -> ADNI (engine rule)."""
    if not cohorts:
        return {"ADNI"}, "assumed_ADNI"
    out = set()
    for name in cohorts:
        s = " " + str(name).lower() + " "
        for coh in ("HABS_HD", "ADNI_DOD"):          # longer names first, then removed so 'habs' / 'adni' do not match again
            for al in AV["source_alias"][coh]:
                if al in s:
                    out.add(coh)
                    s = s.replace(al, " ")
        for coh, als in AV["source_alias"].items():
            if coh in ("HABS_HD", "ADNI_DOD"):
                continue
            if any(re.search(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", s) for al in als):
                out.add(coh)
    return out, ("named_bundle" if out else "named_outside_bundle")


def avail(concept, cohort, level):
    v = CONCEPTS.get(concept, {}).get(cohort)
    if v is None:
        return False
    if v == "h":
        return level == "ext"
    return v >= AV["min_n"]


def derive(c):
    form, mod = c.get("form"), c.get("modifier")
    x, y = c.get("exposure"), c.get("outcome")
    c["modification"] = form in MOD_FORMS
    c["six"] = c["modification"] and mod in SIX
    src, how = sources(c.get("cohorts") or [])
    c["sources"], c["source_rule"] = ";".join(sorted(src)), how
    mc = AV["modifier_to_concept"].get(mod)
    need = [x, y, mc]
    for level in ("ext", "counted", "now"):
        ok = []
        if c["six"] and all(n in CONCEPTS for n in need):
            for coh in AV["cohorts"]:
                if coh in src:
                    continue
                lv = "ext" if level == "ext" else "counted"
                if all(avail(n, coh, lv) for n in need):
                    ok.append(coh)
        if level == "now" and not (form == "M-sub" and mod in AV["now_modifiers"]
                                   and all(n in AV["now_concepts"] for n in need)):
            ok = []
        c[f"cohorts_{level}"] = ";".join(ok)
        c[f"testable_{level}"] = bool(ok)
    if c["six"] and not c["testable_ext"]:
        miss = [n for n in (x, y) if n not in CONCEPTS or not any(avail(n, coh, "ext") for coh in AV["cohorts"])]
        c["block"] = ",".join(sorted(set(miss))) if miss else "no single non-source cohort has all three"
    else:
        c["block"] = ""
    return c


def load(batch_ids, valid_a):
    claims, covered = [], Counter()
    for b in batch_ids:
        p = ROOT / f"lit/batches/ann_b{b}.jsonl"
        for i, line in enumerate(open(p), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                REPAIRS.append(f"b{b} line {i}: invalid JSON, line dropped")
                continue
            a = r.get("a")
            if a not in valid_a:
                REPAIRS.append(f"b{b} line {i}: abstract index {a} not in the sample, line dropped")
                continue
            covered[a] += 1
            if "no_claim" in r:
                continue
            if r.get("form") not in FORMS:
                REPAIRS.append(f"b{b} a={a}: form '{r.get('form')}' not in the code list -> U-vague")
                r["form"] = "U-vague"
            for k in ("exposure", "outcome"):
                if r.get(k) not in QCODES:
                    REPAIRS.append(f"b{b} a={a}: {k} code '{r.get(k)}' not in the code list -> other")
                    r[k] = "other"
            if r.get("modifier") not in SIX + ["other"]:
                REPAIRS.append(f"b{b} a={a}: modifier code '{r.get('modifier')}' not in the code list -> other")
                r["modifier"] = "other"
            if r.get("evidence") not in EVID:
                REPAIRS.append(f"b{b} a={a}: evidence code '{r.get('evidence')}' not in the code list (kept as given, counted as unclear)")
            r["batch"] = b
            claims.append(derive(r))
    missing = sorted(set(valid_a) - set(covered))
    if missing:
        REPAIRS.append(f"batches {list(batch_ids)}: abstracts with no line at all (counted as no claim): {missing}")
    return claims


def main():
    smp = json.load(open(ROOT / "lit/sample_P4.json"))
    cell_of = {it["a"]: it["cell"] for it in smp["items"]}
    pool = smp["pool_sizes"]
    main_claims = load(range(1, 9), set(cell_of))
    dbl_map = {d["a"]: d["first_a"] for d in smp["double"]}
    dbl_claims = load([9], set(dbl_map))

    kinds = ["lines", "modification", "six", "testable_ext", "testable_counted", "testable_now", "s_only", "untypable"]
    per = {a: dict.fromkeys(kinds, 0) for a in cell_of}
    for c in main_claims:
        d = per[c["a"]]
        d["lines"] += 1
        d["modification"] += c["modification"]
        d["six"] += c["six"]
        for k in ("testable_ext", "testable_counted", "testable_now"):
            d[k] += c[k]
        d["s_only"] += c["form"] == "S-only"
        d["untypable"] += c["form"].startswith("U-")
    A = pd.DataFrame.from_dict(per, orient="index")
    A["cell"] = pd.Series(cell_of)
    A.index.name = "a"
    A.to_csv(ROOT / "results/pilot_by_abstract.csv")
    C = pd.DataFrame(main_claims)
    keep = ["a", "batch", "ref", "claim", "modifier", "modifier_text", "modifier_type", "exposure", "outcome", "form", "u_reason",
            "stronger_in", "evidence", "cohorts", "sources", "source_rule", "modification", "six", "testable_ext",
            "testable_counted", "testable_now", "cohorts_ext", "block"]
    C["cell"] = C.a.map(cell_of)
    C[[k for k in keep if k in C.columns] + ["cell"]].to_csv(ROOT / "results/pilot_claims.csv", index=False)

    rng = np.random.default_rng(SEED)
    L = []

    def proj(cell, kind):
        v = A.loc[A.cell == cell, kind].to_numpy()
        est = pool[cell] * v.mean()
        bs = np.array([pool[cell] * rng.choice(v, len(v)).mean() for _ in range(B)])
        return est, bs

    L.append("P4 PILOT SUMMARY (model annotation under guideline v0; public abstracts; counts and projections)")
    L.append(f"sample: " + ", ".join(f"{k} {int((A.cell == k).sum())} of {pool[k]}" for k in pool))
    L.append("")
    L.append("1. Per cell: claims in the sample, and projection to the pool (95% bootstrap interval over abstracts)")
    store = {}
    for cell in pool:
        g = A[A.cell == cell]
        L.append(f"  {cell}: abstracts {len(g)}; with >= 1 modification claim {int((g.modification > 0).sum())}; "
                 f"with >= 1 testable (ext) claim {int((g.testable_ext > 0).sum())}")
        for kind in kinds:
            est, bs = proj(cell, kind)
            store[(cell, kind)] = (est, bs)
            L.append(f"     {kind:17s} sample {int(g[kind].sum()):4d}   projected {est:7.0f}  [{np.percentile(bs, 2.5):.0f}, {np.percentile(bs, 97.5):.0f}]")
    L.append("")
    g1, b1 = store[("S1-P", "testable_ext")]
    lo1 = np.percentile(b1, 2.5)
    g2s, b2s = store[("S2-P", "testable_ext")]
    G2, B2 = g1 + g2s, b1 + b2s
    if lo1 >= 80:
        verdict = "PASS (lower bound >= 80): go on with the imaging frame"
    elif g1 >= 80:
        verdict = "MARGINAL (point >= 80, lower bound < 80): go on, add S2 from the start"
    elif G2 >= 80:
        verdict = "S1 alone < 80; with S2 >= 80: go on with both strata"
    elif G2 >= 50:
        verdict = "NARROW (50 <= S1 + S2 < 80): decision goes to the corresponding author"
    else:
        verdict = "STOP (S1 + S2 < 50)"
    L.append("2. GATE (prespecification section 7)")
    L.append(f"  G1 = testable (ext) claims projected in S1-P: {g1:.0f}  [{lo1:.0f}, {np.percentile(b1, 97.5):.0f}]")
    L.append(f"  G2 = S1-P + S2-P: {G2:.0f}  [{np.percentile(B2, 2.5):.0f}, {np.percentile(B2, 97.5):.0f}]")
    L.append(f"  verdict: {verdict}")
    L.append(f"  with the attrition allowance (x {ATTRITION:.2f}): G1 {g1 * ATTRITION:.0f}  [{lo1 * ATTRITION:.0f}, {np.percentile(b1, 97.5) * ATTRITION:.0f}]")
    for kind, lab in (("testable_counted", "counted variables only (no new adapter)"), ("testable_now", "snapshot dictionary and grammar as they are")):
        e, bs = store[("S1-P", kind)]
        L.append(f"  stricter reading, {lab}: {e:.0f}  [{np.percentile(bs, 2.5):.0f}, {np.percentile(bs, 97.5):.0f}]")
    L.append("")

    L.append("3. Claims by form (all claim lines), per cell")
    for cell in pool:
        cc = C[C.cell == cell] if len(C) else C
        L.append(f"  {cell}: " + ", ".join(f"{f} {int((cc.form == f).sum())}" for f in FORMS))
        ur = Counter(cc[cc.form == "U-form"].u_reason.fillna("none"))
        if ur:
            L.append(f"     U-form reasons: {dict(ur)}")
    L.append("")
    L.append("4. Modification claims by modifier (M-sub + M-cont + M-null), per cell; in brackets: testable (ext)")
    for cell in pool:
        cc = C[(C.cell == cell) & C.modification]
        L.append(f"  {cell}: " + ", ".join(f"{m} {int((cc.modifier == m).sum())} [{int(((cc.modifier == m) & cc.testable_ext).sum())}]"
                                           for m in SIX + ["other"]))
    cc = C[(C.cell == "S1-P") & C.testable_ext]
    scale = pool["S1-P"] / int((A.cell == "S1-P").sum())
    L.append("  S1-P projected testable (ext) by modifier: " + ", ".join(f"{m} {scale * int((cc.modifier == m).sum()):.0f}" for m in SIX))
    L.append("")
    L.append("5. What the abstract reports as support, six-family modification claims")
    for cells, lab in ((["S1-P"], "S1-P"), (["S1-P", "S2-P"], "S1-P + S2-P")):
        cc = C[C.cell.isin(cells) & C.six]
        n = len(cc)
        k = int(cc.evidence.isin(["interaction_test", "null_test"]).sum())
        lo, hi = cp(k, n)
        L.append(f"  {lab}: n = {n}; " + ", ".join(f"{e} {int((cc.evidence == e).sum())}" for e in EVID)
                 + f"; interaction or between-group test reported: {k}/{n} = {k / max(n, 1):.2f} [{lo:.2f}, {hi:.2f}]")
        pos = cc[cc.form.isin(["M-sub", "M-cont"])]
        n2, k2 = len(pos), int((pos.evidence == "interaction_test").sum())
        lo, hi = cp(k2, n2)
        L.append(f"     claims that assert a modification (M-sub, M-cont): n = {n2}; with an interaction test in the abstract "
                 f"{k2}/{n2} = {k2 / max(n2, 1):.2f} [{lo:.2f}, {hi:.2f}]; subgroup contrast only {int((pos.evidence == 'subgroup_contrast').sum())}; "
                 f"unspecified {int((pos.evidence == 'comparative_unspecified').sum())}")
    L.append("")
    L.append("6. Testable (ext) claims in S1-P: where they can be tested")
    cc = C[(C.cell == "S1-P") & C.testable_ext]
    if len(cc):
        ncoh = cc.cohorts_ext.str.split(";").map(len)
        L.append(f"  eligible non-source cohorts per claim: median {ncoh.median():.0f} (IQR {ncoh.quantile(.25):.0f}-{ncoh.quantile(.75):.0f}); "
                 f"claims with only one eligible cohort {int((ncoh == 1).sum())}")
        L.append("  claims by eligible cohort: " + str(dict(Counter(x for s in cc.cohorts_ext for x in s.split(";")).most_common())))
        L.append(f"  source rule: {dict(Counter(cc.source_rule))}")
        L.append(f"  of these, testable with counted variables only: {int(cc.testable_counted.sum())}; with the snapshot dictionary and grammar: {int(cc.testable_now.sum())}")
        L.append("  exposure x outcome (top 12): " + str(Counter(zip(cc.exposure, cc.outcome)).most_common(12)))
    cc = C[(C.cell == "S1-P") & C.six & ~C.testable_ext]
    L.append(f"  six-family claims NOT testable (ext): {len(cc)}; blocked by: {dict(Counter(cc.block).most_common(10))}")
    L.append("")
    L.append("7. Prescreen recall (S1-N, 40 abstracts)")
    g = A[A.cell == "S1-N"]
    k = int((g.modification > 0).sum())
    lo, hi = cp(k, len(g))
    L.append(f"  abstracts with >= 1 modification claim: {k}/{len(g)} [{lo:.3f}, {hi:.3f}]; "
             f"compare S1-P: {int((A[A.cell == 'S1-P'].modification > 0).sum())}/{int((A.cell == 'S1-P').sum())}")
    e, bs = store[("S1-N", "testable_ext")]
    L.append(f"  projected testable (ext) claims missed by the prescreen: {e:.0f}  [{np.percentile(bs, 2.5):.0f}, {np.percentile(bs, 97.5):.0f}]")
    L.append("")
    L.append("8. Second annotation (batch 9, 40 S1-P abstracts, a different annotator instance)")
    d2 = defaultdict(lambda: dict(mod=0, six=0, test=0))
    for c in dbl_claims:
        fa = dbl_map[c["a"]]
        d2[fa]["mod"] += c["modification"]
        d2[fa]["six"] += c["six"]
        d2[fa]["test"] += c["testable_ext"]
    firsts = list(dbl_map.values())
    x_any = [int(per[a]["modification"] > 0) for a in firsts]
    y_any = [int(d2[a]["mod"] > 0) for a in firsts]
    x_t = [int(per[a]["testable_ext"] > 0) for a in firsts]
    y_t = [int(d2[a]["test"] > 0) for a in firsts]
    L.append(f"  any modification claim: agreement {np.mean(np.array(x_any) == np.array(y_any)):.2f}, kappa {kappa(x_any, y_any):.2f} "
             f"(first {sum(x_any)}/40, second {sum(y_any)}/40)")
    L.append(f"  any testable (ext) claim: agreement {np.mean(np.array(x_t) == np.array(y_t)):.2f}, kappa {kappa(x_t, y_t):.2f} "
             f"(first {sum(x_t)}/40, second {sum(y_t)}/40)")
    L.append(f"  modification claims in these 40 abstracts: first {sum(per[a]['modification'] for a in firsts)}, second {sum(d2[a]['mod'] for a in firsts)}; "
             f"testable (ext): first {sum(per[a]['testable_ext'] for a in firsts)}, second {sum(d2[a]['test'] for a in firsts)}")
    one1 = {a: [c for c in main_claims if c["a"] == a and c["six"]] for a in firsts}
    one2 = defaultdict(list)
    for c in dbl_claims:
        if c["six"]:
            one2[dbl_map[c["a"]]].append(c)
    both = [a for a in firsts if len(one1[a]) == 1 and len(one2[a]) == 1]
    if both:
        for f in ("modifier", "form", "evidence"):
            L.append(f"  abstracts where both found exactly one six-family claim (n = {len(both)}): same {f} "
                     f"{sum(one1[a][0].get(f) == one2[a][0].get(f) for a in both)}/{len(both)}")
    L.append("")
    L.append(f"9. Format repairs: {len(REPAIRS)} (results/annotation_repairs.txt)")
    (ROOT / "results/annotation_repairs.txt").write_text("\n".join(REPAIRS) + "\n")
    (ROOT / "results/pilot_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
