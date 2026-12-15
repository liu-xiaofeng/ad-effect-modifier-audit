#!/usr/bin/env python3
"""POST HOC MG (provenance/posthoc_MG_magnitude_families_20261214.txt): descriptive tabulations of sealed claim-level
results. MG-1 the estimate of the modification against the estimate of its own main effect, in absolute size (the claims
of Fig. 3c; figdata_claims.build imported unchanged); MG-2 the sealed verdicts of the modification by modifier family,
sex against clinical stage, and the width of the bound. No e-BH is re-run. Aggregates only.
usage: mg_tabulate.py"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "paper" / "figures"))
import figdata_claims as FC  # noqa: E402

OUT = MAIN / "results/posthoc/MG"
ENS = ("ensemble", "confirm_ensemble_v1", "ensemble_v1")
SIX = (("q38", "confirm_q38_r2", "full_q38_v1.1_r2"), ("relay", "confirm_relay_r2", "full_claude_relay_v1.1_r2"),
       ("gemma", "confirm_gemma_r2", "full_gemma4_v1.1_r2"), ("q4", "confirm_q4_r2", "full_q4_v1.1_r2"),
       ("gem4", "confirm_gem4_r2", "full_gem4_v1.1_r2"), ("gpt6", "confirm_gpt6_r2", "full_gpt6_codex_v1.1_r2"))
VER = ("replicated", "bounded_small", "inconclusive")
B, SEED = 2000, 20261214


def load(label, claims):
    base = MAIN / "confirm" / label
    res = {r["claim_id"]: r for r in map(json.loads, open(base / "SEALED/claims_results.jsonl"))}
    fv = json.load(open(base / "SEALED/families_verdicts.json"))
    recs = {}
    for line in open(MAIN / "claims" / claims / "claims.jsonl"):
        c = json.loads(line)
        if c.get("testable"):
            recs[c["claim_id"]] = c
    return res, fv, recs


def pooled_chunks(opt):
    """The chunks that entered a pooled estimate: label -> n (not failed, finite estimate, positive finite SE)."""
    return {t["chunk"]: t["n"] for t in opt["chunks"]
            if not t["failed"] and t["b_std"] is not None and t["se_std"] is not None
            and math.isfinite(t["b_std"]) and math.isfinite(t["se_std"]) and t["se_std"] > 0}


def two_group_same_chunks(cid, res, recs):
    spec = recs[cid]["record"]["readings"]["R2"][0]
    if spec["mod"]["kind"] == "continuous":
        return False
    o = res[cid]["ev"]["R2"]["options"][0]
    m = next(k for k in res[cid]["ev"]["ME"]["options"] if FC.key(k) == FC.key(o))
    return pooled_chunks(o) == pooled_chunks(m)


def share(rows):
    """rows: list of (abs R2, abs ME, pmid)."""
    x = sum(a < b for a, b, _ in rows)
    return x, len(rows), (x / len(rows) if rows else float("nan"))


def boot_share(rows, rng):
    by = {}
    for a, b, p in rows:
        by.setdefault(p, []).append(int(a < b))
    num = np.array([sum(v) for v in by.values()], float)
    den = np.array([len(v) for v in by.values()], float)
    ix = rng.integers(len(by), size=(B, len(by)))
    s = num[ix].sum(1) / den[ix].sum(1)
    return [float(v) for v in np.percentile(s, [2.5, 97.5])], len(by)


def mg1(label, claims, with_sets=False):
    res, fv, recs = load(label, claims)
    rows = [r for r in FC.build(label, claims) if not r["binary"] and r["r2"] is not None and r["me"] is not None]
    a = [(abs(r["r2"][0]), abs(r["me"][0]), r["pmid"]) for r in rows]
    bsel = [two_group_same_chunks(r["claim_id"], res, recs) for r in rows]
    b = [t for t, k in zip(a, bsel) if k]
    out = dict(a=share(a), b=share(b))
    if with_sets:
        out["rows"], out["bsel"], out["ids"] = a, bsel, [r["claim_id"] for r in rows]
        out["direct"] = sum(r["r2"][0] for r in rows) / sum(r["me"][0] for r in rows)
        out["not_continuous"] = sum(recs[r["claim_id"]]["record"]["readings"]["R2"][0]["mod"]["kind"] != "continuous" for r in rows)
    return out, res, fv, recs


def fam_table(res, fv, recs, fams=None):
    ids = [c for c in fv["families"]["F-R2"]["discovered"] if c in fv["families"]["F-ME"]["discovered"]]
    t = {}
    for c in ids:
        f = res[c]["family"]
        if fams is None or f in fams:
            t.setdefault(f, Counter())[fv["verdicts"][c]["R2"]] += 1
    return {f: {v: int(k.get(v, 0)) for v in VER} | {"n": int(sum(k.values()))} for f, k in t.items()}, ids


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    J, L = {}, ["POST HOC MG (plan sha 42174440). Aggregates only.", ""]
    # ------------------------------------------------------------------------------------------------ MG-1
    m, res, fv, recs = mg1(ENS[1], ENS[2], with_sets=True)
    assert m["a"][1] == 252 and abs(m["direct"] - 0.11) < 0.005, (m["a"], m["direct"])     # code check (Fig. 3c, PH-B)
    rows, bsel = m["rows"], m["bsel"]
    # release copy: the plan-MA consensus Q9 of each claim from the released table forms/audit_release/
    # mapping_audit_consensus.csv (results/posthoc/MA/mapping_consensus.json joined to claim ids through the audit key,
    # which is not released; the same values)
    q9 = {r["claim_id"]: r["Q9 OVERALL"]
          for r in csv.DictReader(open(MAIN / "forms/audit_release/mapping_audit_consensus.csv", encoding="utf-8"))}
    q9c = Counter(q9.values())
    csel = [q9.get(c) in ("strict", "related") for c in m["ids"]]
    J["MG-1"] = dict(direct_ratio=m["direct"], audit_Q9=dict(q9c), two_group_modifier_in_a=m["not_continuous"], sets={})
    L.append("MG-1 |R2| < |ME| (ensemble; audit consensus %s): set | smaller / n | share | 95%% CI (papers) | median |R2| | median |ME|" % dict(q9c))
    for tag, sel in (("a all numeric (Fig. 3c)", [True] * len(rows)), ("b two groups, identical chunks", bsel),
                     ("c audited strict or related", csel), ("b and c", [x and y for x, y in zip(bsel, csel)])):
        s = [t for t, k in zip(rows, sel) if k]
        x, n, p = share(s)
        ci, npap = boot_share(s, rng)
        med = [float(np.median([t[0] for t in s])), float(np.median([t[1] for t in s]))]
        J["MG-1"]["sets"][tag] = dict(smaller=x, n=n, share=p, ci95=ci, papers=npap, median_abs_R2=med[0], median_abs_ME=med[1])
        L.append("   %-32s %3d / %3d | %.3f | %.3f to %.3f (%d papers) | %.3f | %.3f" % (tag, x, n, p, ci[0], ci[1], npap, med[0], med[1]))
    L.append("   in set a: %d claims with a modifier that compares two groups; direct ratio %.4f" % (m["not_continuous"], m["direct"]))
    J["MG-1"]["single"] = {}
    L.append("   single-model annotations: set a smaller / n (share) | set b smaller / n (share)")
    for name, label, claims in SIX:
        k, _, _, _ = mg1(label, claims)
        J["MG-1"]["single"][name] = dict(a=dict(zip(("smaller", "n", "share"), k["a"])), b=dict(zip(("smaller", "n", "share"), k["b"])))
        L.append("   %-6s %3d / %3d (%.3f) | %3d / %3d (%.3f)" % ((name,) + k["a"] + k["b"]))
    sa = [v["a"]["share"] for v in J["MG-1"]["single"].values()]
    sb = [v["b"]["share"] for v in J["MG-1"]["single"].values()]
    J["MG-1"]["single_range"] = dict(a=[min(sa), max(sa)], b=[min(sb), max(sb)])
    L += ["   range over the six: set a %.3f to %.3f; set b %.3f to %.3f" % (min(sa), max(sa), min(sb), max(sb)), ""]
    # ------------------------------------------------------------------------------------------------ MG-2
    tab, ids = fam_table(res, fv, recs)
    assert len(ids) == 281
    assert (tab["sex"]["n"], tab["sex"]["replicated"], tab["sex"]["bounded_small"]) == (67, 0, 39), tab["sex"]
    assert (tab["clinical_stage"]["n"], tab["clinical_stage"]["replicated"], tab["clinical_stage"]["bounded_small"]) == (50, 0, 3)
    J["MG-2"] = dict(ensemble=tab)
    L.append("MG-2 sealed R2 verdicts by modifier family (ensemble, 281 paired claims): family | n | replicated / bounded small / inconclusive | share bounded")
    for f, k in sorted(tab.items(), key=lambda z: -z[1]["n"]):
        L.append("   %-18s %3d | %d / %d / %d | %.3f" % (f, k["n"], k["replicated"], k["bounded_small"], k["inconclusive"], k["bounded_small"] / k["n"]))
    # sex against clinical stage: cluster bootstrap over papers
    cl = {}
    for c in ids:
        f = res[c]["family"]
        if f in ("sex", "clinical_stage"):
            d = cl.setdefault(str(recs[c]["pmid"]), np.zeros(4))
            j = 0 if f == "sex" else 2
            d[j] += fv["verdicts"][c]["R2"] == "bounded_small"
            d[j + 1] += 1
    M = np.array(list(cl.values()))
    ix = rng.integers(len(M), size=(B, len(M)))
    S = M[ix].sum(1)
    ok = (S[:, 1] > 0) & (S[:, 3] > 0)
    diff = S[ok, 0] / S[ok, 1] - S[ok, 2] / S[ok, 3]
    obs = tab["sex"]["bounded_small"] / tab["sex"]["n"] - tab["clinical_stage"]["bounded_small"] / tab["clinical_stage"]["n"]
    ci = [float(v) for v in np.percentile(diff, [2.5, 97.5])]
    J["MG-2"]["sex_minus_stage_bounded"] = dict(diff=obs, ci95=ci, papers=len(M), resamples_skipped=int((~ok).sum()))
    L.append("   share bounded small, sex minus clinical stage: %.3f (95%% CI %.3f to %.3f; %d papers; %d resamples skipped)"
             % (obs, ci[0], ci[1], len(M), int((~ok).sum())))
    J["MG-2"]["single"] = {}
    L.append("   single-model annotations: sex n | rep / bounded / inconcl. (share bounded) || clinical stage n | rep / bounded / inconcl. (share bounded)")
    for name, label, claims in SIX:
        r2, f2, c2 = load(label, claims)
        t2, _ = fam_table(r2, f2, c2, fams=("sex", "clinical_stage"))
        J["MG-2"]["single"][name] = t2
        s, k = t2["sex"], t2["clinical_stage"]
        L.append("   %-6s %3d | %d / %d / %d (%.3f) || %3d | %d / %d / %d (%.3f)" % (
            name, s["n"], s["replicated"], s["bounded_small"], s["inconclusive"], s["bounded_small"] / s["n"],
            k["n"], k["replicated"], k["bounded_small"], k["inconclusive"], k["bounded_small"] / k["n"]))
    rs = [v["sex"]["bounded_small"] / v["sex"]["n"] for v in J["MG-2"]["single"].values()]
    rk = [v["clinical_stage"]["bounded_small"] / v["clinical_stage"]["n"] for v in J["MG-2"]["single"].values()]
    J["MG-2"]["single_range"] = dict(sex=[min(rs), max(rs)], clinical_stage=[min(rk), max(rk)])
    L.append("   range over the six: sex %.3f to %.3f; clinical stage %.3f to %.3f" % (min(rs), max(rs), min(rk), max(rk)))
    # width of the bound
    J["MG-2"]["width"] = {}
    L.append("   width of the bound (numeric outcomes, not discovered): family | n | within 0.10 / 0.15 / 0.20 | sealed bounded small")
    for f in ("sex", "clinical_stage"):
        cs = [c for c in ids if res[c]["family"] == f and recs[c]["record"]["readings"]["R2"][0]["y_mode"] != "binary"
              and not fv["families"]["F-R2"]["discovered"][c]]
        w = {}
        for lim in (0.10, 0.15, 0.20):
            k = 0
            for c in cs:
                opts = [o for o in res[c]["ev"]["R2"]["options"] if o["e"] is not None]
                if opts and all(o["std"]["b"] is not None and -lim < o["std"]["lo90"] and o["std"]["hi90"] < lim for o in opts):
                    k += 1
            w["%.2f" % lim] = k
        sealed = sum(fv["verdicts"][c]["R2"] == "bounded_small" for c in cs)
        assert w["0.15"] == sealed, (f, w, sealed)                                                   # code check
        J["MG-2"]["width"][f] = dict(n=len(cs), within=w, sealed_bounded_small=sealed)
        L.append("   %-18s %3d | %d / %d / %d | %d" % (f, len(cs), w["0.10"], w["0.15"], w["0.20"], sealed))
    (OUT / "mg.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "mg.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
