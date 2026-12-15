#!/usr/bin/env python3
"""POST HOC SN (provenance/posthoc_SN_prescreen_recall_20261212.txt, sha 404bee9e...): how many testable effect-modifier
claims the prescreen left out. Analyses N1-N6 of the plan; stratified bootstrap within the sampling strata (2,000
resamples, seed 20261121).

Indicators per abstract (scripts/safeguard_select.py indicators(), imported unchanged, as for every earlier P4 kappa):
'any testable claim' and 'any modification claim' (forms M-sub / M-cont / M-null, the indicator of the prespecified
Fig. 1 endpoint T1). An invalid or missing abstract counts as no claim. Inputs: the phase-1 consensus
(claims/screen1_consensus; key forms/screen_check_v1_internal/_KEY_screen_check_v1.json), the ensemble annotation of the
corpus (claims/ensemble_v1, all 2,567 abstracts), the Qwen3.8 pass over the 9,138 prescreen-negative abstracts
(claims/full_q38_neg_v1.1_r2), and, once they exist, the phase-3 consensus (claims/screen3_consensus; key
forms/screen_check_v2_internal/_KEY_screen_check_v2.json) and the N6 confirmation analysis
(confirm/confirm_q38neg_r2/SEALED_A1/analysis.txt).
  N1 recall for 'any testable claim' = 2,567 p_pos / (2,567 p_pos + 9,138 p_neg); p_pos from the 100 sampled positives
     (human consensus) and, second, from the ensemble over the whole corpus (fixed; only p_neg resampled).
  N2 the same for 'any modification claim'.
  N3 model-assisted count of prescreen-negative abstracts with a testable claim: (abstracts with a Qwen3.8-testable claim)
     x (share confirmed by the phase-3 consensus among the model-testable abstracts outside the phase-1 sample) + (the
     other abstracts) x (share with a human testable claim among the phase-1 negatives without a model-testable claim);
     recall recomputed. Strata resampled: the 100 positives, the phase-3 model-testable abstracts, the phase-1 negatives
     without a model-testable claim.
  N4 Cohen's kappa of Qwen3.8 against the consensus on the 600 phase-1 negatives (safeguard_select.kap_ci).
  N5 the testable claims of prescreen-negative abstracts in the human consensus (phase 1, and phase 3 when available) and
     in the Qwen3.8 pass, against the testable claims of the corpus (ensemble): family, form, evidence, imaging modality
     (fixed here: PET if the exposure or outcome code contains '_pet', MRI if it starts with 'mri_', both, or none), year;
     and why the prescreen missed each abstract, with the frozen patterns of pilot/scripts/prescreen.py (imported
     unchanged; code check: screen() returns no family for every such abstract): no modifier term in any sentence; no
     modification wording in any sentence; or both present but never in one sentence (wording outside the patterns).
  Amendment SN-A1 (2026-12-13, before N3 existed): N3 also with p_pos from the ensemble over the corpus, as N1.
  N6 the E1 and E3 lines of the confirmation analysis of the Qwen3.8 claim list, if run (80 paired claims >= 30).
Aggregates only. usage: sn_analyze.py"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN.parent / "pilot/scripts"))
import safeguard_select as SS  # noqa: E402
import prescreen as PS  # noqa: E402  (frozen prescreen patterns, read only)

SEED, B = 20261121, 2000
NP, NN = 2567, 9138
OUT = MAIN / "results/posthoc/SN"
CL = MAIN / "claims"


def recall(pp, pn):
    d = NP * pp + NN * pn
    return NP * pp / d if d > 0 else float("nan")


def boot(strata, stat, seed=SEED, nb=B):
    """strata: list of 1-d arrays (resampled separately); stat(list of arrays) -> float."""
    rng = np.random.default_rng(seed)
    pt = stat(strata)
    bs = [stat([s[rng.integers(0, len(s), len(s))] if len(s) else s for s in strata]) for _ in range(nb)]
    bs = np.array([b for b in bs if np.isfinite(b)])
    return pt, (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) else (float("nan"),) * 2


def cp(k, n):
    lo, hi = SS.AP.cp(k, n) if hasattr(SS.AP, "cp") else (float("nan"), float("nan"))
    return dict(k=int(k), n=int(n), share=k / n if n else float("nan"), cp=[float(lo), float(hi)])


def modality(c):
    x, y = c["annotation"].get("exposure") or "", c["annotation"].get("outcome") or ""
    pet, mri = "_pet" in x or "_pet" in y, x.startswith("mri_") or y.startswith("mri_")
    return "PET and MRI" if pet and mri else "PET" if pet else "MRI" if mri else "none"


def describe(claims, years):
    t = [c for c in claims if c.get("testable")]
    return dict(n=len(t), abstracts=len({c["a"] for c in t}), family=dict(Counter(c["family"] for c in t).most_common()),
                form=dict(Counter(c["form"] for c in t).most_common()), evidence=dict(Counter(c["evidence"] for c in t).most_common()),
                modality=dict(Counter(modality(c) for c in t).most_common()),
                year=dict(sorted(Counter(years.get(c["a"]) for c in t).items(), key=lambda kv: (kv[0] is None, kv[0] or 0))))


def why_missed(pmids, rec_by_pmid):
    out, check = Counter(), 0
    for p in pmids:
        r = rec_by_pmid[p]
        fams, _ = PS.screen(r)
        check += bool(fams)
        texts = [r["title"]] + [s["text"] for s in r["sections"]]
        sents = [s.lower() for t in texts for s in PS.sentences(t)]
        anymod = any(rx.search(s) for s in sents for rx in PS.MODVAR.values())
        anylang = any(rx.search(s) for s in sents for rx in PS.LANG.values())
        out["no modifier term" if not anymod else "no modification wording" if not anylang else "terms never in one sentence"] += 1
    assert check == 0, f"{check} abstracts are prescreen-positive under the frozen patterns"
    return dict(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J, L = {}, ["POST HOC SN (plan sha 404bee9e). Stratified bootstrap, 2,000 resamples, seed 20261121. Aggregates only.", ""]
    k1 = json.load(open(MAIN / "forms/screen_check_v1_internal/_KEY_screen_check_v1.json"))["items"]
    pos = [d["corpus_a"] for d in k1 if d["status"] == "pos"]
    neg = [d["corpus_a"] for d in k1 if d["status"] == "neg"]
    assert len(pos) == 100 and len(neg) == 600
    st = json.load(open(MAIN / "forms/screen_check_v1_consensus/consensus_status.json"))["status"]
    assert all(s in ("completed_consensus", "prefill_agreed") for s in st.values()) and len(st) == 700
    tH, mH = SS.indicators(CL / "screen1_consensus", pos + neg)
    corpus_a = [json.loads(x)["a"] for x in open(MAIN / "lit/corpus_S1P.jsonl")]
    tE, mE = SS.indicators(CL / "ensemble_v1", corpus_a)
    neg_all = [json.loads(x)["a"] for x in open(MAIN / "lit/corpus_S1N.jsonl")]
    tQ, mQ = SS.indicators(CL / "full_q38_neg_v1.1_r2", neg_all)
    assert len(corpus_a) == NP and len(neg_all) == NN

    # N1 / N2
    for name, ind, indE in (("N1 any testable claim", tH, tE), ("N2 any modification claim", mH, mE)):
        P, N = np.array([ind[a] for a in pos], float), np.array([ind[a] for a in neg], float)
        ppE = float(np.mean([indE[a] for a in corpus_a]))
        r1, c1 = boot([P, N], lambda s: recall(s[0].mean(), s[1].mean()))
        r2, c2 = boot([N], lambda s: recall(ppE, s[0].mean()))
        J[name] = dict(p_pos=cp(P.sum(), len(P)), p_neg=cp(N.sum(), len(N)), recall_human=[r1, *c1],
                       p_pos_ensemble=ppE, recall_ensemble_pos=[r2, *c2],
                       implied_negative_abstracts=NN * float(N.mean()), implied_positive_abstracts=NP * float(P.mean()))
        L += [f"{name}: p_pos {int(P.sum())}/100 = {P.mean():.3f}; p_neg {int(N.sum())}/600 = {N.mean():.4f}; "
              f"recall {r1:.3f} [{c1[0]:.3f}, {c1[1]:.3f}]; with p_pos from the ensemble over the corpus ({ppE:.3f}): "
              f"{r2:.3f} [{c2[0]:.3f}, {c2[1]:.3f}]; implied abstracts with the property: corpus {NP * P.mean():.0f}, "
              f"prescreen-negative {NN * N.mean():.0f}"]

    # N4
    J["N4"] = {}
    for name, iq, ih in (("testable", tQ, tH), ("modification", mQ, mH)):
        x, y = [ih[a] for a in neg], [iq[a] for a in neg]
        k = SS.kap_ci(x, y)
        tab = Counter(zip(x, y))
        J["N4"][name] = dict(kappa=list(k), human_yes=sum(x), model_yes=sum(y), both=tab[(1, 1)], human_only=tab[(1, 0)],
                             model_only=tab[(0, 1)], neither=tab[(0, 0)])
        L.append(f"N4 {name}: kappa {k[0]:.3f} [{k[1]:.3f}, {k[2]:.3f}] on the 600 phase-1 negatives; human {sum(x)}, "
                 f"Qwen3.8 {sum(y)}, both {tab[(1, 1)]}, human only {tab[(1, 0)]}, model only {tab[(0, 1)]}")
    nq = sum(tQ.values())
    J["N4"]["qwen_testable_abstracts_all_negatives"] = nq
    L.append(f"   Qwen3.8 testable abstracts among all {NN} prescreen-negative abstracts: {nq}")

    # N3
    p3 = CL / "screen3_consensus"
    k2 = json.load(open(MAIN / "forms/screen_check_v2_internal/_KEY_screen_check_v2.json"))["items"]
    mt = [d["corpus_a"] for d in k2 if d["selection"] == "model_testable"]
    fill = [d["corpus_a"] for d in k2 if d["selection"] == "filler"]
    if p3.exists():
        t3, m3 = SS.indicators(p3, mt + fill)
        P = np.array([tH[a] for a in pos], float)
        C3 = np.array([t3[a] for a in mt], float)
        R1 = np.array([tH[a] for a in neg if not tQ[a]], float)
        n_other = NN - nq
        est = lambda s: nq * s[1].mean() + n_other * s[2].mean()  # noqa: E731
        e, ec = boot([P, C3, R1], est)
        r, rc = boot([P, C3, R1], lambda s: recall(s[0].mean(), est(s) / NN))
        ppE = float(np.mean([tE[a] for a in corpus_a]))                    # amendment SN-A1: second p_pos variant
        rE, rEc = boot([P, C3, R1], lambda s: recall(ppE, est(s) / NN))
        F = np.array([t3[a] for a in fill], float)
        J["N3"] = dict(model_testable_abstracts=nq, confirmed=cp(C3.sum(), len(C3)), others=n_other,
                       share_others=cp(R1.sum(), len(R1)), estimate=[e, *ec], recall=[r, *rc],
                       recall_ensemble_pos=[rE, *rEc], fillers_with_human_testable=cp(F.sum(), len(F)))
        L.append(f"N3: Qwen3.8-testable abstracts {nq}; confirmed by people {int(C3.sum())}/{len(C3)}; others {n_other} with "
                 f"human share {int(R1.sum())}/{len(R1)}; estimated prescreen-negative abstracts with a testable claim "
                 f"{e:.0f} [{ec[0]:.0f}, {ec[1]:.0f}]; recall {r:.3f} [{rc[0]:.3f}, {rc[1]:.3f}], with p_pos from the ensemble "
                 f"{rE:.3f} [{rEc[0]:.3f}, {rEc[1]:.3f}] (SN-A1); fillers with a human "
                 f"testable claim {int(F.sum())}/{len(F)}")
    else:
        J["N3"] = "pending: phase-3 consensus not yet available"
        L.append("N3: pending (phase-3 consensus not yet available)")

    # N5
    years = {}
    for f in ("lit/corpus_S1P.jsonl", "lit/corpus_S1N.jsonl"):
        for x in open(MAIN / f):
            d = json.loads(x)
            years[d["a"]] = d.get("year")
    load = lambda run: [json.loads(x) for x in open(CL / run / "claims.jsonl")]  # noqa: E731
    negset = set(neg_all)
    hum = [c for c in load("screen1_consensus") if c["a"] in negset]
    if p3.exists():
        hum += [c for c in load("screen3_consensus") if c["a"] in set(mt + fill)]
    J["N5"] = dict(human_negatives=describe(hum, years), qwen_negatives=describe(load("full_q38_neg_v1.1_r2"), years),
                   corpus_ensemble=describe(load("ensemble_v1"), years))
    a2p = {}
    for x in open(MAIN / "lit/corpus_S1N.jsonl"):
        d = json.loads(x)
        a2p[d["a"]] = str(d["pmid"])
    need = {a2p[c["a"]] for c in hum + load("full_q38_neg_v1.1_r2") if c.get("testable")}
    recs = {}
    for x in open(MAIN.parent / "pilot/lit/abstracts_P4.jsonl"):
        d = json.loads(x)
        if str(d["pmid"]) in need:
            recs[str(d["pmid"])] = d
    assert need <= set(recs)
    J["N5"]["why_missed_human"] = why_missed(sorted({a2p[c["a"]] for c in hum if c.get("testable")}), recs)
    J["N5"]["why_missed_qwen"] = why_missed(sorted({a2p[c["a"]] for c in load("full_q38_neg_v1.1_r2") if c.get("testable")}), recs)
    for k in ("human_negatives", "qwen_negatives", "corpus_ensemble"):
        d = J["N5"][k]
        L.append(f"N5 {k}: {d['n']} testable claims in {d['abstracts']} abstracts; family {d['family']}; form {d['form']}; "
                 f"evidence {d['evidence']}; modality {d['modality']}")
    L.append(f"N5 why the prescreen missed (abstracts): human {J['N5']['why_missed_human']}; Qwen3.8 {J['N5']['why_missed_qwen']} "
             f"(code check: the frozen prescreen returns no family for any of them)")

    # N6
    an = MAIN / "confirm/confirm_q38neg_r2/SEALED_A1/analysis.txt"
    if an.exists():
        lines = [x for x in an.read_text().splitlines() if x.startswith(("E1 PRIMARY", "E3 paired", "E3 verdicts R2", "E3 verdicts ME"))]
        J["N6"] = lines
        L += ["N6 (confirmation of the Qwen3.8 claim list, descriptive):"] + ["   " + x for x in lines]
    else:
        J["N6"] = "pending"
        L.append("N6: pending")
    (OUT / "sn.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "sn.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
