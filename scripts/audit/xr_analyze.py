#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan XR step 5 (provenance/posthoc_XR_external_rater_20261211.txt).
The external rater (not an author) against the authors' consensus on 80 audited tests: X1 Q9 three levels, X2 strict or
related vs not a test, X3 both within each frame (A = plan MA tests, B = plan OA single-model tests), X4 share strict or
related, rater minus consensus, X5 Q1 against the plan OA consensus (frame B). Percent agreement and Cohen's kappa;
percentile bootstrap over abstracts (2,000 resamples, seed 20261121); kappa and bootstrap functions of
scripts/audit/agree_mapping.py, imported unchanged. Code check first: the kit columns of the returned sheet equal the
issued sheet. Reads the returned sheet, the kit key and the two consensus files only (no test result). Aggregates only.
usage: PYTHONPATH=scratch/pylib_openpyxl xr_analyze.py"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts" / "audit"))
import agree_mapping as AG  # noqa: E402

SHEET = MAIN / "forms/rating_sheet_external_check_v1_<rater>.xlsx"
ISSUED = MAIN / "forms/external_check_v1/rating_sheet_external_check_v1.xlsx"
KEY = MAIN / "forms/external_check_v1_internal/external_check_v1_key.json"
OUT = MAIN / "results/posthoc/XR"
KIT_COLS = ("claim", "abstract", "batch", "record from", "exposure X", "outcome Y", "modifier M", "direction of X-Y",
            "modification tested", "population", "test cohorts", "own cohort left out")


def block(a, b, g):
    a, b = list(a), list(b)
    return dict(n=len(a), agree=float(np.mean(np.array(a) == np.array(b))), agree_ci=AG.boot(a, b, g, lambda x, y: float(np.mean(x == y))),
                kappa=AG.kappa(a, b), kappa_ci=AG.boot(a, b, g, AG.kappa), rater=dict(Counter(a)), consensus=dict(Counter(b)))


def main():
    K = json.load(open(KEY))["tests"]
    R, I = AG.load(SHEET), AG.load(ISSUED)
    assert set(R) == set(I) == set(K) and len(R) == 80
    changed = sum(1 for t in R for c in KIT_COLS if R[t][c] != I[t][c])
    MA = json.load(open(MAIN / "results/posthoc/MA/mapping_consensus.json"))["tests"]
    OA = json.load(open(MAIN / "results/posthoc/OA/oa_consensus.json"))
    con = {t: (MA if K[t]["source"] == "MA" else OA)[K[t]["old_id"]] for t in K}
    ids = sorted(R)
    J = dict(n_tests=len(ids), n_abstracts=len({K[t]["abstract"] for t in ids}), kit_cells_changed=changed,
             frames=dict(Counter(K[t]["source"] for t in ids)))
    sr = lambda v: "strict_or_related" if v in ("strict", "related") else "not_a_test"  # noqa: E731
    for tag, sub in (("all", ids), ("frame A (plan MA)", [t for t in ids if K[t]["source"] == "MA"]),
                     ("frame B (plan OA)", [t for t in ids if K[t]["source"] == "OA"])):
        a = [R[t]["Q9 OVERALL"] for t in sub]
        b = [con[t]["Q9"] for t in sub]
        g = [K[t]["abstract"] for t in sub]
        J[f"X1 Q9 {tag}"] = block(a, b, g)
        J[f"X2 SR {tag}"] = block([sr(x) for x in a], [sr(x) for x in b], g)
        J[f"Q9 cross rater|consensus {tag}"] = {f"{x}|{y}": n for (x, y), n in sorted(Counter(zip(a, b)).items())}
        ra = np.array([sr(x) == "strict_or_related" for x in a], float)
        cb = np.array([sr(x) == "strict_or_related" for x in b], float)
        J[f"X4 {tag}"] = dict(rater=[int(ra.sum()), len(sub)], consensus=[int(cb.sum()), len(sub)],
                              diff=float(ra.mean() - cb.mean()), diff_ci=AG.boot(ra, cb, g, lambda x, y: float(x.mean() - y.mean())))
    B = [t for t in ids if K[t]["source"] == "OA"]
    J["X5 Q1 frame B"] = block([R[t]["Q1 claim"] for t in B], [con[t]["Q1"] for t in B], [K[t]["abstract"] for t in B])
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(J, open(OUT / "xr.json", "w"), indent=1)
    f2 = lambda ci: f"{ci[0]:.2f} to {ci[1]:.2f}" if ci[0] is not None else "n/a"  # noqa: E731
    L = [f"POST HOC XR - external rater vs authors' consensus: {J['n_tests']} tests, {J['n_abstracts']} abstracts, "
         f"frames {J['frames']}; kit cells changed by the rater {changed}", ""]
    for k, d in J.items():
        if k.startswith(("X1", "X2", "X5")):
            L.append(f"{k:32s} n {d['n']:3d}  agree {d['agree']:.3f} ({f2(d['agree_ci'])})  kappa {d['kappa']:.2f} ({f2(d['kappa_ci'])})"
                     f"  rater {d['rater']}  consensus {d['consensus']}")
        elif k.startswith("X4"):
            L.append(f"{k:32s} strict or related: rater {d['rater'][0]}/{d['rater'][1]}, consensus {d['consensus'][0]}/{d['consensus'][1]}; "
                     f"difference {d['diff']:+.3f} ({f2(d['diff_ci'])})")
        elif k.startswith("Q9 cross"):
            L.append(f"{k:32s} {d}")
    (OUT / "xr.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
