"""Descriptive count behind one Results clause (2026-12-07): how often a claim type recurs in the corpus.

Uses the annotated claim list only (public abstracts; no cohort data). Type = (exposure code, outcome code, modifier
family), exactly as CX-2 in cx_claims.py defines the 861 corpus types (forms M-sub, M-cont, U-nodirection; the seven
compiled modifier families). Reports the number of abstracts (paper_id) per type.

usage: cx2_corpus_repeat.py [--claims ensemble_v1] [--out CX_ens]
Output: results/posthoc/<out>/cx2_corpus_repeat.txt
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
FAM7 = {"sex", "apoe4", "amyloid", "clinical_stage", "age", "race_ethnicity", "education_reserve"}
MODF = {"M-sub", "M-cont", "U-nodirection"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="ensemble_v1")
    ap.add_argument("--out", default="CX_ens")
    a = ap.parse_args()
    corp, n = defaultdict(set), 0
    for line in open(MAIN / "claims" / a.claims / "claims.jsonl"):
        c = json.loads(line)
        if c["form"] in MODF and c["family"] in FAM7:
            n += 1
            corp[(c["annotation"]["exposure"], c["annotation"]["outcome"], c["family"])].add(c["paper_id"])
    k = Counter(len(v) for v in corp.values())
    ge3 = sum(v for m, v in k.items() if m >= 3)
    L = [f"claims {a.claims}: {n} claimed modifications in the seven families; {len(corp)} types",
         f"types by number of abstracts: 1 -> {k[1]} ({100 * k[1] / len(corp):.1f}%), 2 -> {k[2]}, >=3 -> {ge3}",
         "Used in Results (claim types paragraph): 'two thirds of which appeared in a single abstract'."]
    out = MAIN / "results" / "posthoc" / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "cx2_corpus_repeat.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
