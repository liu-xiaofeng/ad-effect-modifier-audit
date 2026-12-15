#!/usr/bin/env python3
"""POST HOC, NOT PRESPECIFIED: plan NF item 5 (provenance/posthoc_NF_frontier_models_20261211.txt).
The plan RO key over the six single-model annotations (Claude Opus 5.5, Qwen3.8, Gemma 4, Qwen4, Gemini 4, GPT 6),
descriptive counts only: paired claims and distinct tests per annotation, union, intersection, tests by number of
annotations that compiled them, pairwise shared tests, and the code check that a shared test has the same e-values
under every annotation. The loader of scripts/posthoc/ro_overlap.py is imported unchanged (same test key). Plans RO,
RV and OA keep their four-annotation frames; nothing here replaces them. Claim-level sealed results only; aggregates
only.
usage: nf_ro6.py <out dir>"""
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
import ro_overlap as RO  # noqa: E402

ANN = RO.ANN + (("gem4", "confirm_gem4_r2", "full_gem4_v1.1_r2"), ("gpt6", "confirm_gpt6_r2", "full_gpt6_codex_v1.1_r2"))
FOUR = tuple(n for n, _, _ in RO.ANN)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = {name: RO.load(label, run) for name, label, run in ANN}
    K = {n: set(R[n]["ev"]) for n in R}
    L, J = ["POST HOC NF item 5 - plan RO key over six single-model annotations (descriptive counts only)", ""], {}
    for n in R:
        L.append(f"{n:7s} paired claims {R[n]['paired']}; distinct tests {len(K[n])}")
        J[n] = dict(paired=R[n]["paired"], tests=len(K[n]))
    for tag, names in (("four (plan RO frame; reproduces results/posthoc/RO)", FOUR), ("all six (with Gemini 4, GPT 6)", tuple(R))):
        U = set().union(*(K[n] for n in names)); I = set.intersection(*(K[n] for n in names))
        cnt = Counter(sum(k in K[n] for n in names) for k in U)
        diff = sum(1 for k in I if len({(round(R[n]["ev"][k]["eR2"], 6), round(R[n]["ev"][k]["eME"], 6)) for n in names}) > 1)
        L += ["", f"{tag}: union {len(U)}; intersection {len(I)}; tests by number of annotations that compiled them "
                  f"{dict(sorted(cnt.items()))}", f"   shared tests whose e-values differ between annotations: {diff}"]
        J[tag] = dict(union=len(U), intersection=len(I), by_count=dict(sorted(cnt.items())), evalues_differ=diff)
    pw = {f"{a}-{b}": len(K[a] & K[b]) for a, b in combinations(R, 2)}
    L += ["", "pairwise shared tests: " + "; ".join(f"{k} {v}" for k, v in pw.items())]
    J["pairwise"] = pw
    (out / "nf_ro6.txt").write_text("\n".join(L) + "\n"); json.dump(J, open(out / "nf_ro6.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
