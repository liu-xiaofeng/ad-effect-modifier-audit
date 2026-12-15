#!/usr/bin/env python3
"""POST HOC RS-A3 (provenance/posthoc_RS_story_tabulations_20261213_AMENDMENTS.txt): for the distinct tests of the six
single-model annotations (test key of plan RO, ro_overlap.load unchanged), how often a test was compiled against how often
it replicated, and how many tests compiled under at least two annotations have differing decisions. usage: rs_a3.py"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
import ro_overlap as RO  # noqa: E402

OUT = MAIN / "results/posthoc/RS"
ANN = RO.ANN + (("gem4", "confirm_gem4_r2", "full_gem4_v1.1_r2"), ("gpt6", "confirm_gpt6_r2", "full_gpt6_codex_v1.1_r2"))


def main():
    R = {n: RO.load(label, run) for n, label, run in ANN}
    K = {n: set(R[n]["ev"]) for n in R}
    U = set().union(*K.values())
    comp = {k: [n for n in R if k in K[n]] for k in U}
    disc = {k: [n for n in comp[k] if R[n]["ev"][k]["dR2"]] for k in U}
    rep = [k for k in U if disc[k]]
    multi = [k for k in U if len(comp[k]) >= 2]
    assert (len(U), len(rep), len(multi)) == (669, 21, 334), (len(U), len(rep), len(multi))
    tab = Counter((len(comp[k]), len(disc[k])) for k in rep)
    mixed = [k for k in multi if 0 < len(disc[k]) < len(comp[k])]
    J = dict(tests=len(U), replicated_in_at_least_one=len(rep),
             table=[dict(compiled_under=a, replicated_under=b, tests=n) for (a, b), n in sorted(tab.items())],
             replicated_and_compiled_once=sum(n for (a, b), n in tab.items() if a == 1),
             replicated_and_compiled_at_least_twice=sum(n for (a, b), n in tab.items() if a >= 2),
             of_these_replicated_whenever_compiled=sum(n for (a, b), n in tab.items() if a >= 2 and a == b),
             compiled_under_at_least_two=len(multi), same_decision_everywhere=len(multi) - len(mixed), differing_decisions=len(mixed),
             differing_pmids=sorted({json.loads(k)[0] for k in mixed}))
    L = ["POST HOC RS-A3 (amendments file sha %s). Aggregates only." % open(
        MAIN / "provenance/posthoc_RS_story_tabulations_20261213_AMENDMENTS.sha256").read()[:8], "",
         "tests replicated under at least one annotation: %d; (compiled under, replicated under): tests" % len(rep)]
    L += ["   (%d, %d): %d" % (a, b, n) for (a, b), n in sorted(tab.items())]
    L += ["compiled once %d; compiled at least twice %d, of which replicated whenever compiled %d" % (
        J["replicated_and_compiled_once"], J["replicated_and_compiled_at_least_twice"], J["of_these_replicated_whenever_compiled"]),
          "tests compiled under at least two annotations: %d; same decision under every annotation that compiled them: %d; differing: %d (PMID %s)" % (
              len(multi), J["same_decision_everywhere"], len(mixed), ", ".join(J["differing_pmids"]))]
    (OUT / "rs_a3.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "rs_a3.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
