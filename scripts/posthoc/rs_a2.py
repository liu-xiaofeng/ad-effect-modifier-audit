#!/usr/bin/env python3
"""POST HOC RS-A2 (provenance/posthoc_RS_story_tabulations_20261213_AMENDMENTS.txt): which distinct tests replicate under
the six single-model annotations (test key of plan RO, ro_overlap.load unchanged), and the tests compiled under all six
that are a discovery under some but not all of them. Sealed claim-level results only. usage: rs_a2.py"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
import analyze_main_A1 as A  # noqa: E402
import ro_overlap as RO  # noqa: E402

OUT = MAIN / "results/posthoc/RS"
ANN = RO.ANN + (("gem4", "confirm_gem4_r2", "full_gem4_v1.1_r2"), ("gpt6", "confirm_gpt6_r2", "full_gpt6_codex_v1.1_r2"))


def main():
    R = {n: RO.load(label, run) for n, label, run in ANN}
    K = {n: set(R[n]["ev"]) for n in R}
    U, I = set().union(*K.values()), set.intersection(*K.values())
    assert (len(U), len(I)) == (669, 36)                                    # plan NF / RS-5
    depth = {}
    for n, label, _ in ANN:
        fam = A.load(label)["fam"]["F-R2"]
        m, r = len(fam["discovered"]), sum(map(bool, fam["discovered"].values()))
        assert abs(fam["t_depth"] - m / (0.10 * r)) < 1e-6, (n, fam["t_depth"], m, r)
        depth[n] = dict(m=m, discoveries=r, depth=fam["t_depth"])
    disc = {k: [n for n in R if k in K[n] and R[n]["ev"][k]["dR2"]] for k in U}
    D = {k: v for k, v in disc.items() if v}
    by = Counter(len(v) for v in D.values())
    pm = {n: {json.loads(k)[0] for k in K[n]} for n in R}
    PU, PI = set().union(*pm.values()), set.intersection(*pm.values())
    mixed = []
    for k in sorted(I):
        es = {round(R[n]["ev"][k]["eR2"], 6) for n in R}
        assert len(es) == 1, ("a shared test differs in its e-value", k[:60])
        if 0 < len(disc[k]) < len(R):
            mixed.append(dict(pmid=json.loads(k)[0], e=R["q38"]["ev"][k]["eR2"], discovered_under=disc[k]))
    J = dict(tests=len(U), tests_under_all_six=len(I), replicated_in_at_least_one=len(D), replicated_by_number_of_annotations=dict(sorted(by.items())),
             replicated_tests_compiled_under_all_six=sum(1 for k in D if k in I),
             tests_under_all_six_replicated_under_every_annotation=sum(1 for k in I if len(disc[k]) == len(R)),
             papers_union=len(PU), papers_all_six=len(PI), depth=depth, shared_tests_with_mixed_decisions=mixed)
    L = ["POST HOC RS-A2 (amendments file sha %s). Aggregates only." % open(
        MAIN / "provenance/posthoc_RS_story_tabulations_20261213_AMENDMENTS.sha256").read()[:8], "",
         "distinct tests %d; compiled under all six %d; papers with a paired test: %d under at least one annotation, %d under all six" % (
             len(U), len(I), len(PU), len(PI)),
         "(a) distinct tests replicated under at least one annotation: %d; by number of annotations under which they replicate: %s" % (
             len(D), dict(sorted(by.items()))),
         "    of these, compiled under all six: %d; tests compiled under all six that replicate under every annotation: %d" % (
             J["replicated_tests_compiled_under_all_six"], J["tests_under_all_six_replicated_under_every_annotation"]),
         "(b) e-BH depth of F-R2 by annotation: " + "; ".join("%s %d of %d -> %.1f" % (n, d["discoveries"], d["m"], d["depth"]) for n, d in depth.items())]
    for x in mixed:
        L.append("    shared test of PMID %s: e = %.2f under all six; a discovery under %s" % (x["pmid"], x["e"], ", ".join(x["discovered_under"])))
    (OUT / "rs_a2.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "rs_a2.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
