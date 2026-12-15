#!/usr/bin/env python3
"""Descriptive counts for the paired claims (aggregates only; no participant rows are read).

For each of the 281 paired claims of the ensemble annotation: the number of cohorts in which its interaction (R2) was
estimated, the participants in those chunks on the first measure with an estimate, and whether the chunks of R2 and of the paired main
effect (ME) are identical, measure by measure.
usage: desc_tests_per_claim.py <claims_results.jsonl> <figdata_claims.json>
"""
import json
import sys

import numpy as np


def chunks(option):
    return {(c["chunk"], c["n"]) for c in option["chunks"] if not c.get("failed")}


def main(results, figdata):
    ids = {r["claim_id"] for r in json.load(open(figdata))["ensemble"]["rows"]}
    ncoh, npart, differ, first_empty = [], [], [], 0
    for line in open(results):
        c = json.loads(line)
        if c["claim_id"] not in ids:
            continue
        r2, me = c["ev"]["R2"]["options"], c["ev"]["ME"]["options"]
        cohorts = set()
        for o in r2:
            cohorts |= {name.split("|")[0] for name, _ in chunks(o)}
        ncoh.append(len(cohorts))
        sizes = [sum(n for _, n in chunks(o)) for o in r2]
        npart.append(next(n for n in sizes if n > 0))        # first measure with an estimate
        first_empty += sizes[0] == 0
        key = lambda o: (json.dumps(o["x"]), o["y"], o["scale"])
        a, b = {key(o): chunks(o) for o in r2}, {key(o): chunks(o) for o in me}
        if a != b:
            differ.append(c["claim_id"])
    q = lambda v, p: float(np.percentile(v, p))
    print(f"paired claims: {len(ncoh)}")
    print(f"cohorts per claim: median {q(ncoh, 50):g}, range {min(ncoh)}-{max(ncoh)}, one cohort only: {sum(x == 1 for x in ncoh)}")
    print(f"participants per claim (first measure with an estimate): median {q(npart, 50):.0f}, IQR {q(npart, 25):.0f}-{q(npart, 75):.0f}, "
          f"range {min(npart)}-{max(npart)}; claims whose first measure had no estimate: {first_empty}")
    print(f"claims whose R2 and ME chunks differ: {len(differ)} ({', '.join(sorted(differ))})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
