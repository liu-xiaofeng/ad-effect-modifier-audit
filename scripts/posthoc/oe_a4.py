#!/usr/bin/env python3
"""POST HOC OE-A4 (provenance/posthoc_OE_original_estimates_20261212_AMENDMENTS.txt): the comparison of plan OE without
six claims flagged by a re-read of the source papers (no extraction is changed). oe_analyze.o1 unchanged.
usage: PYTHONPATH=scratch/pylib_openpyxl oe_a4.py"""
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts" / "posthoc"))
sys.path.insert(0, str(MAIN / "scripts" / "audit"))
import oe_analyze as OE  # noqa: E402

OUT = MAIN / "results/posthoc/OE"
FLAG = ("a02136_c2", "a00476_c1", "a02359_c1", "a00198_c1", "a00433_c1", "a01333_c1")


def main():
    recs = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
    rows = [r for r in csv.DictReader(open(OUT / "oe_claims.csv")) if r["conv"] == "True" and r["rho"] not in ("", None) and r["rho_rep"] not in ("", None)]
    two = lambda r: recs[r["claim_id"]]["form"] == "M-sub" and recs[r["claim_id"]]["record"]["readings"]["R2"][0]["mod"]["kind"] != "continuous"  # noqa: E731
    f = lambda rs: OE.o1([(r["paper"], float(r["rho"]), float(r["rho_rep"])) for r in rs])  # noqa: E731
    a, b = f(rows), f([r for r in rows if two(r)])
    assert a["n"] == 128 and abs(a["median_rho_orig"] - 1.44) < 0.005 and abs(a["median_rho_rep"] - 0.23) < 0.005, a
    assert b["n"] == 109 and abs(b["median_rho_orig"] - 1.48) < 0.005 and abs(b["median_rho_rep"] - 0.22) < 0.005, b
    assert all(any(r["claim_id"] == c for r in rows) for c in FLAG)
    J = dict(flagged=list(FLAG), flagged_in_two_group_subset=[c for c in FLAG if any(r["claim_id"] == c and two(r) for r in rows)],
             O1=a, O1_without_flagged=f([r for r in rows if r["claim_id"] not in FLAG]),
             O9b=b, O9b_without_flagged=f([r for r in rows if two(r) and r["claim_id"] not in FLAG]))
    s = lambda d: "%d claims (%d papers): papers %.2f (%.2f to %.2f); cohort tests %.2f (%.2f to %.2f); difference %.2f (%.2f to %.2f); lower in the test %.1f%% (%.1f to %.1f)" % (  # noqa: E731
        d["n"], d["papers"], d["median_rho_orig"], *d["ci_rho_orig"], d["median_rho_rep"], *d["ci_rho_rep"], d["median_diff"], *d["ci_diff"],
        100 * d["share_rep_lt_orig"], 100 * d["ci_share"][0], 100 * d["ci_share"][1])
    L = ["POST HOC OE-A4 (amendments file sha %s). Aggregates only." % open(
        MAIN / "provenance/posthoc_OE_original_estimates_20261212_AMENDMENTS.sha256").read()[:8], "",
         "O1 all: " + s(J["O1"]), "O1 without the six flagged claims: " + s(J["O1_without_flagged"]),
         "O9b two groups in the cohort test: " + s(J["O9b"]),
         "O9b without the flagged claims it contains (%s): " % ", ".join(J["flagged_in_two_group_subset"]) + s(J["O9b_without_flagged"])]
    (OUT / "oe_a4.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(OUT / "oe_a4.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
