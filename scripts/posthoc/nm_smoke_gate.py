#!/usr/bin/env python3
"""Plan NM (provenance/posthoc_NM_newer_model_20261209.txt): format gate on the smoke run of the Qwen4 annotation.

The first N abstracts of the corpus (corpus order, as annotate_local.py --limit takes them) must all have a result file;
the gate passes if at least N - 2 are valid after the retry (final.valid) and no final reply ended at max_tokens
(finish_reason 'length' in the last attempt). Only these counts are read and printed; no annotation content.
Exit code 0 = pass, 2 = fail, 1 = smoke incomplete.
usage: nm_smoke_gate.py <run> [N=40]"""
import json
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]


def main(run, n=40):
    corpus = [json.loads(x)["a"] for x in open(MAIN / "lit/corpus_S1P.jsonl")][:n]
    d = MAIN / "runs" / run
    missing = [a for a in corpus if not (d / f"a{a:05d}.json").exists()]
    if missing:
        print(f"smoke gate: {len(missing)} of the first {n} abstracts have no result file")
        return 1
    valid = cut = retried = 0
    for a in corpus:
        r = json.load(open(d / f"a{a:05d}.json"))
        valid += bool(r["final"].get("valid"))
        retried += len(r["attempts"]) > 1
        cut += r["attempts"][-1].get("finish") == "length"
    ok = valid >= n - 2 and cut == 0
    print(f"smoke gate ({run}, first {n}): valid {valid}, retried {retried}, final reply cut at max_tokens {cut} -> "
          f"{'PASS' if ok else 'FAIL'} (needs valid >= {n - 2} and 0 cut)")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40))
