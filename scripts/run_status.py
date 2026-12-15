#!/usr/bin/env python3
"""P4 WP2: completion and validity counts of annotation runs. Reads only the per-abstract status fields
(final.valid / final.retried / finish reason); no annotation content is opened for analysis or printed.
usage: run_status.py RUN [RUN ...] [--n 2567]"""
import argparse
import json
from collections import Counter
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=2567)
    a = ap.parse_args()
    for run in a.runs:
        d = MAIN / "runs" / run
        c = Counter()
        for f in d.glob("a*.json"):
            r = json.load(open(f))
            fin = r["final"]
            c["files"] += 1
            c["valid_first_try" if fin["valid"] and not fin["retried"] else
              "valid_after_retry" if fin["valid"] else "invalid_after_retry"] += 1
            c[f"finish_{r['attempts'][-1]['finish']}"] += 1
        print(f"{run}: {c['files']}/{a.n} done; " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()) if k != "files"))


if __name__ == "__main__":
    main()
