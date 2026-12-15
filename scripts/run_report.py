#!/usr/bin/env python3
"""P4 WP2: completion / validity / retry counts, error categories of invalid abstracts, finish reasons, and (relay runs)
token totals and reply model ids. Reads status fields only: final.valid / final.retried / final.errors (validator
messages, with every quoted value masked) / attempts[].finish and usage. No annotation content is read or printed.
usage: run_report.py RUN [RUN ...] [--n 2567]"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]


def cat(e):
    e = re.sub(r"^line \d+: ", "", e)
    e = re.sub(r"'[^']*'", "<v>", e)
    e = re.sub(r"\[[^\]]*\]", "[codes]", e)
    e = re.sub(r"\d+", "N", e)
    return e[:90]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=2567)
    a = ap.parse_args()
    for run in a.runs:
        d = MAIN / "runs" / run
        st, fin_final, fin_all, inv_cat, inv_n = Counter(), Counter(), Counter(), Counter(), 0
        calls = 0
        for f in sorted(d.glob("a*.json")):
            r = json.load(open(f))
            fin = r["final"]
            st["valid_first_try" if fin["valid"] and not fin["retried"] else
               "valid_after_retry" if fin["valid"] else "invalid_after_retry"] += 1
            fin_final[str(r["attempts"][-1].get("finish"))] += 1
            for at in r["attempts"]:
                fin_all[str(at.get("finish"))] += 1
                calls += 1
            if not fin["valid"]:
                inv_n += 1
                for e in set(cat(x) for x in fin["errors"]):
                    inv_cat[e] += 1
        done = sum(st.values())
        print(f"== {run}: {done}/{a.n} abstracts with a result file; {dict(st)}")
        print(f"   finish reason, final attempt: {dict(fin_final)}; all {calls} attempts: {dict(fin_all)}")
        print(f"   invalid abstracts: {inv_n}; error categories (abstracts per category): {dict(inv_cat.most_common())}")
        tj = d / "_tokens.json"
        if tj.exists():
            t = json.load(open(tj))
            print(f"   relay tokens: calls {t.get('calls')}, input {t.get('input_tokens')}, output {t.get('output_tokens')}, "
                  f"cache creation {t.get('cache_creation_input_tokens')}, cache read {t.get('cache_read_input_tokens')}; "
                  f"reply model ids {t.get('reply_model_ids')}")
        el = d / "_errors.log"
        if el.exists():
            ev = [json.loads(x) for x in open(el)]
            print(f"   transport errors logged: {len(ev)} tries; by type {dict(Counter(x['error'] for x in ev))}")


if __name__ == "__main__":
    main()
