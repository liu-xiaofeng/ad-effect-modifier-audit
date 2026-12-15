#!/usr/bin/env python3
"""Addendum A3: FORMAT checker for a subagent's JSON-lines output on one batch (guideline v1.1, section 4).
Checks format only, never content. The rules are those of the production annotators: annotate_local.validate is
IMPORTED (not copied).
  - every non-empty line of <jsonl_file> must be one JSON object with an integer "a";
  - lines are grouped by "a"; every abstract of <batch_file> (its '### a=N' headers) must have >= 1 line;
  - no "a" may appear that is not in the batch;
  - each abstract's lines must pass annotate_local.validate (codes, refs, at most 5 claims, no_claim rules, ...).
Prints the errors per abstract, then 'OK' or 'NOT OK' (exit code 0 / 1).
usage: validate_lines.py <jsonl_file> <batch_file>"""
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: validate_lines.py <jsonl_file> <batch_file>")
    out_f, batch_f = Path(sys.argv[1]), Path(sys.argv[2])
    idx = [int(x) for x in re.findall(r"^### a=(\d+)\s", batch_f.read_text(), flags=re.M)]
    corpus = {}
    for x in open(MAIN / "lit/corpus_S1P.jsonl"):
        r = json.loads(x)
        if r["a"] in idx:
            corpus[r["a"]] = r
    problems, groups = [], {}
    for n, line in enumerate(open(out_f, encoding="utf-8"), start=1):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"file line {n}: not valid JSON ({e.msg})")
            continue
        if not isinstance(o, dict) or not isinstance(o.get("a"), int) or isinstance(o.get("a"), bool):
            problems.append(f"file line {n}: must be one JSON object with an integer \"a\"")
            continue
        groups.setdefault(o["a"], []).append(o)
    extra = sorted(set(groups) - set(idx))
    for a in extra:
        problems.append(f"a={a}: index not in this batch ({len(groups[a])} line(s))")
    n_bad = 0
    for a in idx:
        objs = groups.get(a, [])
        errs = ["no line for this abstract"] if not objs else al.validate(corpus[a], objs)
        if errs:
            n_bad += 1
            print(f"a={a}:")
            for e in errs:
                print(f"  - {e}")
    for p in problems:
        print(p)
    ok = not problems and n_bad == 0
    print(f"{len(idx)} abstracts in batch; {len(groups) - len(extra)} with lines; {n_bad} with errors; "
          f"{len(problems)} file-level problems")
    print("OK" if ok else "NOT OK")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
