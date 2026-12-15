#!/usr/bin/env python3
"""Addendum A3.3: build run runs/ensemble_v1 in the standard run format (one a<index>.json per corpus abstract).
  AGREE abstracts (ensemble/agree_disagree.json): the relay r2 file content unchanged (runs/full_claude_relay_v1.1_r2),
    plus "source": "agree_relay".
  DISAGREE abstracts: the subagent lines for that index from ensemble/out/batch_<kk>.jsonl (the batch the manifest
    assigns it to), validated with annotate_local.validate (imported), as
    {"a", "pmid", "model": "claude-code-subagent (opus)", "source": "subagent_batch_<kk>", "attempts": [],
     "final": {"lines", "errors", "valid", "retried": false}}.
  Missing (no output file, or no line for the index): no file is written (compile_corpus counts it as 'missing').
  Lines whose "a" is not in that batch are ignored and listed; unparsable lines are listed.
Every abstract is validated; invalid and missing abstracts are counted and listed (an AGREE abstract keeps the relay r2
validity). Writes runs/<run>/_run_meta.json and _build_summary.json. Refuses to overwrite unless --force.
Prints counts only.
usage: build_ensemble.py [--run ensemble_v1] [--out-dir ensemble/out] [--force]"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402

RELAY = "full_claude_relay_v1.1_r2"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ensemble_v1")
    ap.add_argument("--out-dir", default=str(MAIN / "ensemble/out"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    split = json.load(open(MAIN / "ensemble/agree_disagree.json"))
    man = json.load(open(MAIN / "ensemble/batches/manifest.json"))["batches"]
    corpus = {json.loads(x)["a"]: json.loads(x) for x in open(MAIN / "lit/corpus_S1P.jsonl")}
    batch_of = {i: b for b, idx in man.items() for i in idx}
    dis = {d["a"] for d in split["disagree"]}
    assert dis == set(batch_of), "manifest does not match the disagree set"
    run = MAIN / "runs" / a.run
    if run.exists():
        if not a.force:
            raise SystemExit(f"{run} exists; use --force to rebuild")
        shutil.rmtree(run)
    run.mkdir(parents=True)
    out_dir = Path(a.out_dir)
    lines_by, file_problems, out_hashes = {}, [], {}
    for b, idx in man.items():
        f = out_dir / f"{b}.jsonl"
        if not f.exists():
            file_problems.append(f"{b}: output file missing")
            continue
        out_hashes[b] = sha(f)
        for n, line in enumerate(open(f, encoding="utf-8"), start=1):
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                file_problems.append(f"{b} line {n}: not valid JSON")
                continue
            if not isinstance(o, dict) or not isinstance(o.get("a"), int):
                file_problems.append(f"{b} line {n}: no integer 'a'")
                continue
            if o["a"] not in idx:
                file_problems.append(f"{b} line {n}: a={o['a']} not in this batch (ignored)")
                continue
            lines_by.setdefault(o["a"], []).append(o)
    st, invalid, missing = Counter(), [], []
    for i in sorted(corpus):
        rec = corpus[i]
        if i not in dis:
            d = json.load(open(MAIN / "runs" / RELAY / f"a{i:05d}.json"))
            d["source"] = "agree_relay"
            st["agree_relay"] += 1
            if not d["final"].get("valid"):
                invalid.append(dict(a=i, source="agree_relay", errors=d["final"].get("errors", [])[:3]))
        else:
            ls = lines_by.get(i)
            if not ls:
                missing.append(dict(a=i, source=f"subagent_{batch_of[i]}"))
                st["subagent_missing"] += 1
                continue
            errs = al.validate(rec, ls)
            d = {"a": i, "pmid": rec["pmid"], "model": "claude-code-subagent (opus)", "source": f"subagent_{batch_of[i]}",
                 "attempts": [], "final": {"lines": ls, "errors": errs, "valid": not errs, "retried": False}}
            st["subagent_valid" if not errs else "subagent_invalid"] += 1
            if errs:
                invalid.append(dict(a=i, source=d["source"], errors=errs[:3]))
        json.dump(d, open(run / f"a{i:05d}.json", "w"), indent=1, ensure_ascii=False)
    meta = dict(run=a.run, built=time.strftime("%Y-%m-%d %H:%M:%S"), rule="addendum A3.3",
                agree_source=RELAY, script_sha256=sha(__file__), agree_disagree_sha256=sha(MAIN / "ensemble/agree_disagree.json"),
                manifest_sha256=sha(MAIN / "ensemble/batches/manifest.json"), subagent_output_sha256=out_hashes,
                annotate_local_sha256=sha(MAIN / "scripts/annotate_local.py"),
                guideline="GUIDELINE_P4_v1.1.md", guideline_sha256=sha(MAIN / "lit/GUIDELINE_P4_v1.1.md"))
    json.dump(meta, open(run / "_run_meta.json", "w"), indent=1)
    summ = dict(counts=dict(st), invalid=invalid, missing=missing, file_problems=file_problems)
    json.dump(summ, open(run / "_build_summary.json", "w"), indent=1)
    print(f"{a.run}: {dict(st)}; invalid {len(invalid)} {[x['a'] for x in invalid]}; missing {len(missing)}; "
          f"file problems {len(file_problems)}")


if __name__ == "__main__":
    main()
