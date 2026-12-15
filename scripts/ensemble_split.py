#!/usr/bin/env python3
"""Addendum A3.2: split the corpus into AGREE / DISAGREE abstracts across the three r2 annotators (strict compile).
Structural only: compiled claim lists, no confirmation result. Public abstracts only.

Inputs: claims/full_claude_relay_v1.1_r2, claims/full_q38_v1.1_r2, claims/full_gemma4_v1.1_r2 (claims.jsonl; strict
grammar checked in summary.json); lit/corpus_S1P.jsonl (the abstract indices).
Per abstract and annotator (an abstract without compiled claim lines, e.g. invalid or no_claim, gives 'no' and the
empty set):
  (i)  'any seven-family modification claim': >= 1 claim line with family in compile_corpus.FAM7 and form in
       compile_corpus.MOD_FORMS (M-sub / M-cont / M-null);
  (ii) the SET of testable claim keys (claims with testable true): key = (family, form, annotation exposure code,
       annotation outcome code, normalised stronger_in, xy_direction); normalised stronger_in = lower-case with only
       [a-z0-9ε+-] kept.
The abstract AGREES when all three annotators give the same (i) AND the same (ii) set; otherwise it DISAGREES, with the
reason (i), (ii) or both.
Outputs: ensemble/agree_disagree.json (disagreeing indices with reasons; agreeing indices; counts; input hashes);
ensemble/batches/batch_<kk>.txt (A3.3: disagreeing abstracts shuffled with seed 20261121, at most 40 per batch, each
abstract exactly its corpus block, nothing else) and ensemble/batches/manifest.json (batch -> indices).
usage: ensemble_split.py"""
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import compile_corpus as cc  # noqa: E402  (FAM7, MOD_FORMS)

SEED, BATCH = 20261121, 40
RUNS = {"relay": "full_claude_relay_v1.1_r2", "qwen": "full_q38_v1.1_r2", "gemma": "full_gemma4_v1.1_r2"}


def norm_si(s):
    return re.sub(r"[^a-z0-9ε+\-]", "", str(s or "").lower())


def per_abstract(run):
    d = MAIN / "claims" / run
    s = json.load(open(d / "summary.json"))
    assert s.get("grammar_file") == "concept_columns_P4.json", f"{run}: not the strict compile"
    mod, keys = Counter(), {}
    for x in open(d / "claims.jsonl"):
        c = json.loads(x)
        a = c["a"]
        if c.get("family") in cc.FAM7 and c.get("form") in cc.MOD_FORMS:
            mod[a] += 1
        if c.get("testable"):
            ann = c.get("annotation") or {}
            keys.setdefault(a, set()).add((c.get("family"), c.get("form"), ann.get("exposure"), ann.get("outcome"),
                                           norm_si(ann.get("stronger_in")), c.get("xy_direction")))
    return mod, keys, hashlib.sha256((d / "claims.jsonl").read_bytes()).hexdigest()


def main():
    A = sorted(json.loads(x)["a"] for x in open(MAIN / "lit/corpus_S1P.jsonl"))
    data = {k: per_abstract(r) for k, r in RUNS.items()}
    dis, agree, st = {}, [], Counter()
    nonempty_agree = 0
    for a in A:
        m = {k: data[k][0][a] > 0 for k in RUNS}
        s = {k: frozenset(data[k][1].get(a, set())) for k in RUNS}
        r1 = len(set(m.values())) > 1
        r2 = len(set(s.values())) > 1
        if r1 or r2:
            dis[a] = "both" if r1 and r2 else ("i" if r1 else "ii")
            st["disagree"] += 1
            st["on_i"] += r1
            st["on_ii"] += r2
            st["both"] += r1 and r2
        else:
            agree.append(a)
            st["agree"] += 1
            nonempty_agree += bool(s["relay"])
    out = MAIN / "ensemble"
    out.mkdir(exist_ok=True)
    res = dict(rule="A3.2 (i) any seven-family modification claim; (ii) set of testable claim keys (family, form, exposure, "
                    "outcome, normalised stronger_in, xy_direction); strict r2 compile",
               runs=RUNS, claims_sha256={k: data[k][2] for k in RUNS},
               counts=dict(abstracts=len(A), agree=st["agree"], disagree=st["disagree"], disagree_on_i=st["on_i"],
                           disagree_on_ii=st["on_ii"], disagree_on_both=st["both"],
                           agree_with_nonempty_testable_set=nonempty_agree),
               disagree=[dict(a=a, reason=r) for a, r in sorted(dis.items())], agree=agree,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    json.dump(res, open(out / "agree_disagree.json", "w"), indent=1)
    print(json.dumps(res["counts"]))
    # A3.3 batches: disagreeing abstracts shuffled (seed 20261121), consecutive chunks of at most 40; each abstract is
    # exactly its corpus 'block' (index header, title, year, numbered sentences), blocks separated by one blank line.
    blocks = {json.loads(x)["a"]: json.loads(x)["block"] for x in open(MAIN / "lit/corpus_S1P.jsonl")}
    order = sorted(dis)
    random.Random(SEED).shuffle(order)
    bdir = out / "batches"
    if bdir.exists():
        for f in bdir.glob("batch_*.txt"):
            f.unlink()
    bdir.mkdir(exist_ok=True)
    manifest = {}
    for k in range(0, len(order), BATCH):
        name = f"batch_{k // BATCH + 1:02d}"
        part = order[k:k + BATCH]
        (bdir / f"{name}.txt").write_text("\n\n".join(blocks[a] for a in part) + "\n")
        manifest[name] = part
    json.dump(dict(seed=SEED, max_per_batch=BATCH, n_abstracts=len(order), n_batches=len(manifest), batches=manifest),
              open(bdir / "manifest.json", "w"), indent=1)
    print(f"batches: {len(manifest)} ({', '.join(str(len(v)) for v in manifest.values())})")


if __name__ == "__main__":
    main()
