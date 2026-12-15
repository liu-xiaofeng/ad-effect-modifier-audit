#!/usr/bin/env python3
"""Plan SN (provenance/posthoc_SN_prescreen_recall_20261212.txt): the 9,138 prescreen-negative abstracts of the search
frame (stratum S1, positive false in pilot/lit/prescreen_P4.jsonl) rendered with the corpus code (scripts/build_corpus.py
render, which uses the pilot sentence splitter; imported unchanged) into lit/corpus_S1N.jsonl, with indices a = 10001
onward in PubMed-identifier order (the corpus uses 1..2567). Same record fields as lit/corpus_S1P.jsonl. Public PubMed
abstracts only. Refuses to overwrite.
usage: build_corpus_negatives.py"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
PILOT = MAIN.parent / "pilot"
sys.path.insert(0, str(MAIN / "scripts"))
from build_corpus import render  # noqa: E402

A0 = 10001


def main():
    out = MAIN / "lit/corpus_S1N.jsonl"
    if out.exists():
        raise SystemExit("lit/corpus_S1N.jsonl exists; not overwriting")
    ps = [json.loads(l) for l in open(PILOT / "lit/prescreen_P4.jsonl")]
    neg = sorted((p["pmid"] for p in ps if p["stratum"] == "S1" and not p["positive"]), key=int)
    assert len(neg) == 9138, len(neg)
    need, recs = set(neg), {}
    for line in open(PILOT / "lit/abstracts_P4.jsonl"):
        r = json.loads(line)
        if r["pmid"] in need:
            recs[r["pmid"]] = r
    assert not need - set(recs), f"{len(need - set(recs))} abstracts missing"
    pos = {str(json.loads(l)["pmid"]) for l in open(MAIN / "lit/corpus_S1P.jsonl")}
    assert not pos & {str(p) for p in neg}
    with open(out, "w") as fo:
        for i, p in enumerate(neg):
            a = A0 + i
            block, sents = render(a, recs[p])
            fo.write(json.dumps(dict(a=a, pmid=p, year=recs[p]["year"], title=recs[p]["title"], sentences=sents,
                                     block=block), ensure_ascii=False) + "\n")
    print("wrote", out, len(neg), "abstracts; a =", A0, "to", A0 + len(neg) - 1)


if __name__ == "__main__":
    main()
