#!/usr/bin/env python3
"""P4 main, WP2 step 1: the annotation corpora (public PubMed abstracts only).

  lit/corpus_S1P.jsonl  all S1 prescreen-positive abstracts (pilot/lit/prescreen_P4.jsonl), index a = 1..N in PMID order
  lit/pilot300.jsonl    the 300 pilot-sample abstracts (pilot/lit/sample_P4.json), index a = the pilot index (1..300),
                        so results join directly to pilot/lit/batches/ann_b1..b8.jsonl; cell, pilot batch and the
                        second-annotation index (1001..1040, batch 9) are kept.
Sentence splitting and rendering are the pilot's (pilot/scripts/prescreen.py sentences(); sample_batches.py fmt()),
imported read-only. Each record carries the exact text block the annotator sees ('block'): index, year, title, section
labels and numbered sentences; no PMID, journal, stratum or prescreen result.
usage: build_corpus.py   (refuses to overwrite)"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
PILOT = MAIN.parent / "pilot"
sys.path.insert(0, str(PILOT / "scripts"))
from prescreen import sentences  # noqa: E402


def render(a, r):
    out, sents, k = [f"### a={a}   (published {r['year']})", f"TITLE: {r['title']}"], [], 0
    for sec in r["sections"]:
        if sec["label"]:
            out.append(f"[{sec['label']}]")
        for s in sentences(sec["text"]):
            k += 1
            out.append(f"s{k}: {s}")
            sents.append({"id": f"s{k}", "section": sec["label"], "text": s})
    return "\n".join(out), sents


def main():
    lit = MAIN / "lit"
    f1, f2 = lit / "corpus_S1P.jsonl", lit / "pilot300.jsonl"
    if f1.exists() or f2.exists():
        raise SystemExit("corpus files exist; not overwriting")
    ps = [json.loads(l) for l in open(PILOT / "lit/prescreen_P4.jsonl")]
    s1p = sorted((p["pmid"] for p in ps if p["stratum"] == "S1" and p["positive"]), key=int)
    smp = json.load(open(PILOT / "lit/sample_P4.json"))
    need = set(s1p) | {it["pmid"] for it in smp["items"]}
    recs = {}
    for line in open(PILOT / "lit/abstracts_P4.jsonl"):
        r = json.loads(line)
        if r["pmid"] in need:
            recs[r["pmid"]] = r
    missing = need - set(recs)
    assert not missing, f"{len(missing)} abstracts missing"
    with open(f1, "w") as fo:
        for a, p in enumerate(s1p, start=1):
            block, sents = render(a, recs[p])
            fo.write(json.dumps(dict(a=a, pmid=p, year=recs[p]["year"], title=recs[p]["title"], sentences=sents,
                                     block=block), ensure_ascii=False) + "\n")
    dbl = {d["pmid"]: d["a"] for d in smp["double"]}
    with open(f2, "w") as fo:
        for it in sorted(smp["items"], key=lambda x: x["a"]):
            p = it["pmid"]
            block, sents = render(it["a"], recs[p])
            fo.write(json.dumps(dict(a=it["a"], pmid=p, cell=it["cell"], pilot_batch=it["batch"],
                                     double_a=dbl.get(p), year=recs[p]["year"], title=recs[p]["title"],
                                     sentences=sents, block=block), ensure_ascii=False) + "\n")
    cells = {}
    for it in smp["items"]:
        cells[it["cell"]] = cells.get(it["cell"], 0) + 1
    print(f"corpus_S1P: {len(s1p)} abstracts; pilot300: {len(smp['items'])} abstracts {cells}, "
          f"double-coded {len(dbl)}; pilot S1-P abstracts inside corpus_S1P: "
          f"{sum(1 for it in smp['items'] if it['cell'] == 'S1-P' and it['pmid'] in set(s1p))}")


if __name__ == "__main__":
    main()
