#!/usr/bin/env python3
"""Human round v1.1: convert a reviewer's coding sheet into a run folder in the SAME format as the model annotators
(main/runs/<name>/a#####.json), so that compile_corpus.py treats humans and models identically.
Format conversion only, never content edits:
  - H id -> corpus index a, through forms/human_round_v1/_KEY_human_round_v1.json (pmid) and lit/corpus_S1P.jsonl;
  - empty cell -> null (cohorts: []); the strings "none" / "null" are kept, because they are guideline codes;
  - "true" / "false" -> bool;
  - integer strings -> int;
  - cohorts split on ; , |.
Each abstract is validated with annotate_local.validate (guideline v1.1 codes). Errors are recorded and NOT repaired.
An abstract with errors is marked valid = false, exactly as for the models; the analysis decides how to use it.
Prints counts only.
usage: human_ingest.py <sheet.csv> <run_name>"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402


def conv(field, v):
    v = (v or "").strip()
    if field == "cohorts":
        return [c.strip() for c in re.split(r"[;,|]", v) if c.strip()]   # empty cell -> []
    if v == "":
        return None                         # only an EMPTY cell is null: "none" / "null" are guideline codes
    if field == "symmetric":
        return {"true": True, "false": False, "yes": True, "no": False}.get(v.lower(), v)
    if field == "n_total":
        return int(v) if re.fullmatch(r"\d+", v) else v
    return v


def main():
    sheet, name = Path(sys.argv[1]), sys.argv[2]
    key = json.load(open(MAIN / "forms/human_round_v1/_KEY_human_round_v1.json"))
    items = key["items"] if isinstance(key, dict) and "items" in key else key
    h2pmid = {}
    for it in (items if isinstance(items, list) else items.values()):
        h2pmid[str(it.get("h") or it.get("H") or it.get("id"))] = str(it["pmid"])
    corpus = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")}
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    by_h = {}
    for r in rows:
        h = (r.get("abstract") or "").strip().upper()
        if h:
            by_h.setdefault(h, []).append(r)
    out = MAIN / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    stat = Counter()
    for h, pmid in sorted(h2pmid.items()):
        rec = corpus.get(pmid)
        if rec is None:
            stat["key_pmid_not_in_corpus"] += 1
            continue
        lines = []
        for r in by_h.get(h, []):
            if (r.get("no_claim_reason") or "").strip() and not (r.get("claim") or "").strip():
                lines.append({"a": rec["a"], "no_claim": r["no_claim_reason"].strip()})
                continue
            if not any((r.get(k) or "").strip() for k in ("claim", "modifier", "exposure", "outcome", "form")):
                continue                                          # blank template row
            o = {"a": rec["a"]}
            for k, v in r.items():
                if k in ("abstract", "no_claim_reason"):
                    continue
                o[k] = conv(k, v)
            lines.append(o)
        if not lines:
            stat["abstract_without_rows"] += 1
        errs = al.validate(rec, lines)
        stat["valid" if not errs else "invalid"] += 1
        stat["claim_lines"] += sum(1 for o in lines if "no_claim" not in o)
        stat["no_claim_abstracts"] += int(any("no_claim" in o for o in lines))
        res = {"a": rec["a"], "pmid": pmid, "h": h, "model": name, "attempts": [],
               "final": {"lines": lines, "errors": errs, "valid": not errs, "retried": False}}
        json.dump(res, open(out / f"a{rec['a']:05d}.json", "w"), indent=1, ensure_ascii=False)
    extra = sorted(set(by_h) - set(h2pmid))
    print(name, dict(stat), "| sheet ids not in key:", extra)


if __name__ == "__main__":
    main()
