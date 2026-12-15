#!/usr/bin/env python3
"""Human round v1.1: adjudication pack for the two reviewers (prespecification draft section 1.4). Nothing is sent.

Inputs: forms/reviewer0/coding_sheet_reviewer0.csv, forms/reviewer1/coding_sheet_R1.csv (display, exact entries);
runs/human_R0, runs/human_R1 (scripts/human_ingest.py, format conversion only; used for comparison);
claims/human_R0, claims/human_R1 (compile_corpus; abstract-level 'any testable claim').
The key (forms/human_round_v1/_KEY_human_round_v1.json) is used ONLY to map H ids to corpus indices; it does not go into
the pack. No model annotation is read.

Agreement rule (per abstract H01-H60):
  same 'any modification claim' (>= 1 line with form M-sub / M-cont / M-null) AND same 'any testable claim'
  AND, after matching claim lines by ref and claim text, every line matched (a line coded by one reviewer only is a
  disagreement: interpretation fixed here, because a consensus needs one line set) AND, on every matched pair, the same
  modifier, form, exposure, outcome, stronger_in, xy_direction and evidence (trimmed, case-insensitive; empty = "null").
Matching: candidate pairs have the same ref or a claim-text similarity >= 0.6 (difflib); pairs are taken greedily by
  score = [same ref] + similarity.
Outputs main/forms/adjudication_v1.1/: adjudication_sheet.csv, consensus_prefill.csv, abstracts_disagree.txt,
  README_adjudication.md, statement_adjudication.txt, GUIDELINE_P4_v1.1.md; main/forms/adjudication_v1.1.zip.
Prints counts only."""
import csv
import difflib
import json
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
FORMS = MAIN / "forms"
OUT = FORMS / "adjudication_v1.1"
SHEETS = {"R0": FORMS / "reviewer0/coding_sheet_reviewer0.csv", "R1": FORMS / "reviewer1/coding_sheet_R1.csv"}
RUNS = {"R0": "human_R0", "R1": "human_R1"}
MOD_FORMS = {"M-sub", "M-cont", "M-null"}
CMP = ["modifier", "form", "exposure", "outcome", "stronger_in", "xy_direction", "evidence"]
FIELDS = ["abstract", "no_claim_reason", "ref", "claim", "modifier", "modifier_text", "modifier_type", "symmetric",
          "exposure", "exposure_text", "outcome", "outcome_text", "form", "u_reason", "stronger_in", "xy_direction",
          "evidence", "main_effect", "main_effect_ref", "effect_reported", "n_total", "cohorts", "population", "note"]
OTHER = ["modifier_type", "symmetric", "u_reason", "main_effect", "main_effect_ref", "effect_reported", "n_total",
         "cohorts"]                                   # coded fields outside the agreement rule (free-text fields not listed)


def norm(v):
    if v is None:
        return "null"
    if isinstance(v, list):
        return "; ".join(sorted(str(x).strip().lower() for x in v)) or "null"
    s = re.sub(r"\s+", " ", str(v)).strip().lower().rstrip(".")
    return "null" if s in ("", "null", "none") else s


def is_claim_row(r):
    return bool((r.get("form") or "").strip() or (r.get("claim") or "").strip())


def match(l0, l1):
    cand = []
    for i, x in enumerate(l0):
        for j, y in enumerate(l1):
            same_ref = norm(x.get("ref")).replace(" ", "") == norm(y.get("ref")).replace(" ", "")
            sim = difflib.SequenceMatcher(None, norm(x.get("claim")), norm(y.get("claim"))).ratio()
            if same_ref or sim >= 0.6:
                cand.append((int(same_ref) + sim, i, j))
    used0, used1, pairs = set(), set(), []
    for _, i, j in sorted(cand, reverse=True):
        if i not in used0 and j not in used1:
            used0.add(i)
            used1.add(j)
            pairs.append((i, j))
    return sorted(pairs), [i for i in range(len(l0)) if i not in used0], [j for j in range(len(l1)) if j not in used1]


def main():
    key = json.load(open(FORMS / "human_round_v1/_KEY_human_round_v1.json"))["items"]
    h2a = {d["h"]: d["corpus_a"] for d in key}
    rows = {}
    for r, f in SHEETS.items():
        g = defaultdict(list)
        with open(f, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                g[(row.get("abstract") or "").strip()].append(row)
        rows[r] = g
    testable = {}
    for r, run in RUNS.items():
        t = defaultdict(bool)
        for x in open(MAIN / "claims" / run / "claims.jsonl"):
            c = json.loads(x)
            t[c["a"]] |= bool(c.get("testable"))
        testable[r] = t
    lines, srows = {}, {}
    for r, run in RUNS.items():
        for h, a in h2a.items():
            d = json.load(open(MAIN / "runs" / run / f"a{a:05d}.json"))
            cl = [o for o in d["final"]["lines"] if isinstance(o, dict) and "no_claim" not in o]
            sr = [x for x in rows[r].get(h, []) if is_claim_row(x)]
            assert len(cl) == len(sr), f"{r} {h}: sheet rows {len(sr)} vs run lines {len(cl)}"
            lines[(r, h)], srows[(r, h)] = cl, sr
    H = sorted(h2a)
    stats, disagree, prefill, blocks = Counter(), [], [], []
    field_lines, field_abs = Counter(), Counter()
    for h in H:
        a = h2a[h]
        l0, l1 = lines[("R0", h)], lines[("R1", h)]
        mod = {r: any(o.get("form") in MOD_FORMS for o in lines[(r, h)]) for r in RUNS}
        tst = {r: testable[r][a] for r in RUNS}
        pairs, only0, only1 = match(l0, l1)
        diffs = [[f for f in CMP if norm(l0[i].get(f)) != norm(l1[j].get(f))] for i, j in pairs]
        agree = mod["R0"] == mod["R1"] and tst["R0"] == tst["R1"] and not only0 and not only1 and not any(diffs)
        if agree:
            stats["agree"] += 1
            stats["agree_no_claim"] += not l0
            if not l0:
                nc = next((x for x in rows["R0"].get(h, []) if not is_claim_row(x)), {"abstract": h})
                prefill.append(dict({k: nc.get(k, "") for k in FIELDS}, status="agreed — no action", other_fields_differ=""))
            for (i, j) in pairs:
                s0, s1 = srows[("R0", h)][i], srows[("R1", h)][j]
                od = [f for f in OTHER if norm(l0[i].get(f)) != norm(l1[j].get(f))]
                prefill.append(dict({k: s0.get(k, "") for k in FIELDS}, status="agreed — no action",
                                    other_fields_differ="; ".join(od)))
            continue
        disagree.append(h)
        kinds = []
        if mod["R0"] != mod["R1"]:
            kinds.append("any_modification")
        if tst["R0"] != tst["R1"]:
            kinds.append("any_testable")
        if only0 or only1:
            kinds.append("unmatched_lines")
        if any(diffs):
            kinds.append("field_difference")
        for k in kinds:
            stats["abstracts_" + k] += 1
        stats["lines_R0_only"] += len(only0)
        stats["lines_R1_only"] += len(only1)
        seen = set()
        for dd in diffs:
            for f in dd:
                field_lines[f] += 1
                seen.add(f)
        for f in seen:
            field_abs[f] += 1
        stats["kind:" + "+".join(kinds)] += 1
        # block
        yn = lambda b: "yes" if b else "no"  # noqa: E731
        blk = [dict(abstract=h, row_type="ABSTRACT", pair="",
                    fields_differ=(f"any modification claim: R0 {yn(mod['R0'])} / R1 {yn(mod['R1'])}; "
                                   f"claim lines: R0 {len(l0)} / R1 {len(l1)}; matched pairs {len(pairs)}; "
                                   f"R0 only {len(only0)}; R1 only {len(only1)}"))]
        for k, ((i, j), dd) in enumerate(zip(pairs, diffs), start=1):
            od = [f for f in OTHER if norm(l0[i].get(f)) != norm(l1[j].get(f))]
            txt = ", ".join(dd) if dd else "none of the compared fields"
            if od:
                txt += " | other fields: " + ", ".join(od)
            blk.append(dict({f: srows[("R0", h)][i].get(f, "") for f in FIELDS}, row_type="R0", pair=f"P{k}", fields_differ=txt))
            blk.append(dict({f: srows[("R1", h)][j].get(f, "") for f in FIELDS}, row_type="R1", pair=f"P{k}", fields_differ=txt))
        for k, i in enumerate(only0, start=1):
            blk.append(dict({f: srows[("R0", h)][i].get(f, "") for f in FIELDS}, row_type="R0", pair=f"R0-only-{k}",
                            fields_differ="line coded by R0 only"))
        for k, j in enumerate(only1, start=1):
            blk.append(dict({f: srows[("R1", h)][j].get(f, "") for f in FIELDS}, row_type="R1", pair=f"R1-only-{k}",
                            fields_differ="line coded by R1 only"))
        for x in (("R0", rows["R0"].get(h, [])), ("R1", rows["R1"].get(h, []))):
            for nc in (y for y in x[1] if not is_claim_row(y) and (y.get("no_claim_reason") or "").strip()):
                blk.append(dict(abstract=h, row_type=x[0], pair="no_claim", no_claim_reason=nc.get("no_claim_reason", ""),
                                fields_differ="no_claim line"))
        n_cons = max(1, len(pairs) + len(only0) + len(only1))
        for k in range(1, n_cons + 1):
            blk.append(dict(abstract=h, row_type="CONSENSUS", pair=f"C{k}", fields_differ=""))
        blocks.append(blk)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    head = ["abstract", "row_type", "pair", "fields_differ", "resolution_reason"] + FIELDS[1:]
    with open(OUT / "adjudication_sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=head, extrasaction="ignore")
        w.writeheader()
        for blk in blocks:
            for r in blk:
                w.writerow({k: r.get(k, "") for k in head})
    with open(OUT / "consensus_prefill.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS + ["status", "other_fields_differ"], extrasaction="ignore")
        w.writeheader()
        for r in prefill:
            w.writerow(r)
    text = (FORMS / "human_round_v1/abstracts_H.txt").read_text()
    parts = {m.group(1): m.group(0).strip() for m in re.finditer(r"(?ms)^### (H\d\d)\b.*?(?=^### H\d\d\b|\Z)", text)}
    assert set(parts) == set(H)
    (OUT / "abstracts_disagree.txt").write_text("\n\n".join(parts[h] for h in disagree) + "\n")
    shutil.copy2(MAIN / "lit/GUIDELINE_P4_v1.1.md", OUT / "GUIDELINE_P4_v1.1.md")
    (OUT / "README_adjudication.md").write_text(README.format(n=len(disagree), n_agree=stats["agree"]))
    (OUT / "statement_adjudication.txt").write_text(STATEMENT)
    z = FORMS / "adjudication_v1.1.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("README_adjudication.md", "GUIDELINE_P4_v1.1.md", "abstracts_disagree.txt", "adjudication_sheet.csv",
                  "consensus_prefill.csv", "statement_adjudication.txt"):
            zf.write(OUT / f, f"adjudication_v1.1/{f}")
    print(json.dumps(dict(abstracts=len(H), agree=stats["agree"], agree_both_no_claim=stats["agree_no_claim"],
                          disagree=len(disagree),
                          abstracts_by_kind={k[10:] if k.startswith("abstracts_") else k: v for k, v in stats.items()
                                             if k.startswith("abstracts_")},
                          kind_combinations={k[5:]: v for k, v in stats.items() if k.startswith("kind:")},
                          lines_R0_only=stats["lines_R0_only"], lines_R1_only=stats["lines_R1_only"],
                          matched_lines_with_field_difference_by_field=dict(field_lines.most_common()),
                          abstracts_with_field_difference_by_field=dict(field_abs.most_common()),
                          prefill_rows=len(prefill), zip=str(z), zip_bytes=z.stat().st_size), indent=1))


README = """# P4 human annotation round (guideline v1.1): adjudication instructions

Both annotation sheets have been received, thank you. In this step the two of you resolve your disagreements into one joint answer (the "consensus").

## What is in the pack

- `abstracts_disagree.txt`: the {n} abstracts on which the two of you disagree, in the same format and numbering as the earlier `abstracts_H.txt`.
- `adjudication_sheet.csv`: one block per abstract with a disagreement; each block contains, in order:
  - an `ABSTRACT` row: the overall difference between the two of you on this abstract (whether there is a modification claim, how many claims each coded, how many matched);
  - paired `R0` / `R1` rows: the two codings of the same claim, with the same `pair` (P1, P2, ...); the `fields_differ` column lists the fields that differ; a claim coded by only one of you is labelled `R0-only-…` or `R1-only-…`;
  - a `CONSENSUS` row: empty, for the consensus.
- `consensus_prefill.csv`: the {n_agree} abstracts on which you already agree, prefilled with the agreed coding and labelled "agreed — no action"; nothing needs to be done with them.
  - The `other_fields_differ` column lists fields outside the comparison that the two of you filled in differently (for example `cohorts`, `main_effect`). You may look at them, but they need no action.
- `GUIDELINE_P4_v1.1.md`: the guideline, the same file as used for the annotation.
- `statement_adjudication.txt`: the adjudication statement, to be signed by both of you.

## How to do it

1. Together, read each abstract in `abstracts_disagree.txt` with its block in `adjudication_sheet.csv`.
2. Decide from the abstract text and guideline v1.1 only; do not consult the full text, do not use any AI tool (including translation tools), and do not look at any model annotation.
3. Enter the consensus in the `CONSENSUS` row of the block, with the same columns as the original sheet:
   - one consensus claim per row; add rows within the block if needed, with the same number in the `abstract` column and `CONSENSUS` in `row_type`;
   - if you agree after discussion that the abstract has no claim: keep one `CONSENSUS` row and fill in only `no_claim_reason`.
4. For every field of a consensus claim that differs from either original coding, write a one-sentence reason in the `resolution_reason` column, for example "modifier: the sentence stratifies by amyloid status, not by diagnosis".
5. If you cannot agree, write "unresolved" and both reasons in `resolution_reason`; do not force a choice.
6. When finished, sign `statement_adjudication.txt` and return it with the completed `adjudication_sheet.csv`.

## Notes

- Leave your original annotation sheets as they are; do not change or resubmit them. The consensus is written only in this adjudication sheet.
- Expected time: a few minutes per abstract, depending on the number of disagreements.
- The paper reports both annotators' original codings and the adjudicated consensus separately.
"""

STATEMENT = """P4 human coding round (guideline v1.1): adjudication statement

We resolved the disagreements listed in adjudication_sheet.csv together, working only from the abstract text and
GUIDELINE_P4_v1.1.md. We did not use any AI tool and did not see any model annotation of these abstracts.
For every consensus field that differs from one of our original codes, we wrote a one-line reason. Our original coding
sheets were not changed.

Abstracts adjudicated: ______     Left unresolved: ______     Time spent (hours): ______

Reviewer 0 - Name: ____________________  Signature: ____________________  Date: __________
Reviewer 1 - Name: ____________________  Signature: ____________________  Date: __________
"""

if __name__ == "__main__":
    main()
