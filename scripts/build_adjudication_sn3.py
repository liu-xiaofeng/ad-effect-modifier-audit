#!/usr/bin/env python3
"""Plan SN phase 3 (provenance/posthoc_SN_prescreen_recall_20261212.txt): adjudication pack for F.Z. and X.Y. Copy of
scripts/build_adjudication_sn.py (phase 1) with the phase-3 inputs (M ids, two batches); rule, matching and texts unchanged
(as plan HR2, scripts/build_adjudication_v2.py).
Nothing is sent. The agreement rule, the line matching and the field lists are those of scripts/build_adjudication.py
(round 1), imported unchanged (norm, match, is_claim_row, CMP, FIELDS, OTHER, MOD_FORMS); only the inputs, the labels
(FZ / XY instead of R0 / R1), the K ids and the texts of the pack change. Round-2 addition from the plan: an abstract
the two cannot resolve is decided by X.L., recorded as such.

Inputs: the two returned sheets (display, exact entries); runs/human2_FZ, runs/human2_XY (scripts/human_ingest.py);
claims/human2_FZ, claims/human2_XY (compile_corpus; abstract-level 'any testable claim'). The key
(forms/screen_check_v2_internal/_KEY_screen_check_v2.json) maps N ids to corpus indices only; it does not go into the
pack. No model annotation is read.
Outputs main/forms/human_round_v2_adjudication/ and main/forms/human_round_v2_adjudication.zip. Prints counts only."""
import csv
import json
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
from build_adjudication import CMP, FIELDS, MOD_FORMS, OTHER, is_claim_row, match, norm  # noqa: E402

FORMS = MAIN / "forms"
OUT = FORMS / "screen_check_v2_adjudication"
SHEETS = {"FZ": FORMS / "screen_check_v2_internal/combined_sheet_FZ.csv",     # the two batch sheets of each coder,
          "XY": FORMS / "screen_check_v2_internal/combined_sheet_XY.csv"}     # concatenated unchanged
RUNS = {"FZ": "screen3_FZ", "XY": "screen3_XY"}
A, B = "FZ", "XY"


def main():
    key = json.load(open(FORMS / "screen_check_v2_internal/_KEY_screen_check_v2.json"))["items"]
    k2a = {d["n"]: d["corpus_a"] for d in key}
    batch = {d["n"]: d["batch"] for d in key}
    rows = {}
    for r, f in SHEETS.items():
        g = defaultdict(list)
        with open(f, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                g[(row.get("abstract") or "").strip().upper()].append(row)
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
        for h, a in k2a.items():
            d = json.load(open(MAIN / "runs" / run / f"a{a:05d}.json"))
            cl = [o for o in d["final"]["lines"] if isinstance(o, dict) and "no_claim" not in o]
            sr = [x for x in rows[r].get(h, []) if is_claim_row(x)]
            assert len(cl) == len(sr), f"{r} {h}: sheet rows {len(sr)} vs run lines {len(cl)}"
            lines[(r, h)], srows[(r, h)] = cl, sr
    H = sorted(k2a)
    stats, disagree, prefill, blocks = Counter(), [], [], []
    field_lines, field_abs = Counter(), Counter()
    for h in H:
        a = k2a[h]
        l0, l1 = lines[(A, h)], lines[(B, h)]
        mod = {r: any(o.get("form") in MOD_FORMS for o in lines[(r, h)]) for r in RUNS}
        tst = {r: testable[r][a] for r in RUNS}
        pairs, only0, only1 = match(l0, l1)
        diffs = [[f for f in CMP if norm(l0[i].get(f)) != norm(l1[j].get(f))] for i, j in pairs]
        agree = mod[A] == mod[B] and tst[A] == tst[B] and not only0 and not only1 and not any(diffs)
        if agree:
            stats["agree"] += 1
            stats["agree_no_claim"] += not l0
            if not l0:
                nc = next((x for x in rows[A].get(h, []) if not is_claim_row(x)), {"abstract": h})
                prefill.append(dict({k: nc.get(k, "") for k in FIELDS}, status="agreed — no action", other_fields_differ=""))
            for (i, j) in pairs:
                s0 = srows[(A, h)][i]
                od = [f for f in OTHER if norm(l0[i].get(f)) != norm(l1[j].get(f))]
                prefill.append(dict({k: s0.get(k, "") for k in FIELDS}, status="agreed — no action",
                                    other_fields_differ="; ".join(od)))
            continue
        disagree.append(h)
        kinds = []
        if mod[A] != mod[B]:
            kinds.append("any_modification")
        if tst[A] != tst[B]:
            kinds.append("any_testable")
        if only0 or only1:
            kinds.append("unmatched_lines")
        if any(diffs):
            kinds.append("field_difference")
        for k in kinds:
            stats["abstracts_" + k] += 1
        stats["lines_FZ_only"] += len(only0)
        stats["lines_XY_only"] += len(only1)
        seen = set()
        for dd in diffs:
            for f in dd:
                field_lines[f] += 1
                seen.add(f)
        for f in seen:
            field_abs[f] += 1
        stats["kind:" + "+".join(kinds)] += 1
        yn = lambda b: "yes" if b else "no"  # noqa: E731
        blk = [dict(abstract=h, row_type="ABSTRACT", pair="",
                    fields_differ=(f"any modification claim: FZ {yn(mod[A])} / XY {yn(mod[B])}; "
                                   f"claim lines: FZ {len(l0)} / XY {len(l1)}; matched pairs {len(pairs)}; "
                                   f"FZ only {len(only0)}; XY only {len(only1)}"))]
        for k, ((i, j), dd) in enumerate(zip(pairs, diffs), start=1):
            od = [f for f in OTHER if norm(l0[i].get(f)) != norm(l1[j].get(f))]
            txt = ", ".join(dd) if dd else "none of the compared fields"
            if od:
                txt += " | other fields: " + ", ".join(od)
            blk.append(dict({f: srows[(A, h)][i].get(f, "") for f in FIELDS}, row_type="FZ", pair=f"P{k}", fields_differ=txt))
            blk.append(dict({f: srows[(B, h)][j].get(f, "") for f in FIELDS}, row_type="XY", pair=f"P{k}", fields_differ=txt))
        for k, i in enumerate(only0, start=1):
            blk.append(dict({f: srows[(A, h)][i].get(f, "") for f in FIELDS}, row_type="FZ", pair=f"FZ-only-{k}",
                            fields_differ="line coded by FZ only"))
        for k, j in enumerate(only1, start=1):
            blk.append(dict({f: srows[(B, h)][j].get(f, "") for f in FIELDS}, row_type="XY", pair=f"XY-only-{k}",
                            fields_differ="line coded by XY only"))
        for x in ((A, rows[A].get(h, [])), (B, rows[B].get(h, []))):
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
    with open(OUT / "adjudication_sheet_M.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=head, extrasaction="ignore")
        w.writeheader()
        for blk in blocks:
            for r in blk:
                w.writerow({k: r.get(k, "") for k in head})
    with open(OUT / "consensus_prefill_M.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS + ["status", "other_fields_differ"], extrasaction="ignore")
        w.writeheader()
        for r in prefill:
            w.writerow(r)
    text = "\n\n".join((FORMS / f"screen_check_v2/abstracts_M_batch{b}.txt").read_text() for b in range(1, 3))
    parts = {m.group(1): m.group(0).strip() for m in re.finditer(r"(?ms)^### (M\d\d\d)\b.*?(?=^### M\d\d\d\b|\Z)", text)}
    assert set(parts) == set(H)
    (OUT / "abstracts_M_disagree.txt").write_text("\n\n".join(parts[h] for h in disagree) + "\n")
    shutil.copy2(MAIN / "lit/GUIDELINE_P4_v1.1.md", OUT / "GUIDELINE_P4_v1.1.md")
    (OUT / "README_adjudication_M.md").write_text(README.format(n=len(disagree), n_agree=stats["agree"]))
    (OUT / "statement_adjudication_M.txt").write_text(STATEMENT)
    z = FORMS / "screen_check_v2_adjudication.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("README_adjudication_M.md", "GUIDELINE_P4_v1.1.md", "abstracts_M_disagree.txt", "adjudication_sheet_M.csv",
                  "consensus_prefill_M.csv", "statement_adjudication_M.txt"):
            zf.write(OUT / f, f"screen_check_v2_adjudication/{f}")
    res = dict(abstracts=len(H), agree=stats["agree"], agree_both_no_claim=stats["agree_no_claim"], disagree=len(disagree),
               abstracts_by_kind={k[10:]: v for k, v in stats.items() if k.startswith("abstracts_")},
               kind_combinations={k[5:]: v for k, v in stats.items() if k.startswith("kind:")},
               lines_FZ_only=stats["lines_FZ_only"], lines_XY_only=stats["lines_XY_only"],
               matched_lines_with_field_difference_by_field=dict(field_lines.most_common()),
               abstracts_with_field_difference_by_field=dict(field_abs.most_common()),
               prefill_rows=len(prefill), zip=str(z.relative_to(MAIN)), zip_bytes=z.stat().st_size)
    (FORMS / "screen_check_v2_internal/build_log_adjudication.txt").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


README = """# P4 coding of a literature-search sample (guideline v1.1): adjudication instructions

Both annotation sheets of this round (M001–M140, 2 batches) have been received, thank you. In this step the two of you resolve your disagreements into one joint answer (the "consensus"), in the same way as in the earlier human annotation rounds.

## What is in the pack

- `abstracts_M_disagree.txt`: the {n} abstracts on which the two of you disagree, in the same format and numbering as the batch files `abstracts_M_batch*.txt`.
- `adjudication_sheet_M.csv`: one block per abstract with a disagreement; each block contains, in order:
  - an `ABSTRACT` row: the overall difference between the two of you on this abstract (whether there is a modification claim, how many claims each coded, how many matched);
  - paired `FZ` / `XY` rows: the two codings of the same claim, with the same `pair` (P1, P2, ...); the `fields_differ` column lists the fields that differ; a claim coded by only one of you is labeled `FZ-only-…` or `XY-only-…`;
  - a `CONSENSUS` row: empty, for the consensus.
- `consensus_prefill_M.csv`: the {n_agree} abstracts on which you already agree, prefilled with the agreed coding and labeled "agreed — no action"; nothing needs to be done with them.
  - The `other_fields_differ` column lists fields outside the comparison that the two of you filled in differently (for example `cohorts`, `main_effect`). You may look at them, but they need no action.
- `GUIDELINE_P4_v1.1.md`: the guideline, the same file as used for the annotation.
- `statement_adjudication_M.txt`: the adjudication statement, to be signed by both of you.

## How to do it

1. Together, read each abstract in `abstracts_M_disagree.txt` with its block in `adjudication_sheet_M.csv`.
2. Decide from the abstract text and guideline v1.1 only; do not consult the full text, do not use any AI tool (including translation tools), and do not look at any model annotation.
3. Enter the consensus in the `CONSENSUS` row of the block, with the same columns as the original sheet:
   - one consensus claim per row; add rows within the block if needed, with the same number in the `abstract` column and `CONSENSUS` in `row_type`;
   - if you agree after discussion that the abstract has no claim: keep one `CONSENSUS` row and fill in only `no_claim_reason`.
4. For every field of a consensus claim that differs from either original coding, write a one-sentence reason in the `resolution_reason` column, for example "modifier: the sentence stratifies by amyloid status, not by diagnosis".
5. If you cannot agree, write "unresolved" and both reasons in `resolution_reason`; do not force a choice. These abstracts are then passed to a third person for a decision, and this is recorded.
6. When finished, sign `statement_adjudication_M.txt` and return it with the completed `adjudication_sheet_M.csv`.

## Notes

- Leave your original annotation sheets as they are; do not change or resubmit them. The consensus is written only in this adjudication sheet.
- Expected time: a few minutes per abstract, depending on the number of disagreements.
- The paper reports both annotators' original codings and the adjudicated consensus separately.
"""

STATEMENT = """P4 coding of a literature-search sample (guideline v1.1): adjudication statement

We resolved the disagreements listed in adjudication_sheet_M.csv together, working only from the abstract text and
GUIDELINE_P4_v1.1.md. We did not use any AI tool and did not see any model annotation of these abstracts.
For every consensus field that differs from one of our original codes, we wrote a one-line reason. Our original coding
sheets were not changed. Abstracts we could not resolve are marked "unresolved" with both reasons.

Abstracts adjudicated: ______     Left unresolved: ______     Time spent (hours): ______

F.Z. - Signature: ____________________  Date: __________
X.Y.     - Signature: ____________________  Date: __________
"""

if __name__ == "__main__":
    main()
