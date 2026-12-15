#!/usr/bin/env python3
"""Plan MA step 5: consensus kit for the mapping-fidelity audit. One row per test on which the two annotators differ
in Q9 or Q8 (results/posthoc/MA/agreement.json), with both annotators' answers side by side and empty consensus
columns. Reads only the two returned sheets and the abstracts file of the kit; no test result. Writes
forms/mapping_consensus_v1/ (README, sheet, the abstracts concerned, guide copy) and a build log with sha256.
usage: PYTHONPATH=scratch/pylib_openpyxl build_mapping_consensus.py"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.dont_write_bytecode = True
P4 = Path(__file__).resolve().parents[2]
KIT = P4 / "forms/mapping_audit_v1"
OUT = P4 / "forms/mapping_consensus_v1"
SHEETS = {"SL": P4 / "forms/mapping_audit_v1_SL/rating_sheet_mapping_audit_SL.xlsx",
          "YB": P4 / "forms/mapping_audit_v1_YB/rating_sheet_mapping_audit_YB.xlsx"}
FIXED = ["claim", "abstract", "batch", "record from", "exposure X", "outcome Y", "modifier M", "direction of X-Y",
         "modification tested", "population", "test cohorts", "own cohort left out"]
RATED = ["Q1 claim", "Q2 exposure", "Q3 outcome", "Q4 modifier", "Q5 X-Y direction", "Q6 stronger in", "Q7 population",
         "Q8 own cohort in test", "Q8 which cohort", "Q9 OVERALL", "Q10 reasons", "note"]
CONS = ["C: Q8 own cohort in test", "C: Q8 which cohort", "C: Q9 OVERALL", "C: resolved", "C: reason (one sentence)"]
README = """# P4 mapping-fidelity audit: joint consensus (v1)

Both rating sheets have been received and passed the completeness check. The two of you differ on {n} of the 281 tests in Q9 (overall judgement) or Q8 (whether the source cohort is in the test),
across {na} abstracts. In this step, please discuss these items **together** and give a joint decision.

During the discussion you still cannot see any test result; please do not look for one.

## Files

| File | Purpose |
|---|---|
| `consensus_sheet_mapping_audit.xlsx` | Consensus sheet, one test per row. Blue columns describe the test; grey columns are the answers of SL and YB, with the cells where the two differ in yellow; the green columns are filled in by the two of you together. |
| `abstracts_consensus.txt` | The text and the tests of these {na} abstracts (taken from `abstracts_F.txt`, unchanged). |
| `GUIDE_mapping_audit_v1.md` | The guide, the same as for the audit, unchanged. |

## What to do

For each row:

1. Reread the abstract and the test together, against section 4 of the guide.
2. Fill in the green columns:
   - `C: Q8 own cohort in test`, `C: Q8 which cohort`: the joint decision (leave which cohort empty when Q8 is not yes);
   - `C: Q9 OVERALL`: strict / related / not_a_test;
   - `C: resolved`: yes = the two of you agree; no = still no agreement after discussion;
   - `C: reason`: one sentence giving the basis (for example "abstract s7 refers to the MMSE, the test uses global cognition, which the guide counts as close").
3. If you still disagree after discussion (resolved = no): write both views in reason. By the rule fixed in advance, the analysis takes the **less faithful** category
   (not_a_test < related < strict); the rule is the same for every test, so neither of you needs to give way because of it.

## Rules

- Discuss only these {n} items; the other items, on which you already agree, stay unchanged.
- Judge from the abstract text and the guide only; do not consult the full text, PubMed or any database, and do not use AI tools.
- Do not change the guide. For cases it does not cover, decide by the most reasonable reading and say so in reason.
- When finished, save the sheet as `consensus_sheet_mapping_audit_done.xlsx` and return it. Expected time: 1–2 hours.

## Afterwards

If the full-text source check (`source_check_v1`) has not started yet, it can be done after this consensus; its disagreements will later be resolved in the same way.
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    ws = load_workbook(p)["ratings"]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: {h: (v if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]}


def main():
    agr = json.load(open(P4 / "results/posthoc/MA/agreement.json"))
    tests = agr["consensus"]["tests"]
    S, Y = load(SHEETS["SL"]), load(SHEETS["YB"])
    OUT.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "consensus"
    head = FIXED + [f"SL: {h}" for h in RATED] + [f"YB: {h}" for h in RATED] + CONS
    ws.append(head)
    blue, grey, green = (PatternFill("solid", fgColor=c) for c in ("DCE6F1", "EDEDED", "E2EFDA"))
    yellow = PatternFill("solid", fgColor="FFE699")
    for j, h in enumerate(head, 1):
        c = ws.cell(1, j)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.fill = blue if h in FIXED else green if h in CONS else grey
    for t in sorted(tests):
        ws.append([S[t][h] for h in FIXED] + [S[t][h] for h in RATED] + [Y[t][h] for h in RATED] + [""] * len(CONS))
        r = ws.max_row
        for k, h in enumerate(RATED):
            if str(S[t][h]).strip() != str(Y[t][h]).strip():
                ws.cell(r, len(FIXED) + 1 + k).fill = yellow
                ws.cell(r, len(FIXED) + len(RATED) + 1 + k).fill = yellow
        for j in range(1, len(head) + 1):
            ws.cell(r, j).alignment = Alignment(wrap_text=True, vertical="top")
    n = ws.max_row
    col = {h: j for j, h in enumerate(head, 1)}
    for h, opts in (("C: Q8 own cohort in test", "no,yes,cannot_tell"), ("C: Q9 OVERALL", "strict,related,not_a_test"),
                    ("C: resolved", "yes,no")):
        dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True)
        ws.add_data_validation(dv)
        L = ws.cell(1, col[h]).column_letter
        dv.add(f"{L}2:{L}{n}")
    ws.cell(1, col["C: Q9 OVERALL"]).comment = Comment("strict / related / not_a_test, as in guide section 4 (Q9)", "kit")
    for j in range(1, len(head) + 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 16
    ws.freeze_panes = "C2"
    sheet = OUT / "consensus_sheet_mapping_audit.xlsx"
    wb.save(sheet)

    abstracts = sorted({S[t]["abstract"] for t in tests})
    txt = (KIT / "abstracts_F.txt").read_text()
    parts = re.split(r"(?m)^(?=### F\d{3})", txt)
    keep = [p for p in parts if re.match(r"### (F\d{3})", p) and re.match(r"### (F\d{3})", p).group(1) in abstracts]
    assert len(keep) == len(abstracts), (len(keep), len(abstracts))
    hdr = (f"P4 mapping-fidelity audit v1, consensus: the {len(abstracts)} abstracts with a test to discuss "
           f"(copied unchanged from abstracts_F.txt).\n\n\n")
    (OUT / "abstracts_consensus.txt").write_text(hdr + "".join(keep))
    shutil.copy2(KIT / "GUIDE_mapping_audit_v1.md", OUT / "GUIDE_mapping_audit_v1.md")
    (OUT / "README_consensus.md").write_text(README.format(n=len(tests), na=len(abstracts)))

    log = [f"build_mapping_consensus.py: {len(tests)} tests, {len(abstracts)} abstracts",
           f"source sheets: SL {sha(SHEETS['SL'])}, YB {sha(SHEETS['YB'])}",
           f"agreement.json {sha(P4 / 'results/posthoc/MA/agreement.json')}"]
    for f in sorted(OUT.iterdir()):
        log.append(f"{sha(f)}  {f.name}")
    internal = P4 / "forms/mapping_audit_v1_internal/build_log_consensus_v1.txt"
    internal.write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
