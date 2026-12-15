#!/usr/bin/env python3
"""Plan MA step 5 for the source check: consensus kit for the papers on which the two raters differ in 'used'
(results/posthoc/MA/agreement_source.json). Both raters' entries side by side, joint columns for one sheet filled
together. Reads only the returned source sheets; no test result. Writes forms/source_consensus_v1/ and a build log in
forms/source_check_v1_internal/.
usage: PYTHONPATH=scratch/pylib_openpyxl build_source_consensus.py"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.dont_write_bytecode = True
P4 = Path(__file__).resolve().parents[2]
SHEETS = {"SL": P4 / "forms/source_check_SL/source_check_sheet_SL.xlsx",
          "YB": P4 / "forms/source_check_YB/source_check_sheet_YB.xlsx"}
OUT = P4 / "forms/source_consensus_v1"
FIXED = ["id", "PMID", "title", "year", "PubMed", "PMC", "full text open"]
RATED = ["cohorts_used", "evidence", "possible_overlap", "full_text", "status", "note"]
JOINT = ["JOINT: cohorts_used", "JOINT: evidence", "JOINT: status", "JOINT: resolved", "JOINT: reason (one sentence)"]
README = """# P4 source check: joint consensus (v1)

Both source-check sheets have been received and passed the completeness check. The two of you differ on "which cohorts were used" for only {n} of the 195 papers
(or one of you determined it and the other marked it as undeterminable). Please look at these {n} papers **together** and fill in **a single sheet**.

This can be done in the same session as the second consensus round of the mapping audit (`mapping_consensus_v2`). You still cannot see any test result.

## Files

| File | Purpose |
|---|---|
| `source_consensus_sheet.xlsx` | {n} papers. Blue columns give the paper (with PubMed / PMC links); grey columns are the entries of SL and YB; the green columns are filled in by the two of you together. |
| `GUIDE_source_check_v1.md` | The guide, unchanged. |

## What to do

For each paper, together:

1. Compare the two sets of evidence and notes, reopen the full text (or the version one of you found), and decide according to sections 2–3 of the guide.
2. Fill in the green columns: `JOINT: cohorts_used` (codes separated by ";", or `none`; if it truly cannot be determined, leave it empty and choose unclear in status),
   `JOINT: evidence`, `JOINT: status`, `JOINT: resolved` (yes / no), `JOINT: reason` (one sentence).
3. If you still disagree after discussion: write both views in reason. By the rule fixed in advance, the analysis treats the cohort as "used".

Return **one** sheet only, saved as `source_consensus_sheet_joint.xlsx`. Expected time: 15–30 minutes. Do not use AI tools, and do not contact the authors.
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    ws = load_workbook(p)["papers"]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: {h: (v if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]}


def main():
    papers = json.load(open(P4 / "results/posthoc/MA/agreement_source.json"))["consensus"]["papers"]
    S, Y = load(SHEETS["SL"]), load(SHEETS["YB"])
    OUT.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "source_consensus"
    head = FIXED + [f"SL {h}" for h in RATED] + [f"YB {h}" for h in RATED] + JOINT
    ws.append(head)
    blue, grey, green, yellow = (PatternFill("solid", fgColor=c) for c in ("DCE6F1", "EDEDED", "E2EFDA", "FFE699"))
    for j, h in enumerate(head, 1):
        c = ws.cell(1, j)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.fill = blue if h in FIXED else green if h in JOINT else grey
    for p in papers:
        ws.append([S[p][h] for h in FIXED] + [S[p][h] for h in RATED] + [Y[p][h] for h in RATED] + [""] * len(JOINT))
        r = ws.max_row
        for k, h in enumerate(RATED):
            if h in ("cohorts_used", "status") and str(S[p][h]).strip() != str(Y[p][h]).strip():
                ws.cell(r, len(FIXED) + 1 + k).fill = yellow
                ws.cell(r, len(FIXED) + len(RATED) + 1 + k).fill = yellow
        for j in range(1, len(head) + 1):
            ws.cell(r, j).alignment = Alignment(wrap_text=True, vertical="top")
    n = ws.max_row
    col = {h: j for j, h in enumerate(head, 1)}
    for h, opts in (("JOINT: status", "complete,partial,unclear"), ("JOINT: resolved", "yes,no")):
        dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True)
        ws.add_data_validation(dv)
        L = ws.cell(1, col[h]).column_letter
        dv.add(f"{L}2:{L}{n}")
    for j, h in enumerate(head, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 40 if ("evidence" in h or "note" in h or "reason" in h
                                                                         or h == "title") else 16
    ws.freeze_panes = "B2"
    wb.save(OUT / "source_consensus_sheet.xlsx")
    shutil.copy2(P4 / "forms/source_check_v1/GUIDE_source_check_v1.md", OUT / "GUIDE_source_check_v1.md")
    (OUT / "README_source_consensus.md").write_text(README.format(n=len(papers)))
    log = [f"build_source_consensus.py: {len(papers)} papers: {', '.join(papers)}",
           f"source sheets: SL {sha(SHEETS['SL'])}, YB {sha(SHEETS['YB'])}",
           f"agreement_source.json {sha(P4 / 'results/posthoc/MA/agreement_source.json')}"]
    for f in sorted(OUT.iterdir()):
        log.append(f"{sha(f)}  {f.name}")
    (P4 / "forms/source_check_v1_internal/build_log_consensus_v1.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
