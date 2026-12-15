#!/usr/bin/env python3
"""Plan MA step 5, second round. The first consensus kit came back as two separate sheets (SL, YB) that still differ
on some tests (Q9 or Q8) and leave 'C: resolved' empty. This kit lists only those tests, with both annotators'
round-2 answers and reasons side by side, for ONE sheet filled together. Reads only the returned sheets; no result.
Writes forms/mapping_consensus_v2/ and a build log in forms/mapping_audit_v1_internal/.
usage: PYTHONPATH=scratch/pylib_openpyxl build_mapping_consensus_v2.py"""
import hashlib
import re
import shutil
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.dont_write_bytecode = True
P4 = Path(__file__).resolve().parents[2]
R2 = {"SL": P4 / "forms/mapping_consensus_v1_SL/consensus_sheet_mapping_audit_SL.xlsx",
      "YB": P4 / "forms/mapping_consensus_v1_YB/consensus_sheet_mapping_audit_YB.xlsx"}
OUT = P4 / "forms/mapping_consensus_v2"
FIXED = ["claim", "abstract", "exposure X", "outcome Y", "modifier M", "direction of X-Y", "modification tested",
         "population", "test cohorts", "own cohort left out"]
ROUND2 = ["C: Q8 own cohort in test", "C: Q9 OVERALL", "C: reason (one sentence)"]
JOINT = ["JOINT: Q8 own cohort in test", "JOINT: Q8 which cohort", "JOINT: Q9 OVERALL", "JOINT: resolved",
         "JOINT: reason (one sentence)"]
KEYS = ("C: Q8 own cohort in test", "C: Q9 OVERALL")
README = """# P4 mapping-fidelity audit: joint consensus, second round (v2)

The first consensus sheet came back as two sheets (one from SL, one from YB), each filled in separately, with the "resolved" column empty. The two sheets still differ on {n} of the 32 items
(Q9 overall judgement or Q8 source cohort). On the other items the two sheets agree, and the agreed decision is used without further discussion.

In this round, please **sit together and fill in a single sheet** to settle these {n} items. During the discussion you still cannot see any test result.

## Files

| File | Purpose |
|---|---|
| `consensus_sheet_v2.xlsx` | {n} tests. Blue columns describe the test; grey columns are the decisions and reasons of SL and YB from the first consensus round; the green columns are filled in by the two of you **jointly**. |
| `abstracts_consensus_v2.txt` | The text and the tests of these abstracts (as before). |
| `GUIDE_mapping_audit_v1.md` | The guide, unchanged. |

## What to do

For each row, together:

1. Compare the two sets of reasons against section 4 of the guide, discuss, and fill in the joint decision in the green columns: `JOINT: Q8` (leave which cohort empty when it is not yes) and `JOINT: Q9`.
2. `JOINT: resolved`: yes = agreement reached; no = still no agreement after discussion.
3. `JOINT: reason`: one sentence. If you still disagree, write both views. By the rule fixed in advance, the analysis takes the **less faithful** category
   (not_a_test < related < strict); the rule is the same for every test, so neither of you needs to give way because of it.

Return **one** sheet only, saved as `consensus_sheet_v2_joint.xlsx`. Expected time: 30–60 minutes. Do not consult the full text or any database, and do not use AI tools.

## Also

The consensus for the source check (`source_consensus_v1`, 3 papers) can be done in the same session.
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    ws = load_workbook(p)["consensus"]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: {h: (v if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]}


def norm(v):
    return str(v).strip().lower()


def main():
    S, Y = load(R2["SL"]), load(R2["YB"])
    assert set(S) == set(Y)
    tests = sorted(t for t in S if any(norm(S[t][k]) != norm(Y[t][k]) for k in KEYS))
    OUT.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "consensus_v2"
    head = FIXED + [f"SL {h}" for h in ROUND2] + [f"YB {h}" for h in ROUND2] + JOINT
    ws.append(head)
    blue, grey, green, yellow = (PatternFill("solid", fgColor=c) for c in ("DCE6F1", "EDEDED", "E2EFDA", "FFE699"))
    for j, h in enumerate(head, 1):
        c = ws.cell(1, j)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.fill = blue if h in FIXED else green if h in JOINT else grey
    for t in tests:
        ws.append([S[t][h] for h in FIXED] + [S[t][h] for h in ROUND2] + [Y[t][h] for h in ROUND2] + [""] * len(JOINT))
        r = ws.max_row
        for k, h in enumerate(ROUND2[:2]):
            if norm(S[t][h]) != norm(Y[t][h]):
                ws.cell(r, len(FIXED) + 1 + k).fill = yellow
                ws.cell(r, len(FIXED) + len(ROUND2) + 1 + k).fill = yellow
        for j in range(1, len(head) + 1):
            ws.cell(r, j).alignment = Alignment(wrap_text=True, vertical="top")
    n = ws.max_row
    col = {h: j for j, h in enumerate(head, 1)}
    for h, opts in (("JOINT: Q8 own cohort in test", "no,yes,cannot_tell"),
                    ("JOINT: Q9 OVERALL", "strict,related,not_a_test"), ("JOINT: resolved", "yes,no")):
        dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True)
        ws.add_data_validation(dv)
        L = ws.cell(1, col[h]).column_letter
        dv.add(f"{L}2:{L}{n}")
    for j, h in enumerate(head, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 40 if "reason" in h else 16
    ws.freeze_panes = "C2"
    wb.save(OUT / "consensus_sheet_v2.xlsx")

    abstracts = sorted({S[t]["abstract"] for t in tests})
    txt = (P4 / "forms/mapping_consensus_v1/abstracts_consensus.txt").read_text()
    parts = re.split(r"(?m)^(?=### F\d{3})", txt)
    keep = [p for p in parts if re.match(r"### (F\d{3})", p) and re.match(r"### (F\d{3})", p).group(1) in abstracts]
    assert len(keep) == len(abstracts)
    (OUT / "abstracts_consensus_v2.txt").write_text(
        f"P4 mapping-fidelity audit, consensus round 2: the {len(abstracts)} abstracts concerned (unchanged).\n\n\n"
        + "".join(keep))
    shutil.copy2(P4 / "forms/mapping_audit_v1/GUIDE_mapping_audit_v1.md", OUT / "GUIDE_mapping_audit_v1.md")
    (OUT / "README_consensus_v2.md").write_text(README.format(n=len(tests)))

    agreed = sorted(set(S) - set(tests))
    log = [f"build_mapping_consensus_v2.py: round-1 consensus sheets returned separately; {len(agreed)} tests agree "
           f"in Q9 and Q8 across the two sheets, {len(tests)} differ: {', '.join(tests)}",
           f"round-1 consensus sheets: SL {sha(R2['SL'])}, YB {sha(R2['YB'])}"]
    for f in sorted(OUT.iterdir()):
        log.append(f"{sha(f)}  {f.name}")
    (P4 / "forms/mapping_audit_v1_internal/build_log_consensus_v2.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
