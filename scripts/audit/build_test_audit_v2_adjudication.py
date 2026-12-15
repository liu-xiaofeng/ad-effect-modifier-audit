#!/usr/bin/env python3
"""Test audit v2 (plan OA, section 6): adjudication kit for X.L. Every test on which the two raters differ in Q9 or Q1,
with the abstract, the test as the raters saw it, and both sets of answers and notes (raters shown as A and B).
No result, model name, k, claim id or PMID; the rater -> letter map is kept in the internal folder.
usage: PYTHONPATH=paper/_pylib build_test_audit_v2_adjudication.py"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
KIT, REC = MAIN / "forms/test_audit_v2", MAIN / "forms/test_audit_v2_received"
OUT, KEYD = MAIN / "forms/test_audit_v2_adjudication", MAIN / "forms/test_audit_v2_internal"
if OUT.exists():
    raise SystemExit(f"{OUT} exists; the kit is built once")
ITEMS = ["Q1 claim", "Q2 exposure", "Q3 outcome", "Q4 modifier", "Q5 X-Y direction", "Q6 stronger in", "Q7 population",
         "Q8 own cohort in test", "Q8 which cohort", "Q9 OVERALL", "Q10 reasons", "note"]


def rows(p):
    ws = load_workbook(p)["ratings"]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return {r[0]: dict(zip(H, [(str(v).strip() if v is not None else "") for v in r])) for r in R[1:] if r[0]}


K = rows(KIT / "rating_sheet_test_audit_v2.xlsx")
S = {x: rows(REC / x / f"rating_sheet_test_audit_v2_{x}.xlsx") for x in ("FZ", "XY")}
ids = list(K)
DIS = [i for i in ids if S["FZ"][i]["Q9 OVERALL"] != S["XY"][i]["Q9 OVERALL"] or S["FZ"][i]["Q1 claim"] != S["XY"][i]["Q1 claim"]]
rng = np.random.default_rng(20261211)
A_IS = ("FZ", "XY")[int(rng.integers(2))]
LET = {A_IS: "A", ("XY" if A_IS == "FZ" else "FZ"): "B"}
BY = {v: k for k, v in LET.items()}

# abstract blocks and test blocks as the raters saw them
txt = (KIT / "abstracts_G.txt").read_text(encoding="utf-8")
blocks = {m.group(1): m.group(0) for m in re.finditer(r"### (G\d{3}).*?(?=\n### G\d{3}|\Z)", txt, re.S)}


def abstract_only(aid):
    return blocks[aid].split("\n\n----- ")[0].rstrip()


def test_lines(cid):
    b = blocks[cid[:4]]
    m = re.search(rf"^{cid}   .*?(?=\n\n?G\d{{3}}[a-j]   |\Z)", b, re.S | re.M)
    return m.group(0).rstrip()


OUT.mkdir(parents=True)
parts, done = [], set()
for cid in DIS:
    aid = cid[:4]
    head = "" if aid in done else abstract_only(aid) + "\n\n"
    done.add(aid)
    ans = []
    for L in ("A", "B"):
        r = S[BY[L]][cid]
        ans.append(f"   Rater {L}: " + "; ".join(f"{'Q8 cohort' if h == 'Q8 which cohort' else h.split(' ')[0]} {r[h] or '-'}" for h in ITEMS[:-1]) +
                   f"\n   Rater {L} note: {r['note'] or '-'}")
    parts.append(head + f"----- test {cid} (raters differ in "
                 + " and ".join(q for q in ("Q1", "Q9") if S["FZ"][cid][f"{q} {'claim' if q == 'Q1' else 'OVERALL'}"]
                                != S["XY"][cid][f"{q} {'claim' if q == 'Q1' else 'OVERALL'}"]) + ") -----\n"
                 + test_lines(cid) + "\n\n" + "\n".join(ans))
hdr = (f"P4 test audit v2: adjudication. {len(DIS)} tests from {len(done)} abstracts on which the two raters differ in Q9 "
       "or Q1.\nFor each test: the abstract (once), the test as the raters saw it, and both raters' answers and notes.\n"
       "Give your answers in ADJ_FORM_test_audit_v2.xlsx. The guide is GUIDE_test_audit_v2.md (same as the raters').\n")
(OUT / "abstracts_adjudication.txt").write_text(hdr + "\n\n" + "\n\n\n".join(parts) + "\n", encoding="utf-8")
(OUT / "GUIDE_test_audit_v2.md").write_bytes((KIT / "GUIDE_test_audit_v2.md").read_bytes())

wb = Workbook()
ws = wb.active
ws.title = "adjudication"
info = ["test", "abstract", "A Q1", "A Q9", "A Q10", "B Q1", "B Q9", "B Q10"]
red = [("ADJ Q1 claim", ["yes", "no"], "Does the abstract claim that the X-Y association differs by M? (guide Q1)"),
       ("ADJ Q9 OVERALL", ["strict", "related", "not_a_test"], "Your overall judgment (guide Q9)"),
       ("ADJ Q10 reasons", None, "Required when Q9 is related or not_a_test: codes separated by ';' (guide Q10)"),
       ("ADJ note", None, "One sentence: why (required)")]
ws.append(info + [h for h, *_ in red])
fi, fr = PatternFill("solid", fgColor="E5EFFA"), PatternFill("solid", fgColor="FBE7E4")
for j in range(1, len(info) + len(red) + 1):
    c = ws.cell(1, j)
    c.font, c.alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top")
    c.fill = fi if j <= len(info) else fr
for k, (h, vals, com) in enumerate(red):
    ws.cell(1, len(info) + 1 + k).comment = Comment(com, "audit")
for cid in DIS:
    a, b = S[BY["A"]][cid], S[BY["B"]][cid]
    ws.append([cid, cid[:4], a["Q1 claim"], a["Q9 OVERALL"], a["Q10 reasons"], b["Q1 claim"], b["Q9 OVERALL"], b["Q10 reasons"]]
              + [None] * len(red))
n = len(DIS) + 1
for k, (h, vals, com) in enumerate(red):
    col = ws.cell(1, len(info) + 1 + k).column_letter
    ws.column_dimensions[col].width = 14 if vals else (20 if "Q10" in h else 60)
    if vals:
        dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True, showErrorMessage=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
for j, w in enumerate([8, 8, 7, 11, 16, 7, 11, 16], 1):
    ws.column_dimensions[ws.cell(1, j).column_letter].width = w
ws.freeze_panes = "C2"
wb.save(OUT / "ADJ_FORM_test_audit_v2.xlsx")

(OUT / "README_adjudication.md").write_text(f"""# P4 test audit v2: instructions for the adjudicator

The two raters judged 150 tests independently. For {len(DIS)} tests ({len(done)} abstracts) they differ in Q9 (overall
judgment) or Q1 (does the abstract make the claim); these need your decision.

- `abstracts_adjudication.txt`: the abstract of each test (each abstract once), the test as the raters saw it, and all
  answers and notes of both raters (A, B).
- `ADJ_FORM_test_audit_v2.xlsx`: one row per test; fill in the red columns: Q1, Q9, Q10 (required when Q9 is related
  or not_a_test) and one sentence of reasons.
- `GUIDE_test_audit_v2.md`: the same guide as for the raters (section 4).
- `ADJUDICATOR_STATEMENT_test_audit_v2.txt`: fill in and sign.

Rules: judge from the abstract text and the guide only; do not look up the full text and do not use AI tools; you do
not see, and should not look for, any test result or the model a test came from. You may adopt the answer of A or B,
or give a third one. Save the form as `ADJ_FORM_test_audit_v2_XL.xlsx` and hand it in with the signed statement.
Expected time 1-1.5 hours.
""", encoding="utf-8")
(OUT / "ADJUDICATOR_STATEMENT_test_audit_v2.txt").write_text(f"""P4 test audit v2 (guide v1.1): adjudicator statement

I adjudicated the {len(DIS)} tests in ADJ_FORM_test_audit_v2.xlsx myself, following GUIDE_test_audit_v2.md.
I used only the abstract text, the two raters' answers and notes, and the guide. I did not look up the full papers or any database.
I did not use any AI tool to read the abstracts or to decide an answer.
I did not look at, or try to obtain, the result of any of these tests, or which annotation a test came from.
I had seen aggregate results of the study before this adjudication.

Time spent (hours): ______
File handed in: ADJ_FORM_test_audit_v2_XL.xlsx

Name: ____________________     Signature: ____________________     Date: ____________________
""", encoding="utf-8")

# guard: no result vocabulary in the added text, no model names, no claim ids or PMIDs
key = json.load(open(KEYD / "test_audit_v2_key.json"))["tests"]
ids_re = re.compile("|".join(sorted({re.escape(c) for v in key.values() for cs in v["annotations"].values() for c in cs}
                                    | {rf"\b{v['pmid']}\b" for v in key.values()})))
bad_model = re.compile(r"claude|anthropic|opus|qwen|gemma|gemini|gpt|llama", re.I)
for f in OUT.glob("*.txt"):
    t = f.read_text(encoding="utf-8")
    assert not ids_re.search(t) and not bad_model.search(t), f.name
json.dump(dict(rater_letters=LET, tests=DIS), open(KEYD / "adjudication_key.json", "w"), indent=1)
z = OUT.parent / "test_audit_v2_adjudication.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT.glob("*")):
        zf.write(f, f"test_audit_v2_adjudication/{f.name}")
log = [f"adjudication kit built {__import__('datetime').datetime.now().isoformat(timespec='seconds')}; tests {len(DIS)}; "
       f"abstracts {len(done)}; letters {LET}"] + [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}"
                                                  for f in sorted(OUT.glob("*")) + [z]]
(KEYD / "build_log_adjudication.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
