#!/usr/bin/env python3
"""Plan OE step 4 (provenance/posthoc_OE_original_estimates_20261212.txt; amendment OE-A1): adjudication pack.

Agreement rule (plan step 4): the two extractions of a claim agree if they agree on E1 (analysis found), on E4 (metric) and
on every number that both report, after rounding to the precision printed (the coarser of the two printed values; numbers
parsed after the normalization of scripts/audit/check_oe_sheet.py; non-numeric printed forms such as "<0.001" compared as
text). Claims that do not agree go to the adjudicator, with the two extractions labelled A and B at random per claim
(seed 20261214), so that the adjudicator does not know which extractor is which. Agreeing claims are pre-filled
(numbers reported by only one extraction are carried over). The P013 dissertation sheets (OE-A1) are handled the same way
as one extra claim, P013a-dissertation. Reads the archived returns (forms/original_estimates_v1_received/20261213_0044/)
and the issued sheets; no study result. Writes forms/original_estimates_v1_adjudication/ (+ zip) and the A/B key to
forms/original_estimates_v1_internal/. Prints counts only.
usage: PYTHONPATH=scratch/pylib_openpyxl build_oe_adjudication.py"""
import hashlib
import json
import re
import shutil
import sys
import zipfile
from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts" / "audit"))
import check_oe_sheet as C  # noqa: E402  (normalization and item lists, unchanged)

REC = MAIN / "forms/original_estimates_v1_received/20261213_0044"
OUT = MAIN / "forms/original_estimates_v1_adjudication"
KEYD = MAIN / "forms/original_estimates_v1_internal"
SEED = 20261214
if OUT.exists():
    raise SystemExit(f"{OUT} exists; built once")


def load(f):
    wb = load_workbook(f)
    H, R = C.rows(wb["claims"])
    return H, {r["claim"]: r for r in R}, {p["paper"]: p for p in C.rows(wb["papers"])[1]}


def num(v):
    v = C.norm_num(v)
    m = re.fullmatch(r"([-+]?)(\d*\.?\d+)(?:e([-+]?\d+))?(%?)", v, re.I)
    if not m:
        return None
    try:
        d = Decimal(m.group(1) + m.group(2) + (("e" + m.group(3)) if m.group(3) else ""))
    except InvalidOperation:
        return None
    return d, -d.as_tuple().exponent if d.as_tuple().exponent < 0 else 0, m.group(4)


def same_number(a, b):
    na, nb = num(a), num(b)
    if na is None or nb is None:
        return C.norm_num(a).lower() == C.norm_num(b).lower()
    if na[2] != nb[2]:
        return False
    q = Decimal(1).scaleb(-min(na[1], nb[1]))
    return na[0].quantize(q) == nb[0].quantize(q)


def compare(a, b):
    diff = []
    for h in ("E1 analysis found", "E4 metric"):
        if a.get(h, "") != b.get(h, ""):
            diff.append(h)
    for h in C.NUM:
        va, vb = a.get(h, ""), b.get(h, "")
        if va and vb and not same_number(va, vb):
            diff.append(h)
    return diff


def main():
    iss, YH, SL = {}, {}, {}
    H = None
    for b in range(1, 7):
        H, I, IP = load(MAIN / f"forms/original_estimates_v1/extraction_sheet_batch{b}.xlsx")
        _, Y, YP = load(next((REC / "YH").glob(f"extraction_sheet_batch{b}_*.xlsx")))
        _, S, SP = load(next((REC / "SL").glob(f"extraction_sheet_batch{b}_*.xlsx")))
        iss.update(I)
        YH.update(Y)
        SL.update(S)
    Hd, Id, _ = load(MAIN / "forms/original_estimates_v1_P013/extraction_sheet_P013_dissertation.xlsx")
    _, Yd, _ = load(REC / "P013_YH/extraction_sheet_P013_dissertation_N47.xlsx")
    _, Sd, _ = load(REC / "P013_SL/extraction_sheet_P013_dissertation_R27.xlsx")
    iss["P013a-dissertation"] = dict(Id["P013a"], claim="P013a-dissertation")
    YH["P013a-dissertation"] = dict(Yd["P013a"], claim="P013a-dissertation")
    SL["P013a-dissertation"] = dict(Sd["P013a"], claim="P013a-dissertation")
    BLUE, RED = H[:C.BLUE], H[C.BLUE:]
    EXTRA = "source pages (dissertation)"
    ids = sorted(iss)
    assert len(ids) == 282 and set(ids) == set(YH) == set(SL)
    rng = np.random.default_rng(SEED)
    ab, diffs, agree = {}, {}, []
    for cid in ids:
        ab[cid] = "YH" if rng.random() < 0.5 else "SL"         # extractor shown as A
        d = compare(YH[cid], SL[cid])
        if d:
            diffs[cid] = d
        else:
            agree.append(cid)
    key = json.load(open(KEYD / "original_estimates_v1_key.json"))
    papers = {}
    for b in range(1, 7):
        _, _, IP = load(MAIN / f"forms/original_estimates_v1/extraction_sheet_batch{b}.xlsx")
        papers.update(IP)
    OUT.mkdir(parents=True)
    FI, FA, FB, FF = (PatternFill("solid", fgColor=c) for c in ("E5EFFA", "F3F3F3", "FFFFFF", "FBE7E4"))
    wb = Workbook()
    ws = wb.active
    ws.title = "adjudication"
    heads = ["claim", "row", "fields differ", "reason"] + [h for h in BLUE if h != "claim"] + RED + [EXTRA, "PubMed", "PMC"]
    ws.append(heads)
    for j, h in enumerate(heads, 1):
        c = ws.cell(1, j)
        c.font, c.alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[c.column_letter].width = {"claim (as recorded)": 36, "abstract sentence(s)": 50, "fields differ": 30,
                                                        "reason": 40, "note": 36}.get(h, 12)
    for cid in sorted(diffs):
        A, B = (YH, SL) if ab[cid] == "YH" else (SL, YH)
        pid = cid[:4]
        p = papers.get(pid, {})
        for tag, src, fill in (("A", A, FA), ("B", B, FB), ("FINAL", None, FF)):
            row = [cid, tag, ", ".join(diffs[cid]) if tag != "FINAL" else "", ""]
            row += [iss[cid].get(h, "") if tag != "FINAL" else "" for h in BLUE if h != "claim"]
            row += [(src[cid].get(h, "") if src else "") for h in RED]
            row += [(src[cid].get(EXTRA, "") if src else ""), p.get("PubMed", ""), p.get("PMC", "")]
            ws.append(row)
            for c in ws[ws.max_row]:
                c.fill = fill
                c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    ps = wb.create_sheet("agreed (no action)")
    ps.append(["claim", "status"] + RED)
    for cid in agree:
        merged = {h: (YH[cid].get(h, "") or SL[cid].get(h, "")) for h in RED}
        ps.append([cid, "agreed - no action"] + [merged[h] for h in RED])
    cs = wb.create_sheet("codes")
    cs.append(["item", "allowed values"])
    for h in RED:
        cs.append([h, ", ".join(sorted(C.CAT[h])) if h in C.CAT else "number as printed" if h in C.NUM else "free text"])
    wb.save(OUT / "adjudication_sheet_OE.xlsx")
    shutil.copy2(MAIN / "forms/original_estimates_v1/GUIDE_original_estimates_v1.md", OUT / "GUIDE_original_estimates_v1.md")
    shutil.copy2(MAIN / "forms/original_estimates_v1_P013/Alotaibi_2022_PhD_Sheffield_P013.pdf"
                 if (MAIN / "forms/original_estimates_v1_P013/Alotaibi_2022_PhD_Sheffield_P013.pdf").exists() else Path("/dev/null"),
                 OUT / "P013_dissertation.pdf")
    by = Counter(f for d in diffs.values() for f in d)
    npap = len({c[:4] for c in diffs})
    (OUT / "README_adjudication_OE.md").write_text(f"""# P4 original estimates (v1): adjudication instructions

The two extractors independently extracted {len(ids) - 1} claims (plus the dissertation record of P013). A claim counts as agreeing if the two extractions agree on E1, on E4 and on every number that both filled in (at the precision printed in the paper); these claims are pre-filled and need no action (sheet `agreed (no action)`, {len(agree)} claims).

**{len(diffs)} claims** ({npap} papers) do not agree; for these, please read the paper and decide.

## Files

| File | Use |
|---|---|
| `adjudication_sheet_OE.xlsx` | Sheet `adjudication`: three rows per disagreeing claim: rows `A` and `B` are the entries of the two extractors (labeled A and B at random; you do not know who is who), and you fill in the `FINAL` row. Column `fields differ` lists the items that differ. The blue information and the PubMed / PMC links are on the right of each row. |
| `GUIDE_original_estimates_v1.md` | The guide, the same file as used for the extraction. |
| `P013_dissertation.pdf` | The doctoral dissertation for P013 (section 5.1), for the claim `P013a-dissertation`. |
| `statement_adjudication_OE.txt` | Adjudication statement; fill in and sign. |

## What to do

1. Open the paper of each claim (PubMed or PMC link; if it does not open, use the institutional access of the university library) and compare rows A and B.
2. In the `FINAL` row, fill in **all red items** (not only those that differ): you may copy A or B, or give a third answer from the paper; copy numbers as printed in the paper.
3. In the `reason` column of the `FINAL` row, write a one-sentence reason (for example "E5: the interaction term is in the second model of Table 3; A took the unadjusted model").
4. If you cannot decide, write "unresolved" and the reason in `reason`.
5. Save the workbook as `adjudication_sheet_OE_<your initials>.xlsx` and return it with the signed statement.

Expected time: 5–10 minutes per claim, about {round(len(diffs) * 7.5 / 60)} hours in all, in several sessions if you like.

## Rules

- The adjudicator may not adjudicate a batch he or she extracted; use only the paper and its supplementary material (for P013, the dissertation).
- Do not use any AI tool, do not contact the authors of the papers and do not look at any result of this study.
- Do not discuss individual papers with the extractors.
""", encoding="utf-8")
    (OUT / "statement_adjudication_OE.txt").write_text("""P4 original estimates v1 (guide v1.0): adjudicator statement

I adjudicated the claims listed in adjudication_sheet_OE.xlsx myself, from the full texts and supplementary material of
the papers (for P013a-dissertation, the dissertation), following GUIDE_original_estimates_v1.md. I did not extract any of
these papers myself in this study. I did not know which extractor was A and which was B. I did not use any AI tool,
did not contact the authors of the papers and did not see any result of the study (any test, estimate or outcome of any
claim). For every claim, the FINAL row is complete and carries a reason.

Claims adjudicated: ______     Left unresolved: ______     Time spent (hours): ______

Name: ____________________     Role / affiliation: ____________________
Signature: ____________________     Date: ____________________
""", encoding="utf-8")
    json.dump(dict(seed=SEED, a_is=ab, disagree={c: diffs[c] for c in sorted(diffs)}, agree=agree),
              open(KEYD / "oe_adjudication_key.json", "w"), indent=1)
    z = MAIN / "forms/original_estimates_v1_adjudication.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(OUT.glob("*")):
            zf.write(f, f"original_estimates_v1_adjudication/{f.name}")
    log = dict(built=datetime.now().isoformat(timespec="seconds"), claims=len(ids), agree=len(agree), disagree=len(diffs),
               papers_with_disagreement=npap, fields=dict(by.most_common()),
               e1_agree=sum(YH[c].get("E1 analysis found") == SL[c].get("E1 analysis found") for c in ids),
               e4_agree=sum(YH[c].get("E4 metric") == SL[c].get("E4 metric") for c in ids),
               sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.glob("*")) + [z]})
    (KEYD / "build_log_oe_adjudication.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({k: v for k, v in log.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    main()
