#!/usr/bin/env python3
"""Source check v1 (plan MA step 3): completeness and code check of a returned sheet. No test result is read.
Checks: fixed columns unchanged against the blank kit sheet; one row per paper (195); cohorts_used = 'none' or valid
codes separated by ';' (not both); possible_overlap blank or valid codes; full_text and status from their lists;
evidence present; note present when the guide requires it (status partial / unclear, any possible_overlap).
usage: PYTHONPATH=scratch/pylib_openpyxl check_source_sheet.py <returned sheet.xlsx>"""
import re
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

sys.dont_write_bytecode = True
P4 = Path(__file__).resolve().parents[2]
BLANK = P4 / "forms/source_check_v1/source_check_sheet.xlsx"
CODES = {"ADNI", "ADNI_DOD", "A4LEARN", "AIBL", "HABS", "HABS_HD", "MCSA", "OASIS", "POINTER", "SCAN"}
FIXED = ["id", "PMID", "title", "year", "PubMed", "PMC", "full text open", "pre-screen hits (leads, not answers)"]
FULL = {"pmc_oa", "institutional", "unavailable"}
STATUS = {"complete", "partial", "unclear"}


def load(p):
    ws = load_workbook(p)["papers"]
    R = list(ws.iter_rows(values_only=True))
    H = list(R[0])
    return H, [{h: (str(v).strip() if v is not None else "") for h, v in zip(H, r)} for r in R[1:] if r[0]]


def codes(s):
    return [c.strip() for c in re.split(r"[;,]", s) if c.strip()]


def main(path):
    H0, B = load(BLANK)
    H, X = load(path)
    probs = []
    if H != H0:
        probs.append(("sheet", f"header differs: {H}"))
    if len(X) != len(B):
        probs.append(("sheet", f"rows {len(X)} (expected {len(B)})"))
    bm = {b["id"]: b for b in B}
    for x in X:
        pid = x["id"]
        b = bm.get(pid)
        if b is None:
            probs.append((pid, "unknown id"))
            continue
        for h in FIXED:
            if x[h] != b[h]:
                probs.append((pid, f"fixed column changed: {h}"))
        cu = codes(x["cohorts_used"])
        if not cu:
            probs.append((pid, "cohorts_used: missing"))
        elif [c.lower() for c in cu] == ["none"]:
            pass
        else:
            bad = [c for c in cu if c not in CODES]
            if bad:
                probs.append((pid, f"cohorts_used: invalid {bad}"))
        po = codes(x["possible_overlap"])
        bad = [c for c in po if c not in CODES and c.lower() != "none"]
        if bad:
            probs.append((pid, f"possible_overlap: invalid {bad}"))
        if not x["evidence"]:
            probs.append((pid, "evidence: missing"))
        if x["full_text"] not in FULL:
            probs.append((pid, f"full_text: {'missing' if not x['full_text'] else 'invalid ' + repr(x['full_text'])}"))
        if x["status"] not in STATUS:
            probs.append((pid, f"status: {'missing' if not x['status'] else 'invalid ' + repr(x['status'])}"))
        need_note = x["status"] in ("partial", "unclear") or any(c.lower() != "none" for c in po)
        if need_note and not x["note"]:
            probs.append((pid, "note: required (partial / unclear / possible_overlap) but empty"))
    ids = [x["id"] for x in X]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    if dup:
        probs.append(("sheet", f"duplicate ids {dup}"))
    print(f"rows {len(X)} (expected {len(B)}); problems {len(probs)}; papers with a problem "
          f"{len({p for p, _ in probs if p != 'sheet'})}")
    print("by type:", dict(Counter(re.sub(r"[:].*", "", m) for _, m in probs)))
    for p, m in probs:
        print(f"  {p}: {m}")


if __name__ == "__main__":
    main(sys.argv[1])
