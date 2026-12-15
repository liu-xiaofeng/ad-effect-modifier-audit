#!/usr/bin/env python3
"""Plan OE step 3 (provenance/posthoc_OE_original_estimates_20261212.txt): completeness and code check of a returned
extraction workbook (no study result is read). Lists, per claim, missing answers, invalid codes, numbers that do not parse
and departures from the guide's rules, so that they can go back to the extractor before any comparison. Also checks
that the blue (descriptive) columns are those of the issued sheet.
Revision 2026-12-12 (after the first sheets came back, before any comparison): numbers in scientific notation as printed
(e.g. "−9.8×10−6", "2.2e−2") are accepted, and E13 / E15 may stay empty for a claim whose paper has no full text.
usage: PYTHONPATH=scratch/pylib_openpyxl check_oe_sheet.py <returned workbook.xlsx> <batch number>"""
import re
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
CAT = {"E1 analysis found": {"interaction_test", "subgroup_estimates", "both", "mentioned_only", "not_found"},
       "E2 design": {"cross_sectional", "longitudinal", "other"},
       "E3 model": {"linear", "logistic", "cox", "correlation", "other"},
       "E4 metric": {"unstandardized_beta", "standardized_beta", "correlation_r", "odds_ratio", "hazard_ratio", "other"},
       "E13 figure only": {"yes", "no"}, "E14 direction": {"agrees", "reversed", "unclear", "not_applicable"},
       "E15 hypothesis": {"yes", "no", "not_stated"}}
NUM = [f"E{k} {f}" for k in (5, 6, 7, 8) for f in ("est", "se", "ci_low", "ci_high", "p")] + ["E6 n", "E7 n", "E8 N", "E11 SD X", "E11 SD Y"]
NUMRE = re.compile(r"^[<>≤≥]?\s*[-+]?\d*\.?\d+(e[-+]?\d+)?%?$", re.I)   # leading + and trailing % as printed


def norm_num(v):
    """printed forms of one number -> plain text: unicode minus signs, thin spaces, 'x 10^-6' / '×10−6' notation."""
    v = v.replace(",", "").replace("\u2009", "").replace(" ", "")
    v = re.sub(r"[−–]", "-", v)
    v = re.sub(r"[×xX\*·]10\^?(-?\+?\d+)$", r"e\1", v)
    return v
BLUE = 14


def rows(ws):
    R = list(ws.iter_rows(values_only=True))
    H = [str(h) for h in R[0]]
    return H, [{h: ("" if v is None else str(v).strip()) for h, v in zip(H, r)} for r in R[1:] if r[0]]


def main():
    f, b = Path(sys.argv[1]), int(sys.argv[2])
    wb, iss = load_workbook(f), load_workbook(MAIN / f"forms/original_estimates_v1/extraction_sheet_batch{b}.xlsx")
    H, C = rows(wb["claims"])
    Hi, Ci = rows(iss["claims"])
    _, P = rows(wb["papers"])
    probs = []
    if [r["claim"] for r in C] != [r["claim"] for r in Ci]:
        probs.append(("sheet", "claim rows differ from the issued sheet (added, removed or reordered)"))
    changed = sum(1 for a, c in zip(Ci, C) for h in Hi[:BLUE] if a[h] != c.get(h, ""))
    if changed:
        probs.append(("sheet", f"{changed} descriptive (blue) cells differ from the issued sheet"))
    nofull = {p["paper"] for p in P if p.get("full_text") == "no"}
    for p in P:
        for h, ok in (("full_text", {"yes", "no"}), ("supplement", {"checked", "none_exists", "not_accessible"})):
            if p.get(h, "") not in ok:
                probs.append((p["paper"], f"papers sheet {h}: missing or invalid '{p.get(h, '')}'"))
    for r in C:
        cid = r["claim"]
        e1 = r.get("E1 analysis found", "")
        for h, ok in CAT.items():
            v = r.get(h, "")
            if not v and not (e1 in ("not_found", "mentioned_only") and h in ("E2 design", "E3 model", "E4 metric")) \
                    and not (e1 == "not_found" and h in ("E13 figure only", "E15 hypothesis")):
                probs.append((cid, f"{h}: missing"))
            elif v and v not in ok:
                probs.append((cid, f"{h}: invalid '{v}'"))
        for h in NUM:
            v = r.get(h, "")
            if v and not NUMRE.match(norm_num(v)):
                probs.append((cid, f"{h}: not a number as printed '{v}'"))
        has = {k: any(r.get(f"E{k} {x}", "") for x in ("est", "se", "ci_low", "ci_high", "p")) for k in (5, 6, 7, 8)}
        anynum = any(has.values())
        if e1 in ("not_found", "mentioned_only") and anynum:
            probs.append((cid, f"E1 {e1} but numbers recorded"))
        if e1 in ("not_found", "mentioned_only") and r.get("E14 direction") not in ("", "not_applicable"):
            probs.append((cid, "E14 should be not_applicable when E1 is not_found or mentioned_only"))
        if e1 in ("interaction_test", "both") and not has[5] and r.get("E13 figure only") != "yes":
            probs.append((cid, "E1 says an interaction test, but E5 is empty (and not figure-only)"))
        if e1 in ("subgroup_estimates", "both") and not (has[6] and has[7]) and r.get("E13 figure only") != "yes":
            probs.append((cid, "E1 says subgroup estimates, but E6 or E7 is empty (and not figure-only)"))
        if anynum and not r.get("E12 location", ""):
            probs.append((cid, "numbers recorded but E12 location empty"))
        if anynum and not r.get("E4 metric", ""):
            probs.append((cid, "numbers recorded but E4 metric empty"))
        if r["paper"] in nofull and e1 != "not_found":
            probs.append((cid, "paper without full text, but E1 is not not_found"))
        for k in (5, 6, 7, 8):
            lo, hi = r.get(f"E{k} ci_low", ""), r.get(f"E{k} ci_high", "")
            if bool(lo) != bool(hi):
                probs.append((cid, f"E{k}: only one CI limit"))
    by = Counter(p[1].split(":")[0] for p in probs)
    print(f"claims {len(C)} (issued {len(Ci)}); papers {len(P)}; problems {len(probs)}; claims or papers with a problem "
          f"{len({p[0] for p in probs})}")
    print("by type:", dict(by.most_common()))
    for p in probs:
        print("  ", p[0], "-", p[1])


if __name__ == "__main__":
    main()
