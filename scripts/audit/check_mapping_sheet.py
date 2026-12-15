#!/usr/bin/env python3
"""Mapping-fidelity audit v1: completeness and code check of a returned rating sheet (no test result is read).
Lists, per test id, missing answers, invalid codes and departures from the guide's rules, so they can be sent back to
the annotator before any agreement is computed.
usage: PYTHONPATH=scratch/pylib_openpyxl check_mapping_sheet.py <returned sheet.xlsx>"""
import re
import sys
from collections import Counter

from openpyxl import load_workbook

sys.dont_write_bytecode = True
ALLOWED = {"Q1 claim": {"yes", "no"}, "Q2 exposure": {"same", "close", "different"},
           "Q3 outcome": {"same", "close", "different"}, "Q4 modifier": {"same", "close", "different"},
           "Q5 X-Y direction": {"agrees", "reversed", "not_stated"}, "Q6 stronger in": {"agrees", "reversed", "not_stated"},
           "Q7 population": {"no_limit", "respected", "broader", "different"},
           "Q8 own cohort in test": {"no", "yes", "cannot_tell"}, "Q9 OVERALL": {"strict", "related", "not_a_test"}}
REASONS = {"region", "measure", "construct", "time", "coding", "population", "direction", "no_claim", "other"}
OK = {"same", "agrees", "no_limit", "respected", "not_stated"}

ws = load_workbook(sys.argv[1])["ratings"]
rows = list(ws.iter_rows(values_only=True))
H = list(rows[0])
probs, nrow = [], 0
for r in rows[1:]:
    if not r[0]:
        continue
    nrow += 1
    d = {h: (str(v).strip() if v is not None else "") for h, v in zip(H, r)}
    cid = d["claim"]
    skip_items = d["Q1 claim"] == "no"
    for h, allowed in ALLOWED.items():
        v = d[h]
        if not v:
            if not (skip_items and h not in ("Q1 claim", "Q9 OVERALL")):
                probs.append((cid, f"{h}: missing"))
        elif v not in allowed:
            probs.append((cid, f"{h}: invalid '{v}'"))
    codes = {c.strip() for c in re.split(r"[;,]", d["Q10 reasons"]) if c.strip()}
    if codes - REASONS:
        probs.append((cid, f"Q10: invalid {sorted(codes - REASONS)}"))
    if d["Q9 OVERALL"] in ("related", "not_a_test") and not codes:
        probs.append((cid, "Q10: required when Q9 is related or not_a_test"))
    if ("other" in codes or d["Q8 own cohort in test"] == "cannot_tell") and not d["note"]:
        probs.append((cid, "note: required for other / cannot_tell"))
    if d["Q8 own cohort in test"] == "yes" and not d["Q8 which cohort"]:
        probs.append((cid, "Q8 which cohort: required when Q8 = yes"))
    items = [d[h] for h in ("Q2 exposure", "Q3 outcome", "Q4 modifier", "Q5 X-Y direction", "Q6 stronger in", "Q7 population")]
    if d["Q9 OVERALL"] == "strict" and (d["Q1 claim"] == "no" or any(v and v not in OK for v in items)) and not d["note"]:
        probs.append((cid, "departure: strict with a non-matching item, no note"))
    if d["Q9 OVERALL"] == "related" and (d["Q1 claim"] == "no" or any(v in ("different", "reversed") for v in items)) and not d["note"]:
        probs.append((cid, "departure: related with no_claim / different / reversed, no note"))
print(f"rows {nrow} (expected 281); problems {len(probs)}; tests with a problem {len({c for c, _ in probs})}")
print("by type:", dict(Counter(p.split(':')[0] for _, p in probs)))
for c, p in probs:
    print(f"  {c}  {p}")
