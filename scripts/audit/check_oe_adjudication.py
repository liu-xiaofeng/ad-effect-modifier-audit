#!/usr/bin/env python3
"""Plan OE step 4 (provenance/posthoc_OE_original_estimates_20261212.txt): integrity and completeness check of the returned
adjudication workbook, before any analysis. No study result is read.

Checks: (1) the issued workbook (taken from the issued zip, sha in build_log_oe_adjudication.json) and the returned one have
the same sheets, headers and row sequence; the A and B rows, the 'agreed (no action)' sheet and the 'codes' sheet are
unchanged; (2) every FINAL row passes the item rules of scripts/audit/check_oe_sheet.py (codes, numbers as printed, the
consistency rules) and carries a reason; 'unresolved' is counted; (3) FINAL cells left empty where A and B agreed on a
value are listed (possible omissions); (4) for each differing field, whether FINAL took the value of A, of B, or a third
value (counts only), and, via the A/B key, the agreement of each extractor with FINAL.
usage: PYTHONPATH=scratch/pylib_openpyxl check_oe_adjudication.py <returned workbook.xlsx> [<second returned workbook.xlsx>]"""
import io
import re
from decimal import Decimal, InvalidOperation
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts" / "audit"))
import check_oe_sheet as C  # noqa: E402

# num / same_number copied verbatim from build_oe_adjudication.py (that module refuses to import once built)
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


ZIP = MAIN / "forms/original_estimates_v1_adjudication.zip"
KEY = MAIN / "forms/original_estimates_v1_internal/oe_adjudication_key.json"


def cells(wb):
    return {ws.title: [[("" if v is None else str(v).strip()) for v in r] for r in ws.iter_rows(values_only=True)]
            for ws in wb.worksheets}


def final_rule_problems(r):
    """the per-claim rules of check_oe_sheet.main, applied to one FINAL row (dict header -> value)."""
    probs = []
    e1 = r.get("E1 analysis found", "")
    for h, ok in C.CAT.items():
        v = r.get(h, "")
        if not v and not (e1 in ("not_found", "mentioned_only") and h in ("E2 design", "E3 model", "E4 metric")) \
                and not (e1 == "not_found" and h in ("E13 figure only", "E15 hypothesis")):
            probs.append(f"{h}: missing")
        elif v and v not in ok:
            probs.append(f"{h}: invalid")
    for h in C.NUM:
        v = r.get(h, "")
        if v and not C.NUMRE.match(C.norm_num(v)):
            probs.append(f"{h}: not a number as printed")
    has = {k: any(r.get(f"E{k} {x}", "") for x in ("est", "se", "ci_low", "ci_high", "p")) for k in (5, 6, 7, 8)}
    anynum = any(has.values())
    if e1 in ("not_found", "mentioned_only") and anynum:
        probs.append("E1 not_found/mentioned_only but numbers recorded")
    if e1 in ("not_found", "mentioned_only") and r.get("E14 direction") not in ("", "not_applicable"):
        probs.append("E14 should be not_applicable")
    if e1 in ("interaction_test", "both") and not has[5] and r.get("E13 figure only") != "yes":
        probs.append("E1 interaction test but E5 empty")
    if e1 in ("subgroup_estimates", "both") and not (has[6] and has[7]) and r.get("E13 figure only") != "yes":
        probs.append("E1 subgroup estimates but E6 or E7 empty")
    if anynum and not r.get("E12 location", ""):
        probs.append("numbers but E12 location empty")
    if anynum and not r.get("E4 metric", ""):
        probs.append("numbers but E4 metric empty")
    for k in (5, 6, 7, 8):
        if bool(r.get(f"E{k} ci_low", "")) != bool(r.get(f"E{k} ci_high", "")):
            probs.append(f"E{k}: only one CI limit")
    return probs


def same(h, a, b):
    if h in C.NUM:
        return (not a and not b) or (bool(a) and bool(b) and same_number(a, b))
    return a == b


def main():
    f = Path(sys.argv[1])
    with zipfile.ZipFile(ZIP) as z:
        iss = cells(load_workbook(io.BytesIO(z.read("original_estimates_v1_adjudication/adjudication_sheet_OE.xlsx"))))
    ret = cells(load_workbook(f))
    out = {}
    if len(sys.argv) > 2:
        other = cells(load_workbook(sys.argv[2]))

        def flat(wbc):
            return {(s, i, j): v for s, R in wbc.items() for i, r in enumerate(R) for j, v in enumerate(r) if v}
        fa, fo = flat(ret), flat(other)
        out["cells differing between the two returned workbooks"] = sum(fa.get(k, "") != fo.get(k, "") for k in set(fa) | set(fo))
    probs = []
    if list(ret) != list(iss):
        probs.append(f"sheets differ: {list(ret)} vs issued {list(iss)}")
    for s in ("agreed (no action)", "codes"):
        if ret.get(s) != iss.get(s):
            probs.append(f"sheet '{s}' changed")
    Ri, Rr = iss["adjudication"], ret["adjudication"]
    H = Ri[0]
    if Rr[0][:len(H)] != H:
        probs.append("adjudication headers changed")
    seq_i = [(r[0], r[1]) for r in Ri[1:] if r[0]]
    seq_r = [(r[0], r[1]) for r in Rr[1:] if r and r[0]]
    if seq_i != seq_r:
        probs.append("claim/row sequence differs from the issued sheet")
    RED = H[H.index("E1 analysis found"):H.index("source pages (dissertation)") + 1]
    rows_i = {(r[0], r[1]): dict(zip(H, r)) for r in Ri[1:] if r[0]}
    rows_r = {(r[0], r[1]): dict(zip(H, list(r) + [""] * (len(H) - len(r)))) for r in Rr[1:] if r and r[0]}
    ab_changed = sum(1 for k, v in rows_i.items() if k[1] in ("A", "B") for h in H if rows_r.get(k, {}).get(h, "") != v[h])
    if ab_changed:
        probs.append(f"{ab_changed} cells of A/B rows changed")
    key = json.load(open(KEY))
    claims = sorted({k[0] for k in rows_i})
    fprob, noreason, unresolved, omitted = {}, [], [], Counter()
    pick, ext_ok, ext_n = Counter(), Counter(), Counter()
    for cid in claims:
        A, Bv, F = rows_i[(cid, "A")], rows_i[(cid, "B")], rows_r.get((cid, "FINAL"), {})
        p = final_rule_problems(F)
        if p:
            fprob[cid] = p
        if not F.get("reason", ""):
            noreason.append(cid)
        if "unresolved" in F.get("reason", "").lower():
            unresolved.append(cid)
        for h in RED:
            if A.get(h, "") and same(h, A[h], Bv.get(h, "")) and not F.get(h, ""):
                omitted[h] += 1
        diff = key["disagree"][cid]
        who = {"A": key["a_is"][cid], "B": "SL" if key["a_is"][cid] == "YH" else "YH"}
        for h in diff:
            fa, fb = same(h, F.get(h, ""), A.get(h, "")), same(h, F.get(h, ""), Bv.get(h, ""))
            pick["A" if fa and not fb else "B" if fb and not fa else "both" if fa and fb else "third"] += 1
        for h in ["E1 analysis found", "E4 metric"] + C.NUM:
            for t, row in (("A", A), ("B", Bv)):
                if row.get(h, "") or F.get(h, ""):
                    ext_n[who[t]] += 1
                    ext_ok[who[t]] += same(h, row.get(h, ""), F.get(h, ""))
    out.update({"claims": len(claims), "integrity problems": probs, "FINAL rows with a rule problem": len(fprob),
                "rule problems by type": dict(Counter(x.split(":")[0] for v in fprob.values() for x in v).most_common()),
                "FINAL rows without reason": len(noreason), "unresolved": len(unresolved),
                "FINAL empty where A and B agreed on a value (cells, by item)": dict(omitted.most_common()),
                "differing fields resolved to": dict(pick),
                "extractor agreement with FINAL over E1, E4 and numbers (disagreeing claims only)":
                    {k: f"{ext_ok[k]}/{ext_n[k]}" for k in sorted(ext_n)}})
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if fprob:
        print("claims with a rule problem:", ", ".join(f"{c} ({'; '.join(v)})" for c, v in sorted(fprob.items())))
    if noreason:
        print("claims without reason:", ", ".join(noreason))


if __name__ == "__main__":
    main()
