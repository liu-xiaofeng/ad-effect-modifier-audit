#!/usr/bin/env python3
"""Human round v1.1: build the adjudicated CONSENSUS annotation (prespecification draft 1.4; addendum_A2_safeguard.txt).
Written before the adjudicated consensus exists. Public abstracts only.

Inputs
  --completed  forms/adjudication_v1.1/adjudication_sheet_completed.csv : the reviewers' filled CONSENSUS rows for the
               disagreeing abstracts (layout of adjudication_sheet.csv: abstract,row_type,pair,fields_differ,
               resolution_reason + coding-sheet columns)
  --prefill    forms/adjudication_v1.1/consensus_prefill.csv : the agreed abstracts (coding-sheet columns + status)
Rules (fixed in advance)
  - From the completed sheet only rows with row_type CONSENSUS are used; blank CONSENSUS rows (no claim, form,
    modifier, exposure, outcome or no_claim_reason) are ignored.
  - A CONSENSUS row whose resolution_reason contains "unresolved" (any case) marks its abstract UNRESOLVED; the whole
    abstract is then left out of the consensus sheet (no partial consensus).
  - A disagreeing abstract (present in the completed sheet's R0 / R1 / ABSTRACT rows) without any usable CONSENSUS row
    is MISSING (not adjudicated) and is also left out.
  - Agreed abstracts come from the prefill. If an abstract also has CONSENSUS rows in the completed sheet, the
    completed rows take precedence (counted and reported).
  - Every H01-H60 must be covered by exactly one of: prefill, completed consensus, unresolved, missing.
Outputs
  --sheet-out  forms/consensus/coding_sheet_consensus.csv (exact coding-sheet columns) and, next to it,
               consensus_status.json (per abstract: source / unresolved / missing; statements found)
  then scripts/human_ingest.py <sheet> <run> -> runs/<run> (unresolved / missing abstracts have no rows -> invalid there)
  and scripts/compile_corpus.py <run> (strict grammar, the default) -> claims/<run>.
Signed statements (reported, not blocking): any file in forms/adjudication_v1.1/ other than the pack files (or a
statement_adjudication.txt that differs from the blank template), and any file in forms/reviewer0/ and forms/reviewer1/
other than the coding sheets.
Prints counts only.
Plan HR2 (2026-12-11), generalization without changing the rules: --key names the key file (default: the round-1 key;
K ids read from the key's "k" field) and is passed on to scripts/human_ingest_v2.py (the generalized copy of the frozen human_ingest.py); with --statement (and --statement-blank) the
round-2 signed statement is reported instead of the round-1 folders.
Plan SN (2026-12-13), generalization without changing the rules: ids may also come from the key's "n" field (N ids), and
--corpus (default: the corpus file of compile_corpus.py) is passed on to compile_corpus.py.
usage: build_consensus.py [--completed F] [--prefill F] [--run human_consensus] [--sheet-out F] [--key F]
                          [--statement F --statement-blank F] [--corpus F]"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
FORMS = MAIN / "forms"
ENV = Path("/path/to/envs")
FIELDS = ["abstract", "no_claim_reason", "ref", "claim", "modifier", "modifier_text", "modifier_type", "symmetric",
          "exposure", "exposure_text", "outcome", "outcome_text", "form", "u_reason", "stronger_in", "xy_direction",
          "evidence", "main_effect", "main_effect_ref", "effect_reported", "n_total", "cohorts", "population", "note"]
CONTENT = ("claim", "form", "modifier", "exposure", "outcome", "no_claim_reason")
PACK = {"README_adjudication.md", "GUIDELINE_P4_v1.1.md", "abstracts_disagree.txt", "adjudication_sheet.csv",
        "consensus_prefill.csv", "statement_adjudication.txt", "adjudication_sheet_completed.csv"}


def read(f):
    with open(f, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def has_content(r):
    return any((r.get(k) or "").strip() for k in CONTENT)


def statements():
    import build_adjudication as ba                                   # blank template text (no data)
    blank = hashlib.sha256(ba.STATEMENT.encode()).hexdigest()
    out = {}
    adj = FORMS / "adjudication_v1.1"
    found = [p.name for p in adj.iterdir() if p.is_file() and p.name not in PACK] if adj.exists() else []
    st = adj / "statement_adjudication.txt"
    if st.exists() and hashlib.sha256(st.read_bytes()).hexdigest() != blank:
        found.append(st.name + " (differs from the blank template)")
    out["adjudication"] = found
    for r, sheet in (("reviewer0", "coding_sheet_reviewer0.csv"), ("reviewer1", "coding_sheet_R1.csv")):
        d = FORMS / r
        out[r] = [p.name for p in d.iterdir() if p.is_file() and p.name != sheet] if d.exists() else []
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--completed", default=str(FORMS / "adjudication_v1.1/adjudication_sheet_completed.csv"))
    ap.add_argument("--prefill", default=str(FORMS / "adjudication_v1.1/consensus_prefill.csv"))
    ap.add_argument("--run", default="human_consensus")
    ap.add_argument("--sheet-out", default=str(FORMS / "consensus/coding_sheet_consensus.csv"))
    ap.add_argument("--key", default=str(FORMS / "human_round_v1/_KEY_human_round_v1.json"))
    ap.add_argument("--statement", default=None)
    ap.add_argument("--statement-blank", default=None)
    ap.add_argument("--corpus", default=None)
    a = ap.parse_args()
    key = json.load(open(a.key))["items"]
    H = sorted(d.get("h") or d.get("k") or d.get("n") for d in key)
    comp, pre = read(a.completed), read(a.prefill)
    for r in comp + pre:
        r["abstract"] = (r.get("abstract") or "").strip().upper()
    disagree = {r["abstract"] for r in comp if r["abstract"]}
    cons = [r for r in comp if (r.get("row_type") or "").strip().upper() == "CONSENSUS" and has_content(r)]
    unresolved = sorted({r["abstract"] for r in comp if (r.get("row_type") or "").strip().upper() == "CONSENSUS"
                         and "unresolved" in (r.get("resolution_reason") or "").lower()})
    cons_by = {}
    for r in cons:
        cons_by.setdefault(r["abstract"], []).append(r)
    pre_by = {}
    for r in pre:
        if r["abstract"] and has_content(r):
            pre_by.setdefault(r["abstract"], []).append(r)
    status, rows, st = {}, [], Counter()
    for h in H:
        if h in unresolved:
            status[h] = "unresolved"
        elif h in cons_by:
            status[h] = "completed_consensus"
            if h in pre_by:
                st["completed_overrides_prefill"] += 1
            rows += cons_by[h]
        elif h in disagree:
            status[h] = "missing"
        elif h in pre_by:
            status[h] = "prefill_agreed"
            rows += pre_by[h]
        else:
            status[h] = "missing"
    st.update(Counter(status.values()))
    st["consensus_rows_written"] = len(rows)
    st["rows_marked_unresolved"] = sum(1 for r in comp if "unresolved" in (r.get("resolution_reason") or "").lower())
    extra = sorted((disagree | set(pre_by)) - set(H) - {""})
    out = Path(a.sheet_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (r.get(k) or "") for k in FIELDS})
    if a.statement:
        sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
        stm = {"adjudication": [Path(a.statement).name + " (differs from the blank template)"]
               if Path(a.statement).exists() and sha(a.statement) != sha(a.statement_blank) else [],
               "reviewer0": [], "reviewer1": []}
    else:
        stm = statements()
    info = dict(run=a.run, completed=str(a.completed), prefill=str(a.prefill), sheet=str(out),
                completed_sha256=hashlib.sha256(open(a.completed, "rb").read()).hexdigest(),
                prefill_sha256=hashlib.sha256(open(a.prefill, "rb").read()).hexdigest(),
                sheet_sha256=hashlib.sha256(open(out, "rb").read()).hexdigest(),
                counts=dict(st), unresolved=unresolved, missing=sorted(h for h, s in status.items() if s == "missing"),
                ids_not_in_key=extra, status=status, signed_statements_found=stm,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    json.dump(info, open(out.parent / "consensus_status.json", "w"), indent=1)
    print(f"consensus: {dict(st)}; unresolved {unresolved}; missing {info['missing']}; ids not in key {extra}")
    print(f"signed statements found: adjudication {len(stm['adjudication'])}, reviewer0 {len(stm['reviewer0'])}, "
          f"reviewer1 {len(stm['reviewer1'])}")
    r1 = subprocess.run([str(ENV / "annot/bin/python"), "-B", str(MAIN / "scripts/human_ingest_v2.py"), str(out), a.run, str(a.key)],
                        capture_output=True, text=True)
    print("ingest:", r1.stdout.strip().splitlines()[-1] if r1.stdout.strip() else r1.stderr[-300:])
    if r1.returncode:
        raise SystemExit("human_ingest failed")
    r2 = subprocess.run([str(ENV / "ana/bin/python"), "-B", str(MAIN / "scripts/compile_corpus.py"), a.run]
                        + (["--corpus", a.corpus] if a.corpus else []),
                        capture_output=True, text=True)
    if r2.returncode:
        print(r2.stderr[-500:])
        raise SystemExit("compile_corpus failed")
    s = json.load(open(MAIN / "claims" / a.run / "summary.json"))
    print(f"compiled claims/{a.run} (grammar {s.get('grammar_file')}): abstracts {s.get('abstracts')}; "
          f"testable {s.get('testable')}")


if __name__ == "__main__":
    main()
