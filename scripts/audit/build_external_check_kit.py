#!/usr/bin/env python3
"""Plan XR (provenance/posthoc_XR_external_rater_20261211.txt): kit for the rater outside the author group.
Samples 40 tests of plan MA and 40 single-model tests of plan OA (seed 20261211), copies each test exactly as its own
kit showed it (text block and blue columns; only the ids and the batch change), shuffles the abstracts and writes
forms/external_check_v1/ + zip; the key (new id -> source, old id) goes to forms/external_check_v1_internal/.
Reads the two kits, their keys and the membership of the ensemble's paired families (no verdict, e-value, estimate or
rating). Builds once.
usage: PYTHONPATH=paper/_pylib build_external_check_kit.py"""
import difflib
import hashlib
import json
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
PLAN = MAIN / "provenance/posthoc_XR_external_rater_20261211.txt"
SHA = (MAIN / "provenance/posthoc_XR_external_rater_20261211.sha256").read_text().split()[0]
assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == SHA, "plan changed"
SEED, N_A, N_B, N_BATCH = 20261211, 40, 40, 2
KIT, KEYD = MAIN / "forms/external_check_v1", MAIN / "forms/external_check_v1_internal"
SRC = {"A": dict(kit=MAIN / "forms/mapping_audit_v1", abstracts="abstracts_F.txt", sheet="rating_sheet_mapping_audit.xlsx"),
       "B": dict(kit=MAIN / "forms/test_audit_v2", abstracts="abstracts_G.txt", sheet="rating_sheet_test_audit_v2.xlsx")}
if KIT.exists():
    raise SystemExit(f"{KIT} exists; the kit is built once")

# ------------------------------------------------------------------------------------------------ frames
import analyze_main_A1 as A  # noqa: E402


def tkey(c):
    r = c["record"]["readings"]
    return json.dumps([str(c["pmid"]), r.get("R2"), r.get("ME"), sorted(c["sources"])], sort_keys=True, default=list)


De = A.load("confirm_ensemble_v1")
CLe = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
r2, me = De["fam"]["F-R2"]["discovered"], De["fam"]["F-ME"]["discovered"]
ens_keys = {tkey(CLe[c]) for c in r2 if c in me}
mkey = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
okey = json.load(open(MAIN / "forms/test_audit_v2_internal/test_audit_v2_key.json"))["tests"]
frameA = sorted(mkey)
frameB = sorted(t for t, v in okey.items() if v["test_key"] not in ens_keys)
assert len(frameA) == 281 and len(frameB) == 82, (len(frameA), len(frameB))
rng = np.random.default_rng(SEED)
selA = sorted(rng.choice(frameA, N_A, replace=False).tolist())
selB = sorted(rng.choice(frameB, N_B, replace=False).tolist())
SEL = [("A", t, str(mkey[t]["pmid"]), mkey[t]["abstract"]) for t in selA] + \
      [("B", t, str(okey[t]["pmid"]), okey[t]["abstract"]) for t in selB]

# ------------------------------------------------------------------------------------------------ parse the two kits
def parse(path):
    """abstract id -> (year, text lines without header, {test id: block lines})."""
    txt = path.read_text(encoding="utf-8")
    out = {}
    for blk in re.split(r"\n(?=### )", txt)[1:]:
        lines = blk.rstrip("\n").split("\n")
        m = re.match(r"### (\S+)\s+\(published (\d{4})\)\s+batch \d+$", lines[0])
        assert m, lines[0]
        i = next(k for k, l in enumerate(lines) if l.startswith("----- "))
        body = lines[1:i]
        while body and not body[-1].strip():
            body.pop()
        tests, cur = {}, None
        for l in lines[i + 1:]:
            mm = re.match(r"^([FG]\d{3}[a-z])\s{3}record taken from", l)
            if mm:
                cur = mm.group(1)
                tests[cur] = [l]
            elif cur and l.strip():
                tests[cur].append(l)
        out[m.group(1)] = (m.group(2), body, tests)
    return out


P = {s: parse(d["kit"] / d["abstracts"]) for s, d in SRC.items()}


def sheet_rows(path):
    ws = load_workbook(path)["ratings"]
    R = list(ws.iter_rows(values_only=True))
    return list(R[0]), {r[0]: list(r) for r in R[1:] if r[0]}


SH = {s: sheet_rows(d["kit"] / d["sheet"]) for s, d in SRC.items()}
assert SH["A"][0] == SH["B"][0]
HEAD = SH["A"][0]
NBLUE = HEAD.index("Q1 claim")

# ------------------------------------------------------------------------------------------------ group, shuffle, renumber
by_pmid = {}
for s, t, pm, ab in SEL:
    by_pmid.setdefault(pm, []).append((s, t, ab))
pmids = sorted(by_pmid, key=int)
order = [pmids[i] for i in rng.permutation(len(pmids))]
KEY, ROWS, BLOCKS = {}, [], []
ntests = sum(len(v) for v in by_pmid.values())
cum = 0
for k, pm in enumerate(order, start=1):
    aid = f"X{k:03d}"
    items = sorted(by_pmid[pm], key=lambda x: (x[0], x[1]))
    texts = {(P[s][ab][0], tuple(P[s][ab][1])) for s, _, ab in items}
    assert len(texts) == 1, f"abstract text differs between kits for {aid}"
    year, body = next(iter(texts))
    batch = 1 if cum < ntests / 2 else 2
    tests = []
    for j, (s, t, ab) in enumerate(items):
        nid = f"{aid}{chr(97 + j)}"
        blk = P[s][ab][2][t]
        assert blk[0].startswith(t + "   ")
        tests.append("\n".join([nid + blk[0][len(t):]] + blk[1:]))
        row = SH[s][1][t]
        assert row[1] == ab
        ROWS.append([nid, aid, batch] + row[3:NBLUE])
        KEY[nid] = dict(source={"A": "MA", "B": "OA"}[s], old_id=t, old_abstract=ab, pmid=pm, abstract=aid, batch=batch)
    cum += len(items)
    n = len(items)
    BLOCKS.append(f"### {aid}   (published {year})   batch {batch}\n" + "\n".join(body)
                  + f"\n\n----- {n} test{'s' if n > 1 else ''} to check for {aid} -----\n" + "\n\n".join(tests))

# ------------------------------------------------------------------------------------------------ write kit
KIT.mkdir(parents=True)
KEYD.mkdir(parents=True, exist_ok=True)
hdr = ("P4 external check v1: abstracts and the tests to check\n"
       f"{len(order)} abstracts (X001-X{len(order):03d}), {len(ROWS)} tests, in {N_BATCH} batches. Read GUIDE_external_check_v1.md first.\n"
       "Rate each test in rating_sheet_external_check_v1.xlsx (one row per test).\n")
(KIT / "abstracts_X.txt").write_text(hdr + "\n\n" + "\n\n\n".join(BLOCKS) + "\n", encoding="utf-8")

g1 = (SRC["B"]["kit"] / "GUIDE_test_audit_v2.md").read_text(encoding="utf-8")
REPL = [("# Test audit v2: guide for the raters", "# External check v1: guide for the rater"),
        ("used unchanged for the test audit v2 of 10 December 2026 (only the counts, file\n"
         "names and batch numbers differ, and Appendix A defines one more variable).",
         "used unchanged for the test audit v2 of 10 December 2026 (Appendix A defines one more variable)\n"
         "and for this external check of 11 December 2026 (only the counts, file names and batch numbers differ)."),
        ("`abstracts_G.txt`", "`abstracts_X.txt`"), ("for all 150 tests", f"for all {len(ROWS)} tests"),
        ("| `G012b` | Test id: abstract G012, second test.", "| `X012b` | Test id: abstract X012, second test."),
        ("`rating_sheet_test_audit_v2.xlsx`", "`rating_sheet_external_check_v1.xlsx`"),
        ('(column "batch", 1 to 4)', f'(column "batch", 1 to {N_BATCH})'),
        ("- Work independently. Do not discuss individual abstracts or tests with the other annotator before you hand in.",
         "- Work alone. Do not discuss individual abstracts or tests with anyone before you hand in.")]
g2 = g1
for a_, b_ in REPL:
    assert g2.count(a_) == 1, a_
    g2 = g2.replace(a_, b_)
(KIT / "GUIDE_external_check_v1.md").write_text(g2, encoding="utf-8")
GDIFF = "".join(difflib.unified_diff(g1.splitlines(True), g2.splitlines(True), "GUIDE_test_audit_v2.md", "GUIDE_external_check_v1.md"))

nb = [sum(r[2] == b for r in ROWS) for b in range(1, N_BATCH + 1)]
(KIT / "README_external_check_v1.md").write_text(f"""# P4 external check v1: instructions for the rater

Thank you for your help. This study uses language models to read abstracts of Alzheimer's disease imaging studies,
turns the "effect-modification claims" in the abstracts (an association that is stronger or weaker in one group of
people) into statistical tests, and runs these tests in the data of other cohorts. In this round we ask you for a
**human check**: judge **whether the test that was run examines the claim made in the abstract.**

You are not an author of this study and have not taken part in it, so your judgments can be used to check whether the
authors' own audit is reliable. You will not see any test result and will not be told where a test came from; please
do not look for either or try to guess.

## Files

| File | Use |
|---|---|
| `GUIDE_external_check_v1.md` | The guide (in English, about 25 minutes). Read section 4 (10 questions) and section 5 (5 examples) carefully. |
| `abstracts_X.txt` | {len(order)} abstracts (X001–X{len(order):03d}), sentences marked s1, s2, ...; under each abstract, the tests to check (X001a, X001b, ...), {len(ROWS)} in all. |
| `rating_sheet_external_check_v1.xlsx` | Rating sheet. One row per test; blue columns describe the test, red columns are yours to fill in, all with drop-down lists. Hover over a column name to see the question. |
| `statement_external_check_v1.txt` | Statement; fill in and sign. |

## What to do

1. Read the guide.
2. Work by batch (column `batch` in the sheet, batches 1–{N_BATCH}, {min(nb)}–{max(nb)} tests each). For each batch:
   - read the abstract and the tests under it in `abstracts_X.txt`;
   - fill in Q1–Q10 and the note for each test in the rating sheet.
3. Save the rating sheet as `rating_sheet_external_check_v1_YTH.xlsx`, after every batch.
4. When all are done, sign and date the statement and hand it in with the rating sheet.

Expected time: about 5–7 hours (2.5–3.5 hours per batch), in several sessions if you like.

## Rules

- Work alone and do not discuss individual abstracts or tests with anyone before handing in.
- Judge from the abstract text and the guide's appendix only; do not look up the full text, PubMed or any database.
- Do not use any AI tool, including translation and summarization tools.
- An abstract may have several similar tests; judge each one separately.
- A case the guide does not cover: choose the answer you think fits best and write one sentence in the note column. When unsure, also write a note; one sentence is enough.

## What happens next

- The analyst first checks that the sheet is complete and the codes valid, then compares your judgments with the authors' judgments. The result will be reported in the paper whatever it shows.
- If you agree, your name will be given in the Acknowledgments of the paper.
""", encoding="utf-8")
(KIT / "statement_external_check_v1.txt").write_text(f"""P4 external check v1 (guide v1.1): rater statement

I rated the {len(ROWS)} tests in rating_sheet_external_check_v1.xlsx myself, following GUIDE_external_check_v1.md.
I am not an author of this study and have not taken part in it.
Before and during this rating I had not seen any result of the study (verdict, e-value or estimate of any claim or test),
any model annotation of these abstracts, or any earlier rating of these tests.
I worked alone and did not discuss individual abstracts or tests with anyone before handing in my sheet.
I used only the abstract text and the guide. I did not look up the full papers or any database.
I did not use any AI tool to read the abstracts or to decide a rating.

Time spent (hours): ______
File handed in: rating_sheet_external_check_v1_______.xlsx
I agree to be named in the Acknowledgments of the paper (yes / no): ______

Name: ____________________     Signature: ____________________     Date: ____________________
""", encoding="utf-8")

wb = load_workbook(SRC["B"]["kit"] / SRC["B"]["sheet"])
ws = wb["ratings"]
ws.delete_rows(2, ws.max_row)
for r in ROWS:
    ws.append(r)
wb.save(KIT / "rating_sheet_external_check_v1.xlsx")
json.dump(dict(plan=PLAN.name, seed=SEED, frames=dict(A=len(frameA), B=len(frameB)), n_abstracts=len(order),
               n_tests=len(ROWS), tests=KEY), open(KEYD / "external_check_v1_key.json", "w"), indent=1)

# ------------------------------------------------------------------------------------------------ guard and zip
bad_words = re.compile(r"\b(replicat\w*|discover\w*|detected|e-?values?|verdicts?|bounded|inconclusive)\b", re.I)
bad_stats = re.compile(r"\bP\s*[=<]|\bCI\b|\bestimate", re.I)
bad_model = re.compile(r"claude|anthropic|opus|qwen|gemma|gemini|gpt|llama|\bk\s*=\s*\d|shared by|compiled under", re.I)
old_ids = re.compile(r"\b[FG]\d{3}[a-z]?\b")
pm_re = re.compile("|".join(rf"\b{p}\b" for p in pmids))
leaks = []
for f in sorted(KIT.glob("*")):
    if f.suffix in (".txt", ".md"):
        t = f.read_text(encoding="utf-8")
        for rx, tag in ((pm_re, "pmid"), (bad_model, "model"), (old_ids, "old id")):
            if rx.search(t):
                leaks.append((f.name, tag, rx.search(t).group(0)))
        parts = re.findall(r"----- \d+ tests? to check.*?(?=\n### |\Z)", t, re.S) if f.name == "abstracts_X.txt" else [t]
        for blk in parts:
            if bad_words.search(blk) and not f.name.startswith(("statement_", "README_")):
                leaks.append((f.name, "word", bad_words.search(blk).group(0)))
            if f.name == "abstracts_X.txt" and bad_stats.search(blk):
                leaks.append((f.name, "stat", bad_stats.search(blk).group(0)))
for row in load_workbook(KIT / "rating_sheet_external_check_v1.xlsx")["ratings"].iter_rows(values_only=True):
    t = " ".join(str(v) for v in row if v is not None)
    if pm_re.search(t) or old_ids.search(t) or bad_words.search(t) or bad_stats.search(t) or bad_model.search(t):
        leaks.append(("xlsx", t[:60]))
assert not leaks, leaks
z = KIT.parent / "external_check_v1.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(KIT.glob("*")):
        zf.write(f, f"external_check_v1/{f.name}")
log = [f"built {datetime.now().isoformat(timespec='seconds')}; plan XR sha {SHA[:12]}; seed {SEED}; abstracts {len(order)}; "
       f"tests {len(ROWS)} (frame A {N_A} of {len(frameA)}, frame B {N_B} of {len(frameB)}); tests per batch {nb}"]
for f in sorted(KIT.glob("*")) + [z]:
    log.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
log += ["", "guide diff (test audit v2 -> external check v1):", GDIFF]
(KEYD / "build_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log[:8]))
