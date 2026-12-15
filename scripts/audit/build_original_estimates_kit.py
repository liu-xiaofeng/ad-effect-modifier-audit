#!/usr/bin/env python3
"""Plan OE (provenance/posthoc_OE_original_estimates_20261212.txt): kit for the extraction of the estimates that the
source papers report for the 281 paired claims of the ensemble annotation (the claims of the plan MA audit; 195 papers).

Papers are shuffled with seed 20261212, numbered P001-P195 and split into 6 batches; the claims of a paper are lettered
a, b, ... in claim-id order. For each claim the kit shows the record as annotated (claim, abstract sentence(s),
exposure, outcome, modifier, the group named as stronger, the direction, form, evidence, population) and links to
PubMed and PMC. No result of the study, test, test cohort or audit judgment. Writes forms/original_estimates_v1/
(README, written in Chinese and given in English translation in this copy; English guide =
scripts/audit/oe_guide.md; one extraction workbook per batch; statement) + zip; the key
goes to forms/original_estimates_v1_internal/. Builds once.
usage: PYTHONPATH=scratch/pylib_openpyxl build_original_estimates_kit.py"""
import hashlib
import json
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
PLAN = MAIN / "provenance/posthoc_OE_original_estimates_20261212.txt"
SHA = (MAIN / "provenance/posthoc_OE_original_estimates_20261212.sha256").read_text().split()[0]
assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == SHA, "plan changed"
SEED, N_BATCH = 20261212, 6
KIT, KEYD = MAIN / "forms/original_estimates_v1", MAIN / "forms/original_estimates_v1_internal"
if KIT.exists():
    raise SystemExit(f"{KIT} exists; the kit is built once")

MA = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
assert len(MA) == 281
CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
CORPUS = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")}
META = {}
for l in open(MAIN.parent / "pilot/lit/abstracts_P4.jsonl"):
    d = json.loads(l)
    META[str(d["pmid"])] = d
PMC = json.load(open(MAIN / "forms/source_check_v1_internal/pmid_pmcid.json"))

by_pmid = defaultdict(list)
for v in MA.values():
    by_pmid[str(v["pmid"])].append(v["claim_id"])
pmids = sorted(by_pmid, key=int)
assert len(pmids) == 195
rng = np.random.default_rng(SEED)
order = [pmids[i] for i in rng.permutation(len(pmids))]
sizes = [len(order) // N_BATCH + (1 if b < len(order) % N_BATCH else 0) for b in range(N_BATCH)]
batch_of, k = {}, 0
for b, s in enumerate(sizes, start=1):
    for p in order[k:k + s]:
        batch_of[p] = b
    k += s


def sentences(rec, ref):
    ids = [int(n) for n in re.findall(r"s(\d+)", ref or "", flags=re.I)]
    sm = {int(s["id"][1:]): s["text"] for s in rec["sentences"]}
    return " ".join(f"[s{i}] {sm[i]}" for i in ids if i in sm)


PAPERS, ROWS, KEY = [], [], {}
for i, p in enumerate(order, start=1):
    pid = f"P{i:03d}"
    rec, meta = CORPUS[p], META[p]
    pmc = PMC.get(p)
    PAPERS.append(dict(paper=pid, batch=batch_of[p], pmid=p, pubmed=f"https://pubmed.ncbi.nlm.nih.gov/{p}/",
                       pmc=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/" if pmc else "", title=rec["title"],
                       year=rec["year"], journal=meta.get("journal", ""), n_claims=len(by_pmid[p])))
    for j, cid in enumerate(sorted(by_pmid[p])):
        a = CL[cid]["annotation"]
        rid = f"{pid}{chr(ord('a') + j)}"
        ROWS.append(dict(claim=rid, paper=pid, batch=batch_of[p], pmid=p, claim_text=a.get("claim") or "",
                         sentence=sentences(rec, a.get("ref")), exposure=a.get("exposure_text") or a.get("exposure") or "",
                         outcome=a.get("outcome_text") or a.get("outcome") or "",
                         modifier=a.get("modifier_text") or a.get("modifier") or "", stronger=a.get("stronger_in") or "",
                         direction=a.get("xy_direction") or "", form=a.get("form") or "", evidence=a.get("evidence") or "",
                         population=a.get("population") or ""))
        KEY[rid] = dict(claim_id=cid, pmid=p, paper=pid, batch=batch_of[p])
assert len(ROWS) == 281

INFO = [("claim", 9), ("paper", 7), ("batch", 6), ("PMID", 10), ("claim (as recorded)", 40), ("abstract sentence(s)", 60),
        ("exposure X", 22), ("outcome Y", 22), ("modifier M", 18), ("stronger group", 16), ("X-Y direction", 14),
        ("claim form", 10), ("evidence in abstract", 18), ("population", 18)]
CAT = {"E1 analysis found": ["interaction_test", "subgroup_estimates", "both", "mentioned_only", "not_found"],
       "E2 design": ["cross_sectional", "longitudinal", "other"],
       "E3 model": ["linear", "logistic", "cox", "correlation", "other"],
       "E4 metric": ["unstandardized_beta", "standardized_beta", "correlation_r", "odds_ratio", "hazard_ratio", "other"],
       "E13 figure only": ["yes", "no"], "E14 direction": ["agrees", "reversed", "unclear", "not_applicable"],
       "E15 hypothesis": ["yes", "no", "not_stated"]}
ITEMS = ["E1 analysis found", "E2 design", "E3 model", "E4 metric",
         "E5 est", "E5 se", "E5 ci_low", "E5 ci_high", "E5 p", "E5 term",
         "E6 est", "E6 se", "E6 ci_low", "E6 ci_high", "E6 p", "E6 n",
         "E7 est", "E7 se", "E7 ci_low", "E7 ci_high", "E7 p", "E7 n",
         "E8 est", "E8 se", "E8 ci_low", "E8 ci_high", "E8 p", "E8 N",
         "E9 covariates", "E10 X scale", "E10 Y scale", "E11 SD X", "E11 SD Y", "E12 location", "E13 figure only",
         "E14 direction", "E15 hypothesis", "note"]
HELP = {"E1 analysis found": "What analysis of this modification does the full text report? (guide section 4)",
        "E4 metric": "Metric of the estimates you record.", "E5 est": "Interaction estimate, as printed.",
        "E5 term": "Interaction term and coding of M, e.g. 'amyloid x APOE4; non-carriers = 0'.",
        "E6 est": "X-Y estimate in the group named as stronger (blue column 'stronger group').",
        "E7 est": "X-Y estimate in the other group.", "E8 est": "X-Y estimate in all participants (main effect), "
        "from a model without the interaction term.", "E9 covariates": "Covariates of the model you took; 'none' if unadjusted.",
        "E10 X scale": "Units or scaling of X, e.g. 'per 1 SD', 'SUVR'.", "E10 Y scale": "Units or scaling of Y.",
        "E11 SD X": "SD of X in the analysed sample, if printed.", "E12 location": "e.g. 'Table 2', 'Suppl. Table S4'.",
        "E13 figure only": "Did any recorded (or missing) number come only from a figure?",
        "E14 direction": "Does the reported modification go in the direction of the claim?",
        "E15 hypothesis": "Does the paper state before its results that it would test this modification?"}
WID = defaultdict(lambda: 9, {"E1 analysis found": 17, "E2 design": 13, "E3 model": 11, "E4 metric": 18, "E5 term": 24,
                             "E9 covariates": 22, "E10 X scale": 14, "E10 Y scale": 14, "E12 location": 14,
                             "E13 figure only": 9, "E14 direction": 12, "E15 hypothesis": 11, "note": 40})
FI, FR = PatternFill("solid", fgColor="E5EFFA"), PatternFill("solid", fgColor="FBE7E4")

KIT.mkdir(parents=True)
KEYD.mkdir(parents=True, exist_ok=True)
for b in range(1, N_BATCH + 1):
    wb = Workbook()
    ws = wb.active
    ws.title = "claims"
    heads = [h for h, _ in INFO] + ITEMS
    ws.append(heads)
    for j, h in enumerate(heads, 1):
        c = ws.cell(1, j)
        c.font, c.alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top")
        c.fill = FI if j <= len(INFO) else FR
        ws.column_dimensions[c.column_letter].width = dict(INFO).get(h, WID[h])
        if h in HELP:
            c.comment = Comment(HELP[h], "OE")
    rows = [r for r in ROWS if r["batch"] == b]
    for r in rows:
        ws.append([r["claim"], r["paper"], r["batch"], r["pmid"], r["claim_text"], r["sentence"], r["exposure"],
                   r["outcome"], r["modifier"], r["stronger"], r["direction"], r["form"], r["evidence"],
                   r["population"]] + [None] * len(ITEMS))
    n = len(rows) + 1
    for row in ws.iter_rows(min_row=2, max_row=n, max_col=len(INFO)):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for h, vals in CAT.items():
        col = ws.cell(1, heads.index(h) + 1).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Code", error="Use one of: " + ", ".join(vals))
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
    ws.freeze_panes = "E2"
    ps = wb.create_sheet("papers")
    ph = ["paper", "batch", "PMID", "PubMed", "PMC", "title", "year", "journal", "claims", "full_text", "supplement", "note"]
    ps.append(ph)
    for j, h in enumerate(ph, 1):
        c = ps.cell(1, j)
        c.font, c.fill = Font(bold=True), (FI if j <= 9 else FR)
        ps.column_dimensions[c.column_letter].width = {"title": 60, "PubMed": 38, "PMC": 44, "journal": 24, "note": 40}.get(h, 10)
    pap = [p for p in PAPERS if p["batch"] == b]
    for p in pap:
        ps.append([p["paper"], p["batch"], p["pmid"], p["pubmed"], p["pmc"], p["title"], p["year"], p["journal"],
                   p["n_claims"], None, None, None])
    m = len(pap) + 1
    for h, vals in (("full_text", ["yes", "no"]), ("supplement", ["checked", "none_exists", "not_accessible"])):
        col = ps.cell(1, ph.index(h) + 1).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True)
        ps.add_data_validation(dv)
        dv.add(f"{col}2:{col}{m}")
    ps.freeze_panes = "B2"
    cs = wb.create_sheet("codes")
    cs.append(["item", "allowed values", "question"])
    for h in ITEMS:
        cs.append([h, ", ".join(CAT[h]) if h in CAT else "number as printed" if re.search(r" (est|se|ci_|p|n|N)$|SD", h) else "free text",
                   HELP.get(h, "")])
    cs.column_dimensions["A"].width, cs.column_dimensions["B"].width, cs.column_dimensions["C"].width = 20, 60, 90
    wb.save(KIT / f"extraction_sheet_batch{b}.xlsx")

shutil.copy2(MAIN / "scripts/audit/oe_guide.md", KIT / "GUIDE_original_estimates_v1.md")
cnt = {b: (sum(p["batch"] == b for p in PAPERS), sum(r["batch"] == b for r in ROWS)) for b in range(1, N_BATCH + 1)}
tab = "\n".join(f"| {b} | {cnt[b][0]} | {cnt[b][1]} |" for b in cnt)
(KIT / "README_original_estimates_v1.md").write_text(f"""# P4 original estimates (v1): instructions for the extractors

This round extracts, from the **full texts of the papers**, the numbers that the original authors report. This study tested a set of "effect-modification claims" made in abstracts (for example, "the association of amyloid with memory is stronger in APOE ε4 carriers"). We now need to know how large the modification is that the original paper itself reports (the interaction term, or the estimates in each group), and how it compares with the overall association (the main effect) in the same paper. The result will be reported in the paper whatever it shows.

You will not see any test result of this study; please do not look for one.

## Files

| File | Use |
|---|---|
| `GUIDE_original_estimates_v1.md` | The guide (in English, about 25 minutes). Read section 3 (which estimate to take) and section 4 (what each column means) carefully; section 5 has examples. |
| `extraction_sheet_batch1.xlsx` … `extraction_sheet_batch{N_BATCH}.xlsx` | One workbook per batch. Sheet `claims`: one claim per row; the blue columns are the claim as recorded from the abstract, the red columns are yours to fill in (some with drop-down lists; hover over a column name to see its description). Sheet `papers`: one paper per row, with PubMed / PMC links; record whether you obtained the full text and the supplementary material. |
| `statement_template.txt` | Statement; fill in and sign one per batch. |

{len(PAPERS)} papers and {len(ROWS)} claims in all, in {N_BATCH} batches:

| Batch | Papers | Claims |
|---|---|---|
{tab}

## Division of work

- Each batch is extracted by **two people, independently**; where they differ, a third person reads the paper and decides. X.L. assigns the batches; one person may take several batches and may also adjudicate (but not a batch he or she extracted).
- Work only on the batches assigned to you.

## What to do

1. Read the guide.
2. Open the full text of each paper (PubMed or PMC link; if it does not open, read the publisher's full text through the institutional access of the university library) and download the supplementary material.
3. In sheet `papers`, fill in `full_text` and `supplement`; in sheet `claims`, fill in E1–E15 and the note for each claim, following the guide:
   - copy numbers as printed in the paper, without converting or rounding; leave a cell empty if the number is not given;
   - do not estimate numbers that can only be read from a figure; enter `yes` in E13 and explain in the note.
4. Save the workbook as `extraction_sheet_batch<batch number>_<your initials>.xlsx`, and save often.
5. When a batch is done, write the batch number on a copy of `statement_template.txt`, sign and date it, and hand it in with the workbook.

Expected time: about 20–30 minutes per paper (finding the analysis, the tables and the supplementary material), about 11–16 hours per batch, in several sessions if you like.

## Rules

- The two people of a batch work **independently** and do not discuss individual papers before handing in.
- Use the full text and the supplementary material, not only the abstract; do not consult other databases and do not contact the authors of the papers.
- Do not use any AI tool (including translation and summarization tools).
- Do not look for any result of this study.
- A case the guide does not cover: choose the answer you think fits best and write one sentence in the note column. Do not change the guide along the way.

## What happens next

- The analyst first checks that the workbooks are complete and the codes valid; a workbook with problems is returned to you for correction.
- Claims on which the two extractors differ go to a third person for adjudication, with a written reason.
- The merged numbers are used to compare the modifications reported in the papers with those observed in the replication of this study.
""", encoding="utf-8")
(KIT / "statement_template.txt").write_text("""P4 original estimates v1 (guide v1.0): extractor statement

I extracted the claims of batch ____ (extraction_sheet_batch____.xlsx) myself, following
GUIDE_original_estimates_v1.md, from the full texts and supplementary material of the papers.
I worked independently of the other extractor of this batch and did not discuss individual papers before handing in
my sheet. I did not use any AI tool to read the papers or to decide an entry. I did not contact the authors of the
papers. I did not see any result of the study (any test, estimate or outcome of any claim).

Papers without an accessible full text (number): ______
Time spent (hours): ______
File handed in: extraction_sheet_batch____________.xlsx

Name: ____________________     Role / affiliation: ____________________
Signature: ____________________     Date: ____________________
""", encoding="utf-8")
json.dump(dict(plan=PLAN.name, seed=SEED, n_papers=len(PAPERS), n_claims=len(ROWS), batches=cnt, claims=KEY,
               papers={p["paper"]: p["pmid"] for p in PAPERS}), open(KEYD / "original_estimates_v1_key.json", "w"), indent=1)

# leak check: no study result, test cohort, audit code or model name in the kit
from openpyxl import load_workbook  # noqa: E402
bad = re.compile(r"replicat|e-value|evalue|verdict|bounded|not_a_test|\bstrict\b|claude|anthropic|opus|qwen|gemma|gemini|gpt", re.I)
leaks = []
for f in KIT.glob("*"):
    if f.suffix == ".xlsx":       # headers and the codes sheet (the claim texts and titles are public abstract text)
        wb = load_workbook(f)
        txt = " ".join(str(c.value) for s in wb.worksheets for row in s.iter_rows() for c in row
                       if c.value is not None and (s.title == "codes" or c.row == 1))
    elif f.name.startswith(("README", "statement", "GUIDE")):
        txt = f.read_text(encoding="utf-8")
    else:
        continue
    m = bad.search(txt)
    if m:
        leaks.append((f.name, m.group(0)))
assert not leaks, leaks
z = MAIN / "forms/original_estimates_v1.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(KIT.glob("*")):
        zf.write(f, f"original_estimates_v1/{f.name}")
log = [f"built {datetime.now().isoformat(timespec='seconds')}; plan OE sha {SHA[:12]}; seed {SEED}; papers {len(PAPERS)}; "
       f"claims {len(ROWS)}; per batch (papers, claims) {cnt}; papers with a PMC link {sum(bool(p['pmc']) for p in PAPERS)}"]
for f in sorted(KIT.glob("*")) + [z]:
    log.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
(KEYD / "build_log.txt").write_text("\n".join(log) + "\n")
print(log[0])
