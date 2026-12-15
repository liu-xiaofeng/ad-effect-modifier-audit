#!/usr/bin/env python3
"""Test audit v2 (POST HOC plan OA, provenance/posthoc_OA_test_audit_20261210.txt): two human raters check, blind to
every result, to the model and to the number of models that compiled a test, whether each of 150 sampled tests of the
four single-model annotations is a test of the claim in its abstract.

Writes
  forms/test_audit_v2/            the kit that is sent (no result of any kind, no model name, no k, no claim id, no PMID)
  forms/test_audit_v2_internal/   key (audit id -> test key, k, annotations, claim ids), build log; never sent
Membership of the paired families (claim in both F-R2 and F-ME) and the cohort names of fitted chunks are the only
things read from the sealed files (as kit v1.1); no verdict, e-value, estimate or count of discoveries is read.
The rendering functions of build_mapping_audit_kit.py (kit v1.1) are executed unchanged.
usage: PYTHONPATH=paper/_pylib build_test_audit_v2_kit.py"""
import difflib
import hashlib
import json
import re
import sys
import zipfile
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A  # noqa: E402

KIT = MAIN / "forms/test_audit_v2"
KEYD = MAIN / "forms/test_audit_v2_internal"
PLAN = MAIN / "provenance/posthoc_OA_test_audit_20261210.txt"
SEED = 20261210
N_BATCH = 4
ANN = (("claude", "confirm_relay_r2", "full_claude_relay_v1.1_r2"), ("q38", "confirm_q38_r2", "full_q38_v1.1_r2"),
       ("gemma", "confirm_gemma_r2", "full_gemma4_v1.1_r2"), ("q4", "confirm_q4_r2", "full_q4_v1.1_r2"))
NAMES = [a[0] for a in ANN]
STRATA = [("k1_claude", 18), ("k1_q38", 18), ("k1_gemma", 18), ("k1_q4", 18), ("k2", 30), ("k3", 24), ("k4", 24)]

# ------------------------------------------------------------------------------------------------ plan check
want = (MAIN / "provenance/posthoc_OA_test_audit_20261210.sha256").read_text().split()[0]
assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == want, "plan OA changed since it was hashed"

# ------------------------------------------------------------------------------------------------ v1.1 rendering, unchanged
SRC = (MAIN / "scripts/audit/build_mapping_audit_kit.py").read_text()
seg = SRC.split("# " + "-" * 96 + " plain-language names")[1].split("# " + "-" * 96 + " order and ids")[0]
POL = json.load(open(MAIN / "grammar/polarity_P4.json"))["outcomes"]
NS = dict(json=json, OrderedDict=OrderedDict, POL=POL)
exec(compile(seg, "build_mapping_audit_kit.py[rendering]", "exec"), NS)
COL, COH, uniq = NS["COL"], NS["COH"], NS["uniq"]
# Amendment OA-A1: three columns that no ensemble test used (so kit v1.1 had no name for them); names added, the
# existing names and every rendering function unchanged
EXTRA = {"ad_signature_icv_ratio": ("AD-signature grey-matter volume (entorhinal, inferior temporal, middle temporal, fusiform), "
                                    "as a ratio to intracranial volume", "AD-signature grey-matter volume"),
         "tau_suvr_lateraloccipital": ("tau PET SUVR, lateral occipital cortex", "lateral occipital tau PET SUVR"),
         "tau_suvr_parahippocampal": ("tau PET SUVR, parahippocampal gyrus", "parahippocampal tau PET SUVR")}
for _c, (_long, _short) in EXTRA.items():
    assert _c not in COL and _c not in NS["SHORT"]
    COL[_c], NS["SHORT"][_c] = _long, _short


def test_key(c):  # the key of plan RO (scripts/posthoc/ro_overlap.py)
    r = c["record"]["readings"]
    return json.dumps([str(c["pmid"]), r.get("R2"), r.get("ME"), sorted(c["sources"])], sort_keys=True, default=list)


# ------------------------------------------------------------------------------------------------ frame (membership only)
T = OrderedDict()                       # key -> {annotation: [claim ids]}
REC, ACT = {}, {}
for name, label, run in ANN:
    D = A.load(label)
    fam = D["fam"]
    paired = sorted(c for c in fam["F-R2"]["discovered"] if c in fam["F-ME"]["discovered"])
    CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims" / run / "claims.jsonl"))}
    for c in paired:
        REC[(name, c)] = CL[c]
        ACT[(name, c)] = {ch["chunk"].split("|")[0] for o in D["claims"][c]["ev"]["R2"]["options"]
                          for ch in o["chunks"] if not ch["failed"]}
        T.setdefault(test_key(CL[c]), {}).setdefault(name, []).append(c)
    del D, fam, CL                      # nothing else from the sealed files is used below
K = {t: len(v) for t, v in T.items()}
assert len(T) == 574 and sorted(K.values()).count(1) == 313, (len(T), sorted(K.values()).count(1))


def stratum(t):
    return f"k1_{next(iter(T[t]))}" if K[t] == 1 else f"k{K[t]}"


FRAME = {s: sorted(t for t in T if stratum(t) == s) for s, _ in STRATA}
rng = np.random.default_rng(SEED)
SAMPLE = []
for s, n in STRATA:
    pick = rng.choice(len(FRAME[s]), size=n, replace=False)
    SAMPLE += [FRAME[s][i] for i in sorted(pick)]
assert len(SAMPLE) == len(set(SAMPLE)) == 150


# ------------------------------------------------------------------------------------------------ rendering of one test
def render(t):
    anns = [n for n in NAMES if n in T[t]]
    first = REC[(anns[0], T[t][anns[0]][0])]
    coh = [ACT[(n, c)] for n in anns for c in T[t][n]]
    assert all(x == coh[0] for x in coh), ("fitted cohorts differ within a test key", t)
    refs = sorted({p.strip() for n in anns for c in T[t][n]
                   for p in (REC[(n, c)]["annotation"].get("ref") or "").replace(";", ",").split(",") if p.strip()},
                  key=lambda p: (int(re.sub(r"\D", "", p) or 0), p))
    R2 = first["record"]["readings"]["R2"]
    logs = sorted({o["y"] for o in R2 if o["scale"] == "log"})
    return dict(
        X=" | ".join(uniq(NS["x_name"](o["x"]) for o in R2)),
        Y=" | ".join(uniq(COL[o["y"]] for o in R2)) + (" [also on the log scale]" if logs else ""),
        M=" | ".join(uniq(NS["m_name"](o["mod"]) for o in R2)),
        tested="; ".join(uniq(NS["stronger"](o["mod"], o["side"]) for o in R2)),
        direction=" | ".join(uniq(NS["xy_sentence"](o["x"], o["y"], o["s"]) for o in R2)),
        population=" | ".join(uniq(NS["population"](o) for o in R2)),
        cohorts=", ".join(COH[k] for k in COH if k in coh[0]), own=NS["own_cohort"](first),
        versions=len(uniq(json.dumps([o["x"], o["y"], o["mod"], o["scale"]]) for o in R2)), ref=", ".join(refs))


# ------------------------------------------------------------------------------------------------ order and ids
CORPUS = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")}
pm_of = {t: json.loads(t)[0] for t in SAMPLE}
papers = sorted(set(pm_of.values()))
order = [papers[i] for i in rng.permutation(len(papers))]
KEY, ROWS, BLOCKS, done = {}, [], [], 0
for i, pm in enumerate(order, 1):
    aid = f"G{i:03d}"
    ts = [t for t in SAMPLE if pm_of[t] == pm]
    ts = [ts[j] for j in rng.permutation(len(ts))]
    batch = 1 + done * N_BATCH // len(SAMPLE)
    done += len(ts)
    doc = CORPUS[pm]
    head, body = doc["block"].split("\n", 1)
    yr = re.search(r"\(published (\d{4})\)", head)
    block = f"### {aid}   (published {yr.group(1) if yr else '?'})   batch {batch}\n{body.rstrip()}"
    tests = []
    for j, t in enumerate(ts):
        cid = f"{aid}{'abcdefghij'[j]}"
        KEY[cid] = dict(test_key=t, pmid=pm, abstract=aid, batch=batch, k=K[t], stratum=stratum(t),
                        annotations={n: T[t][n] for n in NAMES if n in T[t]})
        r = render(t)
        ROWS.append(dict(claim=cid, abstract=aid, batch=batch, **r))
        tests.append(
            f"{cid}   record taken from sentence(s): {r['ref'] or 'not given'}\n"
            f"   Exposure (X):     {r['X']}\n"
            f"   Outcome (Y):      {r['Y']}\n"
            f"   Modifier (M):     {r['M']}\n"
            f"   Direction of X-Y: {r['direction']}\n"
            f"   Modification:     {r['tested']}\n"
            f"   Population:       {r['population']}\n"
            f"   Test cohorts:     {r['cohorts']}\n"
            f"   Left out as the abstract's own cohort: {r['own']}\n"
            + (f"   Versions:         {r['versions']} (every version must support the claim)\n" if r["versions"] > 1 else ""))
    BLOCKS.append(block + f"\n\n----- {len(ts)} test{'s' if len(ts) > 1 else ''} to check for {aid} -----\n" + "\n".join(tests))

# ------------------------------------------------------------------------------------------------ write kit
if KIT.exists():
    raise SystemExit(f"{KIT} exists; the kit is built once")
KIT.mkdir(parents=True)
KEYD.mkdir(parents=True, exist_ok=True)
hdr = ("P4 test audit v2: abstracts and the tests to check\n"
       f"{len(order)} abstracts (G001-G{len(order):03d}), {len(ROWS)} tests, in {N_BATCH} batches. Read GUIDE_test_audit_v2.md first.\n"
       "Rate each test in rating_sheet_test_audit_v2.xlsx (one row per test).\n")
(KIT / "abstracts_G.txt").write_text(hdr + "\n\n" + "\n\n\n".join(BLOCKS) + "\n", encoding="utf-8")

# guide: v1.1 text with only counts, file names and batch numbers changed
g1 = (MAIN / "forms/mapping_audit_v1/GUIDE_mapping_audit_v1.md").read_text(encoding="utf-8")
REPL = [("# Mapping-fidelity audit v1: guide for the annotators", "# Test audit v2: guide for the raters"),
        ("Version 1.1, 2 December 2026. Read this guide",
         "Version 1.1, 2 December 2026, used unchanged for the test audit v2 of 10 December 2026 (only the counts, file\n"
         "names and batch numbers differ, and Appendix A defines one more variable). Read this guide"),
        ("| cortical grey-matter volume | Ratio to intracranial volume. |",
         "| cortical grey-matter volume | Ratio to intracranial volume. |\n"
         "| AD-signature grey-matter volume | Entorhinal, inferior temporal, middle temporal and fusiform cortex, bilateral; ratio to intracranial volume. |"),
        ("`abstracts_F.txt`", "`abstracts_G.txt`"), ("for all 281 tests", f"for all {len(ROWS)} tests"),
        ("| `F012b` | Test id: abstract F012, second test.", "| `G012b` | Test id: abstract G012, second test."),
        ("`rating_sheet_mapping_audit.xlsx`", "`rating_sheet_test_audit_v2.xlsx`"),
        ('(column "batch", 1 to 6)', f'(column "batch", 1 to {N_BATCH})')]
g2 = g1
for a, b in REPL:
    assert g2.count(a) == 1, a
    g2 = g2.replace(a, b)
(KIT / "GUIDE_test_audit_v2.md").write_text(g2, encoding="utf-8")
GDIFF = "".join(difflib.unified_diff(g1.splitlines(True), g2.splitlines(True), "GUIDE_mapping_audit_v1.md", "GUIDE_test_audit_v2.md"))

nb = [sum(r["batch"] == b for r in ROWS) for b in range(1, N_BATCH + 1)]
(KIT / "README_test_audit_v2.md").write_text(f"""# P4 test audit v2: instructions for the two raters

This round is a **human audit**, not a new annotation. The system has turned the effect-modification claims in the
abstracts into statistical tests and run them in other cohorts. Your task is to judge: **does the test that was run
examine the claim made in the abstract?**

The tests come from several independent annotations of the same abstracts. You will not be told which annotation a
test came from; please do not try to guess. You will not see any test result either; please do not look for one.

## Files

| File | Use |
|---|---|
| `GUIDE_test_audit_v2.md` | The guide (English, about 25 minutes). Read section 4 (10 questions) and section 5 (5 examples) carefully. |
| `abstracts_G.txt` | {len(order)} abstracts (G001-G{len(order):03d}), sentences marked s1, s2, ...; under each abstract, the tests to audit (G001a, G001b, ...), {len(ROWS)} in all. |
| `rating_sheet_test_audit_v2.xlsx` | Rating sheet. One row per test; blue columns describe the test, red columns are yours to fill, all with drop-down lists. Hover over a column name to see the question. |
| `statement_test_audit_v2.txt` | Statement; fill in and sign. |

## What to do

1. Read the guide.
2. Work by batch (column `batch` in the sheet, batches 1-{N_BATCH}, {min(nb)}-{max(nb)} tests each). For each batch:
   - read the abstract and the tests under it in `abstracts_G.txt`;
   - fill in Q1-Q10 and the note for each test in the rating sheet.
3. Save the sheet as `rating_sheet_test_audit_v2_<your initials>.xlsx`, after every batch.
4. When all are done, sign and date the statement and hand it in with the sheet.

Expected time: about 9-11 hours each (2-3 hours per batch), in several sessions if you like.

## Rules

- The two raters work **independently** and do not discuss individual abstracts or tests before handing in.
- Judge from the abstract text and the guide's appendix only; do not look up the full text, PubMed or any database.
- Do not use any AI tool, including translation and summarization tools.
- An abstract may have several similar tests; judge each one separately.
- A case the guide does not cover: choose the answer you think fits best and write one sentence in the note. Do not
  change the guide along the way.
- When unsure, also write a note; one sentence is enough.

## What happens next

- The analyst first checks that both sheets are complete and the codes valid, then computes the agreement.
- Tests on which the two raters differ in Q9 or Q1 are adjudicated by a third author (also without seeing any test
  result); the adjudication is recorded.
- The audit is used to check whether the conclusions of the paper hold.
""", encoding="utf-8")

(KIT / "statement_test_audit_v2.txt").write_text(f"""P4 test audit v2 (guide v1.1): rater statement

I rated the {len(ROWS)} tests in rating_sheet_test_audit_v2.xlsx myself, following GUIDE_test_audit_v2.md.
Before this audit I had not seen the result (verdict, e-value or estimate) of any individual claim or test of the study.
I worked independently of the other rater and did not discuss individual abstracts or tests before handing in my sheet.
I used only the abstract text in abstracts_G.txt and the guide with its appendices. I did not look up the full papers or any database.
I did not use any AI tool to read the abstracts or to decide a rating.
I did not see, and did not try to obtain, any result of the tests, or which annotation a test came from.

Time spent (hours): ______
File handed in: rating_sheet_test_audit_v2_______.xlsx

Name: ____________________     Role / affiliation: ____________________
Signature: ____________________     Date: ____________________
""", encoding="utf-8")

from openpyxl import Workbook  # noqa: E402
from openpyxl.comments import Comment  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

ISEG = SRC.split("INFO = [")[1].split("wb = Workbook()")[0]     # column list and items of kit v1.1, unchanged
exec(compile("INFO = [" + ISEG, "build_mapping_audit_kit.py[sheet]", "exec"), NS)
INFO, ITEMS = NS["INFO"], NS["ITEMS"]
wb = Workbook()
ws = wb.active
ws.title = "ratings"
heads = [h for h, _ in INFO] + [h for h, *_ in ITEMS]
ws.append(heads)
fill_i, fill_r = PatternFill("solid", fgColor="E5EFFA"), PatternFill("solid", fgColor="FBE7E4")
for j, h in enumerate(heads, 1):
    cell = ws.cell(1, j)
    cell.font = Font(bold=True)
    cell.alignment = Alignment(wrap_text=True, vertical="top")
    cell.fill = fill_i if j <= len(INFO) else fill_r
for j, (_, w) in enumerate(INFO, 1):
    ws.column_dimensions[ws.cell(1, j).column_letter].width = w
for k, (h, w, vals, com) in enumerate(ITEMS):
    j = len(INFO) + 1 + k
    ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    ws.cell(1, j).comment = Comment(com, "audit")
for r in ROWS:
    ws.append([r["claim"], r["abstract"], r["batch"], r["ref"], r["X"], r["Y"], r["M"], r["direction"], r["tested"],
               r["population"], r["cohorts"], r["own"]] + [None] * len(ITEMS))
n = len(ROWS) + 1
for row in ws.iter_rows(min_row=2, max_row=n, max_col=len(INFO)):
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
for k, (h, w, vals, com) in enumerate(ITEMS):
    if vals:
        col = ws.cell(1, len(INFO) + 1 + k).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Code", error="Use one of: " + ", ".join(vals))
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
ws.freeze_panes = "C2"
cs = wb.create_sheet("codes")
cs.append(["item", "allowed values", "question"])
for h, w, vals, com in ITEMS:
    cs.append([h, ", ".join(vals) if vals else "free text", com])
cs.column_dimensions["A"].width, cs.column_dimensions["B"].width, cs.column_dimensions["C"].width = 22, 40, 100
wb.save(KIT / "rating_sheet_test_audit_v2.xlsx")

json.dump(dict(plan=PLAN.name, seed=SEED, strata=dict(STRATA), frame={s: len(v) for s, v in FRAME.items()},
               n_abstracts=len(order), n_tests=len(ROWS), tests=KEY), open(KEYD / "test_audit_v2_key.json", "w"), indent=1)

# ------------------------------------------------------------------------------------------------ guard and zip
bad_words = re.compile(r"\b(replicat\w*|discover\w*|detected|e-?values?|verdicts?|bounded|inconclusive)\b", re.I)
bad_stats = re.compile(r"\bP\s*[=<]|\bCI\b|\bestimate", re.I)
bad_model = re.compile(r"claude|anthropic|opus|qwen|gemma|gemini|gpt|llama|\bk\s*=\s*\d|shared by|compiled under", re.I)
all_ids = {c for v in KEY.values() for cs_ in v["annotations"].values() for c in cs_}
ids_re = re.compile("|".join(sorted({re.escape(c) for c in all_ids} | {rf"\b{v['pmid']}\b" for v in KEY.values()})))
leaks = []
for f in sorted(KIT.glob("*")):
    if f.suffix in (".txt", ".md"):
        t = f.read_text(encoding="utf-8")
        for rx, tag in ((ids_re, "id"), (bad_model, "model")):
            if rx.search(t):
                leaks.append((f.name, tag, rx.search(t).group(0)))
        parts = re.findall(r"----- \d+ tests? to check.*?(?=\n### |\Z)", t, re.S) if f.name == "abstracts_G.txt" else [t]
        for blk in parts:
            if bad_words.search(blk) and f.name != "statement_test_audit_v2.txt":
                leaks.append((f.name, "word", bad_words.search(blk).group(0)))
            if f.name == "abstracts_G.txt" and bad_stats.search(blk):
                leaks.append((f.name, "stat", bad_stats.search(blk).group(0)))
from openpyxl import load_workbook  # noqa: E402
wbc = load_workbook(KIT / "rating_sheet_test_audit_v2.xlsx")
for row in wbc["ratings"].iter_rows(values_only=True):
    t = " ".join(str(v) for v in row if v is not None)
    if ids_re.search(t) or bad_words.search(t) or bad_stats.search(t) or bad_model.search(t):
        leaks.append(("xlsx", t[:60]))
assert not leaks, leaks
z = KIT.parent / "test_audit_v2.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(KIT.glob("*")):
        zf.write(f, f"test_audit_v2/{f.name}")
by_s = {s: sum(v["stratum"] == s for v in KEY.values()) for s, _ in STRATA}
log = [f"built {__import__('datetime').datetime.now().isoformat(timespec='seconds')}; plan OA sha {want[:12]}; seed {SEED}; "
       f"abstracts {len(order)}; tests {len(ROWS)}; tests per batch {nb}; sampled per stratum {by_s}; "
       f"frame per stratum { {s: len(v) for s, v in FRAME.items()} }"]
for f in sorted(KIT.glob("*")) + [z]:
    log.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
log += ["", "guide diff (v1.1 -> v2):", GDIFF]
(KEYD / "build_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log[:9]))
