#!/usr/bin/env python3
"""Plan SN phase 1 (provenance/posthoc_SN_prescreen_recall_20261212.txt): blank kit for the human coding of a sample of
the search frame. 600 prescreen-negative abstracts (lit/corpus_S1N.jsonl) and 100 prescreen-positive abstracts
(lit/corpus_S1P.jsonl, excluding both human references, the plan OA abstracts and the pilot sample), seed 20261213,
shuffled with the same generator and numbered N001-N700 in 7 batches of 100. Abstracts are rendered exactly as the
models see them (corpus block) with N ids instead of indices; no PubMed identifier, journal, prescreen result or model
output. Guideline 1.1 and the coding sheet of the human rounds. Writes forms/screen_check_v1/ + zip; the key goes to
forms/screen_check_v1_internal/. Builds once.
usage: make_screen_check_kit.py"""
import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
PLAN = MAIN / "provenance/posthoc_SN_prescreen_recall_20261212.txt"
SHA = (MAIN / "provenance/posthoc_SN_prescreen_recall_20261212.sha256").read_text().split()[0]
assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == SHA, "plan changed"
SEED, N_NEG, N_POS, N_BATCH = 20261213, 600, 100, 7
OUT, KEYD = MAIN / "forms/screen_check_v1", MAIN / "forms/screen_check_v1_internal"
FIELDS = ["abstract", "no_claim_reason", "ref", "claim", "modifier", "modifier_text", "modifier_type", "symmetric",
          "exposure", "exposure_text", "outcome", "outcome_text", "form", "u_reason", "stronger_in", "xy_direction",
          "evidence", "main_effect", "main_effect_ref", "effect_reported", "n_total", "cohorts", "population", "note"]
GUIDE = MAIN / "lit/GUIDELINE_P4_v1.1.md"
if OUT.exists():
    raise SystemExit(f"{OUT} exists; the kit is built once")

neg = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN / "lit/corpus_S1N.jsonl")}
pos = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")}
first = {str(d["pmid"]) for d in json.load(open(MAIN / "forms/human_round_v1/_KEY_human_round_v1.json"))["items"]}
second = {str(d["pmid"]) for d in json.load(open(MAIN / "forms/human_round_v2_internal/_KEY_human_round_v2.json"))["items"]}
pilot = {str(json.loads(l)["pmid"]) for l in open(MAIN / "lit/pilot300.jsonl")}
oa = {str(v["pmid"]) for v in json.load(open(MAIN / "forms/test_audit_v2_internal/test_audit_v2_key.json"))["tests"].values()}
excl = first | second | pilot | oa
assert len(neg) == 9138 and len(pos) == 2567
neg_ids = sorted(neg, key=int)
pos_ids = sorted((p for p in pos if p not in excl), key=int)
rng = np.random.default_rng(SEED)
pick = [(p, "neg") for p in rng.choice(neg_ids, N_NEG, replace=False).tolist()] + \
       [(p, "pos") for p in rng.choice(pos_ids, N_POS, replace=False).tolist()]
order = [pick[i] for i in rng.permutation(len(pick))]

OUT.mkdir(parents=True)
KEYD.mkdir(parents=True, exist_ok=True)
key = []
per = len(order) // N_BATCH
for b in range(1, N_BATCH + 1):
    blocks = []
    with open(OUT / f"coding_sheet_blank_batch{b}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for k in range((b - 1) * per + 1, b * per + 1):
            p, st = order[k - 1]
            nid = f"N{k:03d}"
            r = (neg if st == "neg" else pos)[p]
            lines = r["block"].split("\n")
            assert lines[0].startswith(f"### a={r['a']} ")
            lines[0] = f"### {nid}   (published {r['year']})"
            blocks.append("\n".join(lines))
            key.append(dict(n=nid, batch=b, pmid=p, corpus_a=r["a"], status=st,
                            corpus="lit/corpus_S1N.jsonl" if st == "neg" else "lit/corpus_S1P.jsonl"))
            w.writerow([nid] + [""] * (len(FIELDS) - 1))
    (OUT / f"abstracts_N_batch{b}.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
assert len(key) == N_NEG + N_POS
shutil.copy2(GUIDE, OUT / GUIDE.name)
(OUT / "README_screen_check_v1.md").write_text(f"""# P4 coding of a literature-search sample (guideline v1.1): instructions for the annotators

This is a **real human annotation round**: {len(key)} abstracts drawn at random from the PubMed search of this study, used to estimate how many "effect-modification claims" the search covers. Its results will be reported in the paper whatever they show. Many of the abstracts contain no such claim; that is expected.

## Files

| File | Use |
|---|---|
| `GUIDELINE_P4_v1.1.md` | The guideline (in English, about 20 minutes), the same as in the earlier human annotation rounds. |
| `abstracts_N_batch1.txt` … `abstracts_N_batch{N_BATCH}.txt` | {N_BATCH} batches of abstracts, {per} per batch, numbered N001–N{len(key):03d}, sentences labeled s1, s2, ... |
| `coding_sheet_blank_batch1.csv` … `coding_sheet_blank_batch{N_BATCH}.csv` | One coding sheet per batch, with one row reserved for each abstract. |
| `statement_template.txt` | Statement; fill in and sign one per batch. |

## Division of work

- Each batch is coded by **two people, independently**. X.L. assigns the batches; one person may take several batches.
- Work only on the batches assigned to you.

## What to do

1. Read the guideline `GUIDELINE_P4_v1.1.md`. Read carefully the examples in section 5, the steps in section 6 and the table in section 3.4 of which evidence code goes with which form. Leave the `evidence` column empty for U-form and U-vague.
2. Read the abstracts of your batch one by one and enter their effect-modification claims in the coding sheet of the batch; save it as `coding_sheet_N_batch<batch number>_<your initials>.csv`:
   - One claim per row. If an abstract has several claims, add one row for each, with the same number in the `abstract` column (for example N037).
   - For an abstract without a claim, keep one row and fill in only `no_claim_reason` (for example `no modifier claim`, `level difference only`, `non-human`, `review`).
   - Use only the codes listed in the guideline. In the `cohorts` column, write the cohort names, separated by semicolons (for example `ADNI; A4`); leave it empty if there are none.
   - Fill in `symmetric` with `true` or `false`, and `n_total` with an integer; leave `n_total` empty if the abstract does not give it.
3. When a batch is done, write the batch number on a copy of `statement_template.txt`, sign and date it, and return it with the sheet of that batch.

Expected time: about 3–5 hours per batch (abstracts without a claim are quick, those with claims slower); the work can be split over several sessions.

## Rules

- The two people of a batch work **independently** and do not discuss individual abstracts before returning their sheets.
- Judge from the abstract text only; do not consult the full text or any database.
- Do not use any AI tool (including translation and summarization tools) to read the abstracts or to make judgments.
- You cannot see any model annotation of these abstracts, and do not look for one.
- Cases the guideline does not cover: code them as you understand them and write one sentence in the `note` column. Do not change the guideline during the round.

## What happens next

- The analyst first checks the format and the codes of each sheet; a sheet with problems is returned to you for correction.
- Abstracts on which the two people of a batch disagree are adjudicated by the two of them together after discussion, with a one-sentence reason for every change; any they cannot settle are decided by a third person, and this is recorded.
""", encoding="utf-8")
(OUT / "statement_template.txt").write_text("""P4 coding of a literature-search sample (guideline v1.1): annotator statement

I coded the abstracts of batch ____ (abstracts_N_batch____.txt) myself, following GUIDELINE_P4_v1.1.md.
I worked independently of the other annotator of this batch and did not discuss individual abstracts before handing
in my sheet. I used only the abstract text. I did not use any AI tool to read the abstracts or to decide a code.
I did not see any model annotation of these abstracts.

Time spent (hours): ______
File handed in: coding_sheet_N_batch____________.csv

Name: ____________________     Role / affiliation: ____________________
Signature: ____________________     Date: ____________________
""", encoding="utf-8")
json.dump(dict(plan=PLAN.name, seed=SEED, frame=dict(negatives=len(neg_ids), positives_eligible=len(pos_ids)),
               items=key), open(KEYD / "_KEY_screen_check_v1.json", "w"), indent=0)

bad = re.compile(r"claude|anthropic|opus|qwen|gemma|gemini|gpt|llama|prescreen|negative|positive|stratum", re.I)
pm_re = re.compile("|".join(rf"\b{d['pmid']}\b" for d in key))
leaks = []
for f in OUT.glob("*"):
    if f.suffix not in (".txt", ".md", ".csv"):
        continue
    t = f.read_text(encoding="utf-8")
    if pm_re.search(t):
        leaks.append((f.name, "pmid"))
    if (f.suffix in (".txt", ".csv") and not f.name.startswith("abstracts_")) or f.name.startswith("README"):
        m = bad.search(t)
        if m:
            leaks.append((f.name, m.group(0)))
assert not leaks, leaks
z = MAIN / "forms/screen_check_v1.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT.glob("*")):
        zf.write(f, f"screen_check_v1/{f.name}")
log = [f"built {datetime.now().isoformat(timespec='seconds')}; plan SN sha {SHA[:12]}; seed {SEED}; negatives {len(neg_ids)} "
       f"(sampled {N_NEG}); eligible positives {len(pos_ids)} (sampled {N_POS}); batches {N_BATCH} x {per}; "
       f"negatives per batch {[sum(d['status'] == 'neg' for d in key if d['batch'] == b) for b in range(1, N_BATCH + 1)]}"]
for f in sorted(OUT.glob("*")) + [z]:
    log.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
(KEYD / "build_log.txt").write_text("\n".join(log) + "\n")
print(log[0])
