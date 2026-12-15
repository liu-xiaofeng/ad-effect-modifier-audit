#!/usr/bin/env python3
"""Plan HR2 (provenance/posthoc_HR2_second_reference_20261211.txt): blank kit for the second human reference round.

60 corpus abstracts: 30 from stratum T (at least one of the five earlier annotations compiled a testable claim) and 30
from stratum R (the others), excluding the first reference, the development pilot and the plan OA abstracts; seed
20261212; shuffled and numbered K01-K60. Abstracts are rendered exactly as the models see them (corpus block), with K
ids instead of indices; no PubMed identifier, journal, stratum or model output. Guideline 1.1 (the guideline of the
model annotations). Writes forms/human_round_v2/ + zip; the key goes to forms/human_round_v2_internal/. Reads the claim
lists of the five annotations for the strata only (testable flags). Builds once.
usage: make_human_round_v2.py"""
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
PLAN = MAIN / "provenance/posthoc_HR2_second_reference_20261211.txt"
SHA = (MAIN / "provenance/posthoc_HR2_second_reference_20261211.sha256").read_text().split()[0]
assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == SHA, "plan changed"
SEED, N_T, N_R = 20261212, 30, 30
OUT, KEYD = MAIN / "forms/human_round_v2", MAIN / "forms/human_round_v2_internal"
RUNS = {"ensemble": "ensemble_v1", "claude": "full_claude_relay_v1.1_r2", "q38": "full_q38_v1.1_r2",
        "gemma": "full_gemma4_v1.1_r2", "q4": "full_q4_v1.1_r2"}
FIELDS = ["abstract", "no_claim_reason", "ref", "claim", "modifier", "modifier_text", "modifier_type", "symmetric",
          "exposure", "exposure_text", "outcome", "outcome_text", "form", "u_reason", "stronger_in", "xy_direction",
          "evidence", "main_effect", "main_effect_ref", "effect_reported", "n_total", "cohorts", "population", "note"]
GUIDE = MAIN / "lit/GUIDELINE_P4_v1.1.md"
if OUT.exists():
    raise SystemExit(f"{OUT} exists; the kit is built once")

corpus = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")}
first = {str(d["pmid"]) for d in json.load(open(MAIN / "forms/human_round_v1/_KEY_human_round_v1.json"))["items"]}
pilot = {str(json.loads(l)["pmid"]) for l in open(MAIN / "lit/pilot300.jsonl")}
oa = {str(v["pmid"]) for v in json.load(open(MAIN / "forms/test_audit_v2_internal/test_audit_v2_key.json"))["tests"].values()}
excl = first | pilot | oa
elig = sorted((p for p in corpus if p not in excl), key=int)
T = set()
for run in RUNS.values():
    for l in open(MAIN / "claims" / run / "claims.jsonl"):
        c = json.loads(l)
        if c.get("testable"):
            T.add(str(c["pmid"]))
sT = [p for p in elig if p in T]
sR = [p for p in elig if p not in T]
assert (len(elig), len(sT), len(sR)) == (2237, 268, 1969), (len(elig), len(sT), len(sR))
rng = np.random.default_rng(SEED)
pick = [(p, "T") for p in rng.choice(sT, N_T, replace=False).tolist()] + \
       [(p, "R") for p in rng.choice(sR, N_R, replace=False).tolist()]
order = [pick[i] for i in rng.permutation(len(pick))]

OUT.mkdir(parents=True)
KEYD.mkdir(parents=True, exist_ok=True)
blocks, key = [], []
for k, (p, st) in enumerate(order, start=1):
    kid = f"K{k:02d}"
    r = corpus[p]
    lines = r["block"].split("\n")
    assert lines[0].startswith(f"### a={r['a']} ")
    lines[0] = f"### {kid}   (published {r['year']})"
    blocks.append("\n".join(lines))
    key.append(dict(k=kid, pmid=p, corpus_a=r["a"], stratum=st))
(OUT / "abstracts_K.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
with open(OUT / "coding_sheet_blank.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(FIELDS)
    for d in key:
        w.writerow([d["k"]] + [""] * (len(FIELDS) - 1))
shutil.copy2(GUIDE, OUT / GUIDE.name)
(OUT / "README_human_round_v2.md").write_text("""# P4 human annotation round 2 (guideline v1.1): instructions for the two annotators

This is a **real human annotation round**, used as a second human reference to check the quality of the model annotations. Its results will be reported in the paper whatever they show.

## What to do

1. Read the guideline `GUIDELINE_P4_v1.1.md` (in English, about 20 minutes). Read carefully the examples in section 5, the steps in section 6 and the table in section 3.4 of which evidence code goes with which form. Leave the `evidence` column empty for U-form and U-vague.
2. Read the 60 abstracts in `abstracts_K.txt`. They are numbered K01–K60, and their sentences are labeled s1, s2, ...
3. Enter the effect-modification claims of each abstract in `coding_sheet_blank.csv` and save it as `coding_sheet_K_<your initials>.csv`:
   - One claim per row. If an abstract has several claims, add one row for each, with the same number in the `abstract` column (for example K07).
   - For an abstract without a claim, keep one row and fill in only `no_claim_reason` (for example `level difference only`, `non-human`).
   - Use only the codes listed in the guideline. In the `cohorts` column, write the cohort names, separated by semicolons (for example `ADNI; A4`); leave it empty if there are none.
   - Fill in `symmetric` with `true` or `false`, and `n_total` with an integer; leave `n_total` empty if the abstract does not give it.
4. When you have finished, sign and date `statement_template.txt` and return it with the sheet.

Expected time: about 12–16 hours per person (the first round of 60 abstracts took 11.5–14 hours); the work can be split over several sessions.

## Rules

- The two annotators work **independently** and do not discuss any abstract before returning their sheets.
- Judge from the abstract text only; do not consult the full text or any database.
- Do not use any AI tool (including translation and summarization tools) to read the abstracts or to make judgments.
- You cannot see the model annotations of these abstracts, and do not look for them.
- Cases the guideline does not cover: code them as you understand them and write one sentence in the `note` column. Do not change the guideline during the round.

## What happens next

- The analyst first checks the format and the codes of both sheets; a sheet with problems is returned to you for correction.
- Abstracts on which the two of you disagree are adjudicated by the two of you together after discussion, with a one-sentence reason for every change; any you cannot settle are decided by X.L., and this is recorded.
- The merged consensus is the second human reference, used to compute the agreement of each model annotation with people.
""", encoding="utf-8")
(OUT / "statement_template.txt").write_text("""P4 human coding round 2 (guideline v1.1): annotator statement

I coded the 60 abstracts K01-K60 in abstracts_K.txt myself, following GUIDELINE_P4_v1.1.md.
I worked independently of the other annotator and did not discuss individual abstracts before handing in my sheet.
I used only the abstract text. I did not use any AI tool to read the abstracts or to decide a code.
I did not see any model annotation of these abstracts.

Time spent (hours): ______
File handed in: coding_sheet_K_______.csv

Name: ____________________     Role / affiliation: ____________________
Signature: ____________________     Date: ____________________
""", encoding="utf-8")
json.dump(dict(plan=PLAN.name, seed=SEED, frame=dict(eligible=len(elig), T=len(sT), R=len(sR)), items=key),
          open(KEYD / "_KEY_human_round_v2.json", "w"), indent=0)

bad = re.compile(r"claude|anthropic|opus|qwen|gemma|gemini|gpt|llama|stratum|testable claim was compiled", re.I)
pm_re = re.compile("|".join(rf"\b{d['pmid']}\b" for d in key))
leaks = [(f.name, rx.search(f.read_text(encoding="utf-8")).group(0)) for f in OUT.glob("*") if f.suffix in (".txt", ".md", ".csv")
         for rx in (pm_re,) if rx.search(f.read_text(encoding="utf-8"))]
leaks += [(f.name, bad.search(f.read_text(encoding="utf-8")).group(0)) for f in OUT.glob("*")
          if f.suffix in (".txt", ".csv") or f.name.startswith("README") if bad.search(f.read_text(encoding="utf-8"))]
assert not leaks, leaks
z = MAIN / "forms/human_round_v2.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT.glob("*")):
        zf.write(f, f"human_round_v2/{f.name}")
log = [f"built {datetime.now().isoformat(timespec='seconds')}; plan HR2 sha {SHA[:12]}; seed {SEED}; frame {len(elig)} "
       f"(T {len(sT)}, R {len(sR)}); sampled T {N_T}, R {N_R}"]
for f in sorted(OUT.glob("*")) + [z]:
    log.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
(KEYD / "build_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
