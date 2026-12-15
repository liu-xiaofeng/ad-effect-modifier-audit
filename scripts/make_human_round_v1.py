#!/usr/bin/env python3
"""P4 main, WP3: blank kit for the REAL human coding round under guideline v1 (two people, independent, signed).

60 abstracts = the 40 pilot abstracts that were coded twice by models (pilot batch 9; Claude v0 x 2, and Qwen v1 in WP2)
             + 20 S1-positive abstracts NOT in the pilot sample (seeded draw, seed 20261121; Qwen v1 from the full run),
shuffled (same seed) and renumbered H01-H60. Abstracts are rendered exactly as the model annotator sees them (pilot
sentence splitter), with H ids instead of indices; no PMID, journal, stratum or prescreen result.
Writes main/forms/human_round_v1/{abstracts_H.txt, coding_sheet_blank.csv, GUIDELINE_P4_v1.md, README_human_round.md,
statement_template.txt, _KEY_human_round_v1.json} and main/forms/human_round_v1.zip (everything except the key).
No model annotation is copied into the kit. Nothing is sent to anyone by this script."""
import csv
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
PILOT = MAIN.parent / "pilot"
SEED = 20261121
FIELDS = ["abstract", "no_claim_reason", "ref", "claim", "modifier", "modifier_text", "modifier_type", "symmetric",
          "exposure", "exposure_text", "outcome", "outcome_text", "form", "u_reason", "stronger_in", "xy_direction",
          "evidence", "main_effect", "main_effect_ref", "effect_reported", "n_total", "cohorts", "population", "note"]

README = """# P4 human annotation round (guideline v1): instructions for the two annotators

This is a **real human annotation round**, used to check the quality of the model annotations. Its results will be reported in the paper whatever they show.

## What to do

1. Read the guideline `GUIDELINE_P4_v1.md` (in English, about 20 minutes). Read the examples in section 5 and the steps in section 6 carefully.
2. Read the 60 abstracts in `abstracts_H.txt`. They are numbered H01–H60, and their sentences are labelled s1, s2, ...
3. Enter the effect-modification claims of each abstract in `coding_sheet_blank.csv` and save it as `coding_sheet_<your initials>.csv`:
   - One claim per row. If an abstract has several claims, add one row for each, with the same number in the `abstract` column (for example H07).
   - For an abstract without a claim, keep one row and fill in only `no_claim_reason` (for example `level difference only`, `non-human`).
   - Use only the codes listed in the guideline. In the `cohorts` column, write the cohort names, separated by semicolons (for example `ADNI; A4`); leave it empty if there are none.
   - Fill in `symmetric` with `true` or `false`, and `n_total` with an integer; leave `n_total` empty if the abstract does not give it.
4. When you have finished, sign and date `statement_template.txt` and return it with the sheet.

Expected time: 2.5–3.5 hours per person; the work can be split over several sessions.

## Rules

- The two annotators work **independently** and do not discuss any abstract before returning their sheets.
- Judge from the abstract text only; do not consult the full text or any database.
- Do not use any AI tool (including translation and summarization tools) to read the abstracts or to make judgements.
- You cannot see the model annotations, and do not look for them.
- Cases the guideline does not cover: code them as you understand them and write one sentence in the `note` column. Do not change the guideline during the round.

## What happens next

- The analyst puts the two sheets and the model annotations together and computes agreement on: whether there is a modification claim, the modifier, the form, the evidence type, the direction and the main effect.
- Items on which the two annotators disagree are adjudicated by the two of them after discussion. The adjudication is recorded.
- In the paper, only these 60 abstracts are called "human annotation"; all other annotations are stated to be model annotations.
"""

STATEMENT = """P4 human coding round (guideline v1): annotator statement

I coded the 60 abstracts H01-H60 in abstracts_H.txt myself, following GUIDELINE_P4_v1.md.
I worked independently of the other annotator and did not discuss individual abstracts before handing in my sheet.
I used only the abstract text. I did not use any AI tool to read the abstracts or to decide a code.
I did not see any model annotation of these abstracts.

Time spent (hours): ______
File handed in: coding_sheet_______.csv

Name: ____________________     Role / affiliation: ____________________
Signature: ____________________     Date: ____________________
"""


def main():
    out = MAIN / "forms/human_round_v1"
    if (out / "_KEY_human_round_v1.json").exists():
        raise SystemExit("kit already made")
    out.mkdir(parents=True, exist_ok=True)
    smp = json.load(open(PILOT / "lit/sample_P4.json"))
    corpus = {json.loads(l)["pmid"]: json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")}
    pilot_pm = {it["pmid"] for it in smp["items"]}
    rng = random.Random(SEED)
    sel = [(d["pmid"], "pilot_double_S1-P") for d in smp["double"]]
    fresh = sorted((p for p in corpus if p not in pilot_pm), key=int)
    sel += [(p, "fresh_S1-P") for p in rng.sample(fresh, 20)]
    rng.shuffle(sel)
    blocks, key = [], []
    for k, (p, src) in enumerate(sel, start=1):
        h = f"H{k:02d}"
        r = corpus[p]
        lines = r["block"].split("\n")
        assert lines[0].startswith(f"### a={r['a']} ")
        lines[0] = f"### {h}   (published {r['year']})"
        blocks.append("\n".join(lines))
        key.append(dict(h=h, pmid=p, source=src, corpus_a=r["a"],
                        pilot_a=next((it["a"] for it in smp["items"] if it["pmid"] == p), None)))
    (out / "abstracts_H.txt").write_text("\n\n".join(blocks) + "\n")
    with open(out / "coding_sheet_blank.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for k in range(1, 61):
            w.writerow([f"H{k:02d}"] + [""] * (len(FIELDS) - 1))
    shutil.copy2(MAIN / "lit/GUIDELINE_P4_v1.md", out / "GUIDELINE_P4_v1.md")
    (out / "README_human_round.md").write_text(README)
    (out / "statement_template.txt").write_text(STATEMENT)
    json.dump(dict(seed=SEED, items=key), open(out / "_KEY_human_round_v1.json", "w"), indent=0)
    z = MAIN / "forms/human_round_v1.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("README_human_round.md", "GUIDELINE_P4_v1.md", "abstracts_H.txt", "coding_sheet_blank.csv",
                  "statement_template.txt"):
            zf.write(out / f, f"human_round_v1/{f}")
    src = {}
    for d in key:
        src[d["source"]] = src.get(d["source"], 0) + 1
    print(f"kit: 60 abstracts {src}; zip {z.name} ({z.stat().st_size // 1024} KB, key excluded)")


if __name__ == "__main__":
    main()
