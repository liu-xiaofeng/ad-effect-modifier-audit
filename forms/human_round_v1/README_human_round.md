# P4 human annotation round (guideline v1.1): instructions for the two annotators

This is a **real human annotation round**, used to check the quality of the model annotations. Its results will be reported in the paper whatever they show.

## What to do

1. Read the guideline `GUIDELINE_P4_v1.1.md` (in English, about 20 minutes). Read carefully the examples in section 5, the steps in section 6 and the table in section 3.4 of which evidence code goes with which form. Leave the `evidence` column empty for U-form and U-vague.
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
