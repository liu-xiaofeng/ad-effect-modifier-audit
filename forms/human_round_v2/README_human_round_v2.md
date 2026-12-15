# P4 human annotation round 2 (guideline v1.1): instructions for the two annotators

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
