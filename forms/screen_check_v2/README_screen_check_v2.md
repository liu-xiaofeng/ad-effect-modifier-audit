# P4 coding of a literature-search sample (guideline v1.1): instructions for the annotators

This is a **real human annotation round**: 140 abstracts drawn from the PubMed search of this study (none of them was in the previous round), used to estimate how many "effect-modification claims" the search covers. Its results will be reported in the paper whatever they show. Many of the abstracts contain no such claim; that is expected.

## Files

| File | Use |
|---|---|
| `GUIDELINE_P4_v1.1.md` | The guideline (in English, about 20 minutes), the same as in the earlier human annotation rounds. |
| `abstracts_M_batch1.txt` … `abstracts_M_batch2.txt` | 2 batches of abstracts, 70 per batch, numbered M001–M140, sentences labeled s1, s2, ... |
| `coding_sheet_blank_M_batch1.csv` … `coding_sheet_blank_M_batch2.csv` | One coding sheet per batch, with one row reserved for each abstract. |
| `statement_template.txt` | Statement; fill in and sign one per batch. |

## Division of work

- Each batch is coded by **two people, independently**. X.L. assigns the batches; one person may take several batches.
- Work only on the batches assigned to you.

## What to do

1. Read the guideline `GUIDELINE_P4_v1.1.md`. Read carefully the examples in section 5, the steps in section 6 and the table in section 3.4 of which evidence code goes with which form. Leave the `evidence` column empty for U-form and U-vague.
2. Read the abstracts of your batch one by one and enter their effect-modification claims in the coding sheet of the batch; save it as `coding_sheet_M_batch<batch number>_<your initials>.csv`:
   - One claim per row. If an abstract has several claims, add one row for each, with the same number in the `abstract` column (for example M037).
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
