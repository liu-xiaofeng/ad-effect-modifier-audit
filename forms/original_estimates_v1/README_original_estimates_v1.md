# P4 original estimates (v1): instructions for the extractors

This round extracts, from the **full texts of the papers**, the numbers that the original authors report. This study tested a set of "effect-modification claims" made in abstracts (for example, "the association of amyloid with memory is stronger in APOE ε4 carriers"). We now need to know how large the modification is that the original paper itself reports (the interaction term, or the estimates in each group), and how it compares with the overall association (the main effect) in the same paper. The result will be reported in the paper whatever it shows.

You will not see any test result of this study; please do not look for one.

## Files

| File | Use |
|---|---|
| `GUIDE_original_estimates_v1.md` | The guide (in English, about 25 minutes). Read section 3 (which estimate to take) and section 4 (what each column means) carefully; section 5 has examples. |
| `extraction_sheet_batch1.xlsx` … `extraction_sheet_batch6.xlsx` | One workbook per batch. Sheet `claims`: one claim per row; the blue columns are the claim as recorded from the abstract, the red columns are yours to fill in (some with drop-down lists; hover over a column name to see its description). Sheet `papers`: one paper per row, with PubMed / PMC links; record whether you obtained the full text and the supplementary material. |
| `statement_template.txt` | Statement; fill in and sign one per batch. |

195 papers and 281 claims in all, in 6 batches:

| Batch | Papers | Claims |
|---|---|---|
| 1 | 33 | 51 |
| 2 | 33 | 49 |
| 3 | 33 | 40 |
| 4 | 32 | 52 |
| 5 | 32 | 47 |
| 6 | 32 | 42 |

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
