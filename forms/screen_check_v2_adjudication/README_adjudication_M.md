# P4 coding of a literature-search sample (guideline v1.1): adjudication instructions

Both annotation sheets of this round (M001–M140, 2 batches) have been received, thank you. In this step the two of you resolve your disagreements into one joint answer (the "consensus"), in the same way as in the earlier human annotation rounds.

## What is in the pack

- `abstracts_M_disagree.txt`: the 106 abstracts on which the two of you disagree, in the same format and numbering as the batch files `abstracts_M_batch*.txt`.
- `adjudication_sheet_M.csv`: one block per abstract with a disagreement; each block contains, in order:
  - an `ABSTRACT` row: the overall difference between the two of you on this abstract (whether there is a modification claim, how many claims each coded, how many matched);
  - paired `FZ` / `XY` rows: the two codings of the same claim, with the same `pair` (P1, P2, ...); the `fields_differ` column lists the fields that differ; a claim coded by only one of you is labeled `FZ-only-…` or `XY-only-…`;
  - a `CONSENSUS` row: empty, for the consensus.
- `consensus_prefill_M.csv`: the 34 abstracts on which you already agree, prefilled with the agreed coding and labeled "agreed — no action"; nothing needs to be done with them.
  - The `other_fields_differ` column lists fields outside the comparison that the two of you filled in differently (for example `cohorts`, `main_effect`). You may look at them, but they need no action.
- `GUIDELINE_P4_v1.1.md`: the guideline, the same file as used for the annotation.
- `statement_adjudication_M.txt`: the adjudication statement, to be signed by both of you.

## How to do it

1. Together, read each abstract in `abstracts_M_disagree.txt` with its block in `adjudication_sheet_M.csv`.
2. Decide from the abstract text and guideline v1.1 only; do not consult the full text, do not use any AI tool (including translation tools), and do not look at any model annotation.
3. Enter the consensus in the `CONSENSUS` row of the block, with the same columns as the original sheet:
   - one consensus claim per row; add rows within the block if needed, with the same number in the `abstract` column and `CONSENSUS` in `row_type`;
   - if you agree after discussion that the abstract has no claim: keep one `CONSENSUS` row and fill in only `no_claim_reason`.
4. For every field of a consensus claim that differs from either original coding, write a one-sentence reason in the `resolution_reason` column, for example "modifier: the sentence stratifies by amyloid status, not by diagnosis".
5. If you cannot agree, write "unresolved" and both reasons in `resolution_reason`; do not force a choice. These abstracts are then passed to a third person for a decision, and this is recorded.
6. When finished, sign `statement_adjudication_M.txt` and return it with the completed `adjudication_sheet_M.csv`.

## Notes

- Leave your original annotation sheets as they are; do not change or resubmit them. The consensus is written only in this adjudication sheet.
- Expected time: a few minutes per abstract, depending on the number of disagreements.
- The paper reports both annotators' original codings and the adjudicated consensus separately.
