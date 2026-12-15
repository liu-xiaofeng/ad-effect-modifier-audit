# Original estimates v1: guide for the extractors

Version 1.0, 12 December 2026. Read this guide once in full (about 25 minutes) before you start, and keep it open
while you extract. Sections 3 and 4 are the core.

## 1. What this round is for

Each row of the extraction sheet is one claim made in the abstract of a published paper: that the association
between an exposure (X) and an outcome (Y) differs between groups defined by a modifier (M), for example "the
association of amyloid with memory decline was stronger in APOE ε4 carriers". The left-hand (blue) columns show the
claim as it was recorded from the abstract.

Your task is to find, in the **full text and the supplementary material** of the paper, the numbers behind this claim:
the estimate of the modification (the interaction, or the X-Y estimates in each group) and the estimate of the
overall X-Y association in all participants (the main effect), with their uncertainty and scale. You record what the
paper reports; you do not compute, convert or judge anything beyond what the items ask.

You will not see any result of our study, and please do not look for one. Two people extract every paper
independently; where they differ, a third person reads the paper and decides.

## 2. Before you start a paper

1. Open the paper through the PubMed link (or the PMC link, if given). Use your library's institutional access for
   papers that are not open. Download the supplementary material if there is any.
2. In the `papers` sheet, fill `full_text` (yes / no) and `supplement` (checked / none_exists / not_accessible).
   If you cannot obtain the full text, write `no`, fill `E1 analysis found` = `not_found` for its claims, and write
   "no full text" in the note. Do not extract from the abstract.
3. Read the Methods (statistical analysis) and find the analysis that the abstract's claim sentence summarizes.

## 3. Which estimate to record

- **Match the claim.** Record the estimate for the exposure, outcome and modifier of the row (blue columns). If the
  paper reports the modification for several outcomes, regions, time points or tracers, take the one that the
  claim sentence names; if the claim is general ("cognition"), take the one the paper presents as primary, and list
  the others in the note (one line).
- **Several models.** If the same estimate is given for several models (for example unadjusted and adjusted), take
  the model the paper calls primary or main; if none is called primary, take the most adjusted model shown in the main
  text. Record its covariates in E9.
- **Main text first.** Prefer numbers in the main text tables, then the main text, then the supplement. Record where
  they are in E12 (for example `Table 2`, `Fig. 3B`, `Suppl. Table S4`).
- **Figures.** If a number exists only in a figure (for example a slope read off a plot), do not estimate it from the
  plot: leave the cell empty, set E13 = `yes`, and describe in the note what the figure shows. Exception: numbers
  printed on the figure itself count as printed numbers (E13 = `yes`, value recorded).
- **As printed.** Copy numbers exactly as printed, with their decimals and signs (`-0.21`, `0.004`, `<0.001`). Do not
  round, re-scale or convert units. A missing value stays empty. Do not write "NA" or "-".
- **Group estimates (E6, E7).** E6 is the X-Y estimate in the group the claim names as stronger (blue column
  `stronger group`), E7 in the other group. For a continuous modifier (for example "higher amyloid"), E6 and E7 are
  the estimates at the levels the paper reports (for example the highest and lowest tertile); if the paper reports
  only an interaction with the continuous modifier, leave E6 and E7 empty.
- **Main effect (E8).** The estimate of X on Y in all participants together, without the interaction term, as the
  paper reports it. If the paper reports only the X coefficient of a model that also contains the interaction term,
  that is not the main effect: leave E8 empty and mention it in the note.
- **Interaction term (E5).** The coefficient of the product term X × M (or the test of the difference between groups).
  In `E5 term`, write the term and the coding of M as the paper gives it (for example `amyloid × APOE4; non-carriers
  = 0`). If only a P value for the interaction is given, record E5 P and leave the estimate empty.
- **Ratios.** For odds or hazard ratios, record the ratio and its CI as printed (not the log).
- **SE or CI.** Record whichever the paper gives; if both, both. Record t or z statistics in the note.
- **n.** E6 n, E7 n and E8 N are the numbers of participants in that estimate, if printed (not the whole sample if
  the analysis used fewer).

## 4. The items

| Item | Values | Question |
|---|---|---|
| E1 analysis found | interaction_test, subgroup_estimates, both, mentioned_only, not_found | What analysis of this modification does the full text report? `interaction_test`: a test of the product term or of the group difference; `subgroup_estimates`: X-Y estimates in each group without a test of their difference; `both`; `mentioned_only`: the full text states the modification but gives no estimate or test; `not_found`: the full text does not contain it (or no full text). |
| E2 design | cross_sectional, longitudinal, other | Is the outcome measured at one time point, or as change or repeated measures? |
| E3 model | linear, logistic, cox, correlation, other | The type of model behind the estimates. Mixed or GEE models of a continuous outcome are `linear`. |
| E4 metric | unstandardized_beta, standardized_beta, correlation_r, odds_ratio, hazard_ratio, other | The metric of the estimates you record. `standardized_beta`: the paper says standardized (β, std. β) or X and Y were z-scored. If unsure between the first two, choose `unstandardized_beta` and explain in the note. |
| E5 est / se / ci_low / ci_high / p | numbers as printed | The interaction estimate and its uncertainty. |
| E5 term | free text | The interaction term and the coding of M. |
| E6 est / se / ci_low / ci_high / p / n | numbers as printed | X-Y estimate in the group named as stronger. |
| E7 est / se / ci_low / ci_high / p / n | numbers as printed | X-Y estimate in the other group. |
| E8 est / se / ci_low / ci_high / p / N | numbers as printed | X-Y estimate in all participants (main effect). |
| E9 covariates | free text | Covariates of the model you took (for example `age, sex, education`); `none` if unadjusted. |
| E10 X scale / Y scale | free text | Units or scaling of X and Y (for example `per 1 SD`, `SUVR`, `centiloid`, `carriers vs non-carriers`, `MMSE points per year`). |
| E11 SD X / SD Y | numbers as printed | Standard deviations of X and Y in the analysed sample, if printed (for example in Table 1). |
| E12 location | free text | Where the numbers are. |
| E13 figure only | yes, no | Did any recorded number (or a missing one) come only from a figure? |
| E14 direction | agrees, reversed, unclear, not_applicable | Does the modification the paper reports go in the direction of the claim (the group named as stronger shows the stronger X-Y association)? `not_applicable` when E1 is `mentioned_only` or `not_found`. |
| E15 hypothesis | yes, no, not_stated | Does the paper state, before its results (Introduction or Methods), that it would test this modification? |
| note | free text | Anything the items do not cover, in one or two sentences. |

## 5. Examples

1. *Claim*: "The association between amyloid PET and memory was stronger in APOE ε4 carriers." *Paper*: Table 3
   reports, in a linear model adjusted for age, sex and education, amyloid × APOE4 β = -0.12 (SE 0.05), P = 0.02,
   APOE4 non-carriers coded 0, and separate slopes: carriers β = -0.20 (95% CI -0.28 to -0.12, n = 140), non-carriers
   β = -0.08 (-0.13 to -0.03, n = 310). Table 2 gives the amyloid-memory β in all 450, -0.11 (SE 0.02).
   *Record*: E1 `both`; E2 per design; E3 `linear`; E4 per the paper (`unstandardized_beta` unless stated); E5 est
   `-0.12`, se `0.05`, p `0.02`, term `amyloid × APOE4; non-carriers = 0`; E6 `-0.20`, ci `-0.28`/`-0.12`, n `140`;
   E7 `-0.08`, ci `-0.13`/`-0.03`, n `310`; E8 `-0.11`, se `0.02`, N `450`; E9 `age, sex, education`; E12 `Tables 2-3`;
   E13 `no`; E14 `agrees` (the negative slope is steeper in carriers, i.e. worse memory with more amyloid).
2. *Claim*: "Tau was associated with cognitive decline only in women." *Paper*: reports r = -0.41 (P < 0.001) in women
   and r = -0.09 (P = 0.31) in men, no test of the difference. *Record*: E1 `subgroup_estimates`; E3 `correlation`;
   E4 `correlation_r`; E5 empty; E6 `-0.41`, p `<0.001`; E7 `-0.09`, p `0.31`; E8 empty unless the paper gives r for
   all; E14 `agrees`.
3. *Claim*: "The effect did not differ by sex" is not in this sheet (only claims that an association differs).
4. *Claim*: "...stronger in amyloid-positive participants". *Paper*: the Discussion says so, but the Results give only
   a figure with two regression lines and no numbers. *Record*: E1 `mentioned_only` (or `subgroup_estimates` if the
   figure prints the slopes), E13 `yes`, note `Fig. 2 shows slopes; no numbers printed`.
5. *Paper behind a paywall that your library does not have*: `papers` sheet full_text `no`; every claim of the paper
   E1 `not_found`, note `no full text`.

## 6. Rules

- Work alone; do not discuss individual papers with the other extractor of your batch before handing in.
- Use the full text and supplement only; do not use any AI tool (including translation or summarization tools); do not
  contact the authors of the papers.
- Do not look for, and do not open, any result of our study.
- A case this guide does not cover: choose the answer you think fits best and write one sentence in the note. Do not
  change the guide along the way.
