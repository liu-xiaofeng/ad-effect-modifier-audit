# Audit of effect-modifier claims in Alzheimer's disease imaging abstracts

Code, prespecification records, claim lists and aggregate results for the manuscript
"Auditing interaction claims across Alzheimer's disease imaging cohorts with language models".

The main text reports a **three-model annotation workflow**. Each of the 2,567 prescreened abstracts was
annotated independently in three runs labelled Claude Opus 5.5, Gemma 4 and Qwen3.8. Disagreements triggered
blinded re-annotation. We used common statistical rules to pair each eligible interaction with its overall
association. The initial tests excluded cohorts named in each abstract, or ADNI if no cohort was named.
A separate analysis excluded additional source cohorts identified in the full texts.

For the 281 paired tests reported in the main text, start with [the ensemble records](claims/ensemble_v1/)
and [their confirmation results](confirm/confirm_ensemble_v1/). The [annotation workflow](#annotation-workflow)
below explains how these records relate to the single-model analyses.

## What you can verify from the release

- [The original ensemble report](confirm/confirm_ensemble_v1/SEALED_A1/analysis.txt) gives the discovery
  counts and the power analysis. Of 281 pairs, 6 interactions and 149 overall associations met their
  discovery criteria. The implied multiplier uses 274 claims with usable power curves at the observed
  threshold. [Power by claim group](results/posthoc/RS/rs.txt) shows which claims contributed most.
- [The human audit](forms/audit_release/mapping_audit_consensus.csv) distinguishes 13 strict matches,
  172 related tests and 96 tests that did not address the source claim. [The source-cohort check](results/posthoc/MG/mg_a2.txt)
  reports the exploratory analysis of associations within named groups after source exclusions.
- [The shared-test comparison](results/posthoc/RS/rs_a3.txt) reports how often a shared test crossed the
  discovery threshold in each list. These models used the same cohort data and statistical rules.
- [Figure source data](paper/figures/source_data/) and the figure scripts support inspection and
  regeneration of the plots. Repeating the full participant-level analysis requires controlled-access data
  and original inputs. See [release exclusions](#what-is-not-here) and [file verification](#checking-the-frozen-record).

## What is here

| Folder | Content |
|---|---|
| `provenance/` | The frozen prespecification (`prespecified_P4_main.txt` and its SHA-256), the design decisions, every dated addendum and the plans of the additional analyses, with their amendments and run logs |
| `lit/` | Annotation guideline (versions 1 and 1.1); PMIDs of the corpus (`corpus_S1P_pmids.tsv`) and of the 9,138 abstracts of the search frame that the prescreen left out (`corpus_S1N_pmids.tsv`, plan SN), with the SHA-256 of both corpus files |
| `scripts/` | Corpus building, model annotation, consistency rule, ensemble, claim compiler, confirmation runner, power simulation, analysis, the human annotation rounds, audits and the full-text extraction (`audit/`), and the additional analyses (`posthoc/`, `methods/`) |
| `engine/` | Test engine (`p4_core.py`), the typed-claim core, e-values and the cohort harmonization code |
| `grammar/` | Mapping from claim codes to cohort columns, polarity and proxy rules |
| `claims/` | Compiled claim lists for the ensemble and the six single-model annotations (corrected lists, and for the three models of the design also the uncorrected lists), the annotations of prescreen-negative abstracts (plan SN), and the consensus claim lists of the two human references and of the literature-search sample (plan SN) |
| `forms/` | The instruments of the human annotation rounds (instructions, blank coding sheets, statement templates, adjudication instructions) and their adjudicated consensus sheets; the per-test consensus of the audits (`audit_release/`); the blank full-text extraction kit of plan OE with its adjudication instructions, and the final extractions (`original_estimates_v1_release/`) |
| `results/` | Aggregate results: annotation agreement, development-split validation of the test instrument, safeguard selection, and the outputs of the additional analyses |
| `confirm/` | Run records with the SHA-256 of every sealed output, the analysis reports, stage logs and claim-level verdicts of every confirmation run |
| [`paper/figures/`](paper/figures/) | Plotting scripts and [source workbooks](paper/figures/source_data/) for Figs. 1–4 (`make_fig1.py` through `make_fig4.py`) and Supplementary Figs. 1–3 (`make_suppfig1.py` through `make_suppfig3.py`). The supplementary figures cover simulation checks, main effects in Hispanic and non-Hispanic Black participants, and selection on significance in the source studies, respectively. |

## Annotation workflow

**Three-model ensemble used in the main text.** We compared the three initial annotations for each abstract
on whether a modifier claim in the seven families was present and on the set of testable claim keys.
For the 1,698 abstracts meeting both agreement criteria, the ensemble retained the original records labelled
Claude Opus 5.5. The underlying model for that initial run could not be independently verified. For the
other 869, fresh instances of Claude Opus 5.5 annotated the abstract without seeing
the initial records. Each new reading supplied the final record for that abstract. [Addendum A3](provenance/addendum_A3_ensemble.txt)
designated this workflow for the main text before the first human consensus was available and before the
confirmation results were opened.

**Single-model primary analysis under the original plan.** The [original plan](provenance/prespecified_P4_main.txt)
specified a rule for selecting one of the three individual annotations. It used agreement with the first human
reference on whether an abstract contained a testable claim. The [selection record](results/safeguard_selection.txt)
and [unsealing record](confirm/UNSEAL_RECORD_20261121.txt) document the choice of Qwen3.8 before unsealing.
The [selected single-model analysis](confirm/confirm_q38_r2/) yielded 7 interaction discoveries among 272 pairs,
compared with 6 among 281 for the ensemble. Both analyses gave an implied relative size of 0.29 to two decimal places.

**Six individual models.** In addition to the three original annotations, we ran Qwen4 (plan NM),
Gemini 4 Carbon and GPT 6.2 Sol (plan NF) separately after unsealing. Only the three original models contributed
to the ensemble and were eligible for the original selection rule. The lists of tests varied across the six
single-model analyses, while the implied relative size ranged from 0.26 to 0.38. Each annotation has a claim
list in `claims/` and confirmation results in `confirm/`. For agreement with the first human reference,
`results/posthoc/NM/nm_kappa.txt` reports plan NM and `results/posthoc/NF/nf_kappa.txt` adds the two models
from plan NF.

**Prescreen check.** For plan SN, Qwen3.8 alone annotated the 9,138 prescreen-negative abstracts with the
settings of its original run. See `claims/full_q38_neg_v1.1_r2/` and `confirm/confirm_q38neg_r2/`.

## Human references, audits, external rating and full-text extraction

Two human references measure how well the annotations agree with people. For the first, two annotators coded 60
abstracts independently and resolved their disagreements together into a consensus. For the second (plan HR2), two
further annotators coded 60 other abstracts in the same way; these were sampled in two strata (abstracts from which at
least one earlier annotation compiled a testable claim, and the others). People also judged whether the compiled tests
examine the claims of their abstracts: two raters audited the paired tests of the ensemble (plan MA, with a full-text
source check) and a sample of the tests compiled under the single-model annotations (plan OA), and a rater outside the
author group rated 80 of the audited tests again (plan XR).

Plan SN measured, with the same human procedure, how many testable claims the prescreen left out: two annotators coded
a random sample of 700 abstracts of the search frame (600 that the prescreen left out and 100 that it kept) and, after
the model pass, 140 further prescreen-negative abstracts (those outside the first sample from which Qwen3.8 compiled a
testable claim, and 50 others, not marked as such); each set was adjudicated into a consensus. Plan OE extracted, from
the full texts and supplementary material of the source papers, the estimates that they report for the 281 paired
claims of the ensemble (195 papers): two people extracted every claim independently, and a third person outside the
author group adjudicated the 93 claims on which they differed. For one paper without an accessible journal full text,
the first author's doctoral dissertation was extracted as a separate record, used only in a sensitivity analysis.

Released: for each annotation round, the instructions (`forms/human_round_v1/`, `forms/human_round_v2/`,
`forms/screen_check_v1/`, `forms/screen_check_v2/`), the blank coding sheets, the statement templates and the
adjudication instructions (`forms/adjudication_v1.1/`, `forms/human_round_v2_adjudication/`,
`forms/screen_check_v1_adjudication/`, `forms/screen_check_v2_adjudication/`), the adjudicated consensus sheets
(`forms/consensus/`, `forms/consensus_v2/`, `forms/screen_check_v1_consensus/`, `forms/screen_check_v2_consensus/`) and
their compiled claim lists (`claims/human_consensus/`, `claims/human2_consensus/`, `claims/screen1_consensus/`,
`claims/screen3_consensus/`); for the full-text extraction, the blank kit (`forms/original_estimates_v1/`: instructions,
guide, the extraction workbooks with each claim as recorded and links to PubMed and PMC, statement template), the
adjudication instructions (`forms/original_estimates_v1_adjudication/`) and the final values
(`forms/original_estimates_v1_release/extractions_final.csv`); for the audits and the external rating, the scripts that
built the rating kits (`scripts/audit/`, including the instructions to the raters), the analysis scripts and, for the
two audits, the per-test consensus ratings (`forms/audit_release/`); for all of them, the plans and the aggregate results
(`results/posthoc/`). Instructions that were written in Chinese are given in English translation. Not released: the
individual coding, rating and extraction sheets and each person's own answers (including the per-test ratings of the
single external rater, whose results are given as aggregates), the signed statements, the kit keys and the abstract
files of the kits.

## Reference data for evaluating other systems

The human annotations, the audit ratings and the full-text extractions can also serve as a reference for evaluating
other systems that read this literature:

- the two human references, 60 abstracts each (`forms/consensus/`, `forms/consensus_v2/`; claim lists
  `claims/human_consensus/`, `claims/human2_consensus/`);
- the literature-search sample of plan SN, 700 abstracts and 140 abstracts (`forms/screen_check_v1_consensus/`,
  `forms/screen_check_v2_consensus/`; claim lists `claims/screen1_consensus/`, `claims/screen3_consensus/`), each set
  coded by two annotators and adjudicated;
- the full-text extractions of plan OE: 281 claims and one dissertation record (282 rows of
  `forms/original_estimates_v1_release/extractions_final.csv`: the claim identifier of the kit and items E1-E15 as
  defined in `scripts/audit/oe_guide.md`; the kit workbooks give each claim as recorded and the PubMed identifier of its
  paper, and `results/posthoc/OE/oe_claims.csv` maps the kit identifiers to the claim identifiers of
  `claims/ensemble_v1/`);
- the per-test consensus of the audits, with the items of the rating guide (`scripts/audit/build_mapping_audit_kit.py`):
  plan MA, the 281 paired tests of the ensemble (`forms/audit_release/mapping_audit_consensus.csv`: claim identifier of
  `claims/ensemble_v1/`, PMID, Q8 and Q9 as adjudicated with the round in which the consensus was reached, and Q1-Q7
  where both raters gave the same answer, left empty where they differed, since only Q8 and Q9 were adjudicated; beside
  them, the columns "(as used in Supplementary Table 2)" give Q1-Q7 by the rule of Supplementary Table 2 and plan NR-1a
  (`consensus_items` in `scripts/posthoc/nr1_fidelity.py`): the less faithful of the two answers, in the orders no <
  yes, different < close < same, reversed < not_stated < agrees and different < broader < respected < no_limit, with
  `(blank)` where a rater left the item blank after Q1 = no; the column "Q10 reasons (as used in Supplementary Table 2)"
  lists the reason codes for a looser test named by either annotator; their counts reproduce Supplementary Table 2), with
  the cohorts that the full text of each of its 195 papers shows the paper used (`source_cohort_consensus.csv`: `none`
  for no cohort of the study, empty where the full text did not settle it; `how`: agreed, resolved jointly, or
  undetermined by both raters); plan OA, 150 tests compiled under the single-model annotations of Claude Opus 5.5,
  Qwen3.8, Gemma 4 and Qwen4 (`single_model_audit_consensus.csv`: PMID, the claim identifiers of each annotation that compiled the test, the
  number of such annotations and the sampling stratum, the test key, and Q1 and Q9 as agreed by both raters or
  adjudicated);
- the external rating (plan XR, 80 of the audited tests, one rater outside the author group) as aggregate results
  (`results/posthoc/XR/`).

The full texts are not redistributed: the source papers (journal articles and one doctoral dissertation) are reached
through the PubMed and PMC links of the kit.

## Additional analyses by research question

The analyses below followed the initial confirmation results. Supplementary Note 4 links the scientific
questions to individual analyses. The dated plans, amendments and run records in `provenance/` document
when each analysis was specified and what information was available at the time.

- Source cohorts, claim lines, the six replications and a stricter threshold (plan RC), on existing results.
  `scripts/posthoc/rc1_cleaned_power.py`: the implied size r* with power
  simulated again for the 19 claims whose tests used a cohort that the source paper had used (`results/posthoc/RC/rc1.txt`,
  `rc1.json`; the new power records in `rc1_power.jsonl`). `scripts/posthoc/rc2_claim_level.py`: claim-level precision
  and recall of each annotation against both human references (`rc2.txt`, `rc2.json`).
  HR2 and RC retain their original data keys for compatibility with the scripts. In those keys,
  “prespecified” refers to the selection rule for the single-model analysis.
  `scripts/posthoc/rc3_discoveries_q05.py`: the six replicated modifications by cohort with leave-one-cohort-out
  e-values, and e-BH at q = 0.05 (`rc3.txt`, `rc3.json`). The fourth check reports an existing calibration.
- Estimates reported in the source papers (plan OE). Kit `scripts/audit/build_original_estimates_kit.py` (guide
  `scripts/audit/oe_guide.md`); completeness check `scripts/audit/check_oe_sheet.py`; adjudication pack
  `scripts/audit/build_oe_adjudication.py` and the check of its return `scripts/audit/check_oe_adjudication.py`;
  analysis `scripts/posthoc/oe_analyze.py` (`results/posthoc/OE/oe.txt`, `oe.json`, `oe_claims.csv`, after amendment
  OE-A3; the first run, before OE-A3, is kept as `oe_run1.txt`, `oe_run1.json` and `oe_claims_run1.csv`). The script
  reads the returned workbooks and the kit keys, which are not released; the adjudicated values that it analyzes are
  those of `forms/original_estimates_v1_release/extractions_final.csv`. Amendment OE-A4 repeats the comparison with the
  source papers without six claims flagged by a re-read of the sources, with no extraction changed
  (`scripts/posthoc/oe_a4.py`; `results/posthoc/OE/oe_a4.txt`, `oe_a4.json`; log
  `provenance/posthoc_OE_original_estimates_20261212_AMENDMENTS.txt.log`); it reads `results/posthoc/OE/oe_claims.csv` and
  runs from the released files.
- Testable claims that the prescreen left out (plan SN). `scripts/build_corpus_negatives.py` renders the
  prescreen-negative abstracts (`lit/corpus_S1N.jsonl`, not included; PMIDs and indices in `lit/corpus_S1N_pmids.tsv`).
  Phase 1: kit `scripts/make_screen_check_kit.py`, sheet conversion `scripts/human_ingest_v2.py`, adjudication pack
  `scripts/build_adjudication_sn.py`, consensus `scripts/build_consensus.py` (`forms/screen_check_v1_consensus/`,
  `claims/screen1_consensus/`). Phase 2: `scripts/annotate_local.py --input corpus_S1N` (`scripts/annot_worker.sbatch`),
  repair pass `scripts/repair_consistency_sn.py` (`scripts/repair_worker_sn.sbatch`) and the strict compiler
  (`scripts/compile_corpus.py --corpus lit/corpus_S1N.jsonl`; `claims/full_q38_neg_v1.1_r2/`), then the frozen pipeline
  (`scripts/run_confirm.py`, `scripts/run_power_A1.py`, `scripts/analyze_main_A1.py`; `confirm/confirm_q38neg_r2/`).
  Phase 3: kit `scripts/make_screen_check_kit_v2.py`, adjudication pack `scripts/build_adjudication_sn3.py`, consensus
  (`forms/screen_check_v2_consensus/`, `claims/screen3_consensus/`). Analysis `scripts/posthoc/sn_analyze.py`
  (`results/posthoc/SN/sn.txt`, `sn.json`).
- Power of single claims, source sample sizes and distinct group tests (plan RV13), four checks on existing
  claim-level results: power at the confirmation threshold, the sample sizes of the source papers and of the tests,
  transport direct tests counted once per distinct test, and the diagnosis coding of U.S. POINTER.
  `scripts/posthoc/rv13_checks.py` (`results/posthoc/RV13/rv13.txt`, `rv13.json`; plan and run log
  `provenance/posthoc_RV13_review_checks_20261213.txt` and `.txt.log`).
- Verdicts by detection in the named group and by power (plan RS), descriptive tabulations of the sealed claim-level
  results: `scripts/posthoc/rs_tabulate.py` (`results/posthoc/RS/rs.txt`, `rs.json`, read by Figs. 2b and 3a; plan and
  run log `provenance/posthoc_RS_story_tabulations_20261213.txt` and `.txt.log`), with amendment RS-A1 on what the
  residual verdict 'inconclusive' covers (`scripts/posthoc/rs_a1.py`; `results/posthoc/RS/rs_a1.txt`, `rs_a1.json`),
  amendment RS-A2 on the tests that replicate under the six single-model annotations (`scripts/posthoc/rs_a2.py`;
  `results/posthoc/RS/rs_a2.txt`, `rs_a2.json`) and amendment RS-A3 on how the decisions on a test agree across the
  annotations that compiled it (`scripts/posthoc/rs_a3.py`; `results/posthoc/RS/rs_a3.txt`, `rs_a3.json`), all in
  `provenance/posthoc_RS_story_tabulations_20261213_AMENDMENTS.txt`. In this copy the script reads the audit
  judgment of each claim from `forms/audit_release/mapping_audit_consensus.csv` (the study's script reads the same values
  through the audit key, which is not released); like the other claim-level analyses it also needs the claim-level
  confirmation outputs, which are available on request (see below).
- Paired magnitudes of the estimates and verdicts by modifier family (plan MG), descriptive tabulations of the sealed
  claim-level results: `scripts/posthoc/mg_tabulate.py` (`results/posthoc/MG/mg.txt`, `mg.json`, read by Figs. 3b and
  4a; plan and run log `provenance/posthoc_MG_magnitude_families_20261214.txt` and `.txt.log`), with amendment MG-A1 on
  named-group detections and verdicts by audit category and on why a modification is inconclusive
  (`scripts/posthoc/mg_a1.py`; `results/posthoc/MG/mg_a1.txt`, `mg_a1.json`) and amendment MG-A2 on the named-group
  split after the source cohorts found in the full texts are removed (`scripts/posthoc/mg_a2.py`;
  `results/posthoc/MG/mg_a2.txt`, `mg_a2.json`) and amendment MG-A3 on the verdicts by modifier family under the
  population rules of plan NR-1b (`scripts/posthoc/mg_a3.py`; `results/posthoc/MG/mg_a3.txt`, `mg_a3.json`) and
  amendment MG-A4 on the audit's own reason codes for the tests behind the verdicts by family (`scripts/posthoc/mg_a4.py`;
  `results/posthoc/MG/mg_a4.txt`, `mg_a4.json`), all in
  `provenance/posthoc_MG_magnitude_families_20261214_AMENDMENTS.txt`. As for plan RS, these copies of the scripts read
  the audit judgment of each claim from `forms/audit_release/mapping_audit_consensus.csv` (and `mg_a2.py` the cohorts of
  the source check from `forms/audit_release/source_cohort_consensus.csv`), and the scripts need the
  claim-level confirmation outputs. The numbers that the released files determine (the claims of Fig. 3b in
  `paper/figures/figdata_claims.json`, the verdicts and the claim lists) can be checked without them.
- Opposite claimed directions for one contrast (plan MP), on the sealed claim-level results and power curves of the
  ensemble annotation: `scripts/posthoc/mp_mirrored.py` (`results/posthoc/MP/mp.txt`, `mp.json`; plan and run log
  `provenance/posthoc_MP_mirrored_claims_20261214.txt` and `.txt.log`). The script needs the claim-level confirmation
  outputs and power curves, which are available on request; the counts of tests claimed in both directions can be
  checked from `paper/figures/figdata_claims.json` and the claim list.

## What is not here

- **Cohort data.** Participant-level data are held under the data use agreement of each cohort (ADNI, ADNI-DoD,
  A4/LEARN, AIBL, HABS, HABS-HD, MCSA, OASIS-3, U.S. POINTER, SCAN) and cannot be redistributed. The harmonization
  code in `engine/fig3/scripts/harmonise/` rebuilds the analysis tables from each cohort's own release.
- **Complete abstracts.** The corpus and the prescreen-negative set are indexed by PMID. Claim records
  include the relevant sentences. Full abstracts can be retrieved from PubMed.
- **Full texts** of the source papers used by plan OE (see above).
- **Raw model outputs** for each abstract, the per-chunk estimates of the sealed runs (apart from those of the six
  replicated modifications of the ensemble, listed by plan RC in `results/posthoc/RC/rc3.txt`) and the simulation banks.
  Their hashes are in `confirm/*_RUN_RECORD_*.txt` and `provenance/`; they are available on request.
- The claim-level confirmation outputs (`claims_results.jsonl`, `power.jsonl`, `f4.json`) from which
  `paper/figures/figdata.py` rebuilds the figure numbers; the figures themselves are drawn from `figdata.json` and
  `figdata_claims.json`, which are included. Available on request.
- **Individual human ratings.** The coding, rating and extraction sheets of each person and each person's own answers,
  the signed statements and the kit keys (see above).

## Checking the frozen record

Paths in the records are written relative to the parent of this folder, as `main/...`.

The SHA-256 values in the records (`provenance/*.sha256`, the hash lists inside the prespecification, the addenda and
the plans) and in Supplementary Table 4 are those of the files as written and run. For this release, local file paths,
API endpoint addresses, a cloud project number, host names of the compute cluster and internal notes were removed from
the copies in this repository; the full names and affiliations of the people who coded, rated, extracted or adjudicated
were replaced by their initials or by "the external rater" (among the plans and their records:
`provenance/posthoc_HR2_second_reference_20261211.txt`, `posthoc_OA_test_audit_20261210.txt`,
`posthoc_XR_external_rater_20261211.txt`, `posthoc_OE_original_estimates_20261212_AMENDMENTS.txt`,
`XR_LOG_20261211.txt` and `OE_LOG_20261212.txt`); and the instructions for annotators, raters and extractors that were
written in Chinese, and eight no-claim reasons that coders wrote in Chinese in the consensus sheet of the
literature-search sample, are given in English translation. An edited file therefore no longer matches its recorded
hash. `provenance/release_edits.tsv` lists every edited file with
both values (as written and as released); the unedited files are available to editors on request. All other files are
unchanged copies of the study's files, except the PMID lists and corpus hashes in `lit/`,
`forms/original_estimates_v1_release/extractions_final.csv` and the audit consensus tables in `forms/audit_release/`,
which were written for this release from the study's files.

Plans and scripts written before the Supplementary Tables and Notes received their final numbers, which follow the
order of first citation in the paper, use the earlier numbers. Where such a plan or script docstring names one, read it
as follows (plan number, then number in the paper): Supplementary Table 2 is Table 12 (decomposition of the transport
gap); Table 3 is Table 11 (exposure matching against a permutation null); Table 5 is Table 7 (implied size under each
annotation and sensitivity analysis); Table 7 is Table 5 (paired contrast under alternative units, thresholds and claim
sets); Table 4 keeps its number (prespecification, addenda and plans); Supplementary Note 3 is Note 4 (plans and
decision rules) and Note 5 is Note 3 (annotation, compilation and development details). The plans written on
2026-12-11 and later (NF, XR, HR2, RC, OE, SN, RV13, RS, MG and MP) use the final numbering of the Supplementary Tables and
Notes; Supplementary Table 14 (agreement with the two human references) is new. Figure numbers in plans, logs and script
docstrings are those current when they were written. On 2026-12-13 the figures were renumbered: Fig. 2b-e became
Supplementary Fig. 1 and Fig. 2f became Fig. 2c; Supplementary Fig. 1 became Supplementary Fig. 2, Supplementary Fig. 2
became Supplementary Fig. 4, and Fig. 5 (main effects by race and ethnicity) became Supplementary Fig. 3; Fig. 3f and
Fig. 3g were swapped, so the panel of the model annotations named Fig. 3f in earlier records is Fig. 3g. On 2026-12-14
Fig. 4 gained a panel a (paired magnitudes and verdicts by modifier family, plan MG), so the claim types tested most often,
named Fig. 4 in earlier records, are Fig. 4b; its Source Data sheets are `a` and `b` (formerly one sheet, `tests`). In
Fig. 3 the scatter of the paired estimates is now panel b and the curve of the implied size panel c (earlier records,
including the hashed plan MG, call the scatter Fig. 3c and the curve Fig. 3b); the Fig. 3 Source Data sheets are `b`,
`b_magnitude` and `b_direction` for the scatter and `c` and `c_direct` for the curve. Later on 2026-12-14 Fig. 3 gained
the comparison with the source papers as panel c, the curve of the implied size became panel d and the evidence panel
panel e (records written between 2026-12-14 09:30 and 11:30 call the curve Fig. 3c and the evidence panel Fig. 3d; older
ones call the curve Fig. 3b and the scatter Fig. 3c); the panel by modifier family (formerly Fig. 3e) is now text in
Supplementary Note 4. On the evening of 2026-12-14 the lower block of Fig. 3 was relettered row by row: records written
before then call the prespecified sensitivity analyses Fig. 3f and the evidence panel Fig. 3e; they are now Fig. 3e and
Fig. 3f. The Fig. 3 Source Data sheets are `a_robustness`, `a`, `a_no_modification`, `b`, `b_magnitude`, `b_direction`,
`c`, `d`, `d_direct`, `e` (sensitivity analyses; formerly sheet `f`), `f` (evidence in the abstract; formerly sheet `e`)
and `g`.

The 2026-12-17 revision adds the development sample size to Fig. 1a and Fig. 2d. The following table maps the
previous panels to the current figures and [source data](paper/figures/source_data/).

| Previous panel | Current panel | Source workbook and sheets |
| --- | --- | --- |
| Supplementary Fig. 1a | Fig. 2c | [Fig2.xlsx](paper/figures/source_data/Fig2.xlsx), `c` |
| Fig. 2c | Fig. 2d | [Fig2.xlsx](paper/figures/source_data/Fig2.xlsx), `d` |
| Supplementary Fig. 2a and b | Fig. 2e | [Fig2.xlsx](paper/figures/source_data/Fig2.xlsx), `e` |
| Supplementary Fig. 1b–d | Supplementary Fig. 1a–c | [SuppFig1.xlsx](paper/figures/source_data/SuppFig1.xlsx), `a`–`c` |
| Supplementary Fig. 3 | Supplementary Fig. 2 | [SuppFig2.xlsx](paper/figures/source_data/SuppFig2.xlsx), all sheets |
| Supplementary Fig. 4 | Supplementary Fig. 3 | [SuppFig3.xlsx](paper/figures/source_data/SuppFig3.xlsx), all sheets |

Four plans carry their results appended after the run (SC, PN, PC and the validation plan). For plan SC, the hash recorded before the run
(`provenance/posthoc_SC_source_cohort_20261123.sha256` and Supplementary Table 4) is that of the text above its RESULT
line, and `release_edits.tsv` gives the hash of the whole file; for the other three, Supplementary Table 4 gives the
hash of the file with its results. Plan NR keeps one dated record per part (`provenance/posthoc_NR_record_20261207_*.txt`),
each with the code hashes written before its run and the results appended after it; Supplementary Table 4 gives the
hash of each record as it stands.

```bash
grep prespecified_P4_main.txt provenance/release_edits.tsv   # the as-written hash begins with 76b91d50
cat provenance/prespecified_P4_main.sha256
```

The original plan lists the files used for its integrity check. `scripts/freeze_p4.py` verifies them against the hashes as written, and
`scripts/run_confirm.py` refuses to run unless they verify, so with the released copies the check stops at the first
edited file.

## Running

Python 3.12 with numpy, pandas, scipy, statsmodels and matplotlib, and openpyxl for the kit, audit scripts and figure workbooks. Scripts
are run with `python -B`.

The scripts address files relative to the parent of this repository, as in the records (`main/...`, `pilot/...`).
Clone into a folder named `main` and run the layout script once:

```bash
git clone https://github.com/liu-xiaofeng/ad-effect-modifier-audit.git main
cd main
bash setup_layout.sh
```

`pilot/` holds the pilot-stage files that the compiler imports (source-cohort aliases and cohort availability counts).
File locations outside the repository (cohort releases, model weights, Python environments) are written as
placeholders beginning with `/path/to/`. `shared/paths.py` maps them to your copies through the environment variable
`ADAGENT_PATH_MAP`, a JSON file of prefix pairs such as `{"/path/to/ADdatasets": "/data/ADdatasets"}`; it is needed
only to rebuild the cohort tables. The Slurm scripts are submitted from the repository root and take the account as
`<account>`.

The annotation clients read their settings from the environment. The client for the initial Opus-labelled run
(`scripts/annotate_claude_relay.py`) reads `RELAY_BASE_URL` and `RELAY_TOKEN` from the environment or from a key file
(lines `NAME=value`) named by `ADAGENT_KEY_FILE`. The Gemini 4 Carbon client (`scripts/annotate_api_nf.py --backend
gemini`) reads `GEMINI_API_KEY` in the same way and the Google Cloud project from `GOOGLE_CLOUD_PROJECT`. The GPT 6.2
Sol client (`scripts/annotate_codex_nf.py`) runs the Codex command-line client: `CODEX_BIN` names its binary (otherwise
the copy in the editor extensions folder `CODEX_EXTENSIONS_DIR` is used), and `CODEX_HOME` the folder of its session
records (default `~/.codex`).

```bash
python -B scripts/compile_corpus.py --help      # claim lists from annotations
python -B scripts/run_confirm.py --help         # tests, e-values, e-BH, power, transport
python -B scripts/analyze_main_A1.py --help     # implied size r*, verdicts, sensitivity analyses
python -B paper/figures/make_fig2.py            # Fig. 2 and source_data/Fig2.xlsx
```

Each plotting script writes the figure to `paper/figures/` and its workbook to `paper/figures/source_data/`.
The scripts read the two JSON files in `paper/figures/` and aggregate results in `results/`. In Fig. 1a the public
script uses the marker shapes from Fig. 1e because the third-party model logos are omitted from this release.

Only aggregates are stored in this repository: counts, rates, estimates pooled over cohorts or within a cohort, and their
intervals.

License: MIT (see LICENSE).
