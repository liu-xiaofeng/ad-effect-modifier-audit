# P4 annotation guideline v1.1 (2026-11-21)

v1.1 replaces the pilot guideline v0 for the full corpus and for the human round. The changes from v0 come from the
pilot and are listed in §7. §8 lists the three clarifications from v1 to v1.1. The same text is given to the model
annotator and to the two human annotators.

Purpose: find the **effect-modifier claims** in each abstract and code each one. An effect-modifier claim says that
the relation between two quantities X and Y **differs, or does not differ, across levels of a third variable M**.

Work only from the abstract text you are given. Do not use outside knowledge about the paper.

## 1. Where to look

Look at sentences that report a finding or a conclusion of this study. Skip background, aims and methods sentences.
The one exception is the `evidence` field (§3.4), which uses the methods sentences.
Refer to sentences by the printed labels: `s4`, or `s4+s5` when one statement runs over two sentences.

**Studies out of scope.** Output one line `{"a": k, "no_claim": "non-human"}` only when the study has **no data
from human participants at all**: animals only, cell lines only, or simulated data only.

These are in scope:
- human autopsy or brain-tissue studies;
- ex-vivo measurements on human samples;
- studies that combine human and animal data. For these, code only the findings in humans.

## 2. What counts as an effect-modifier claim

Record a claim when a sentence states one of these:

1. **Interaction / moderation / effect modification** between M and X on Y
   ("sex moderated the association of amyloid with tau"; "a significant APOE ε4 × amyloid interaction on memory decline").
2. **Difference in strength** of the X–Y relation between groups or along M
   ("the association was stronger in women than in men"; "the effect of tau on cognition weakened with age").
3. **Present in one group, absent or not significant in the other**
   ("higher tau predicted decline in ε4 carriers but not in non-carriers").
4. **Restriction** to a group when the study also contains the other group(s)
   ("only in amyloid-positive participants"; "confined to women").
5. **No modification** ("the association did not differ by sex"; "no interaction with APOE ε4";
   "similar in Black and White participants"; "regardless of amyloid status").
6. **One stratum only**: the relation is reported inside one level of M, the abstract analyses at least two
   levels of M somewhere, and this sentence says nothing about the other level(s). Code these as form `S-only`.

Do NOT record:

- a plain difference in the level of one quantity between groups ("women had higher tau than men",
  "Black participants had lower amyloid burden"). This becomes a claim only when a third variable conditions it
  ("among amyloid-positive participants, women had higher tau than men, with no sex difference among
  amyloid-negative participants": X = sex, Y = tau, M = amyloid);
- a relation reported in the whole sample, or in a study wholly restricted to one population
  ("in this cohort of cognitively unimpaired adults, tau was related to memory"). Such a relation may still fill the
  `main_effect` field of a claim (§3.5);
- joint or combined groups with no statement about how one variable changes the effect of the other
  ("A+T+ participants declined fastest");
- adjustment statements ("after adjusting for age, sex and APOE ε4");
- background knowledge, aims, methods, or interpretation without a stated relation.

**Atomic.** One X, one Y and one M per claim. "In women, amyloid and tau were both related to decline, but not in men"
gives two claims. If the same relation is stated twice (result and conclusion), keep it once, at its most specific
wording. Record at most **5** claims per abstract: conclusions first, then results in order.

**Text.** Near-verbatim. Allowed edits: splitting as above; expanding an abbreviation the abstract defines;
replacing a pronoun by its referent.

## 3. Fields

### 3.1 `modifier` (M)

| Code | Meaning |
|---|---|
| `sex` | sex or gender |
| `apoe4` | APOE ε4 carriage, dose or genotype |
| `race_ethnicity` | racial or ethnic group, ancestry |
| `age` | age or age group |
| `education_reserve` | education, cognitive reserve proxies, occupational attainment, literacy |
| `amyloid` | amyloid status (PET, CSF or plasma defined) or continuous amyloid burden used as the conditioning variable |
| `clinical_stage` | clinical diagnosis or stage used as the conditioning variable: cognitively unimpaired / normal, subjective decline, MCI, dementia, AD dementia; "across the clinical spectrum", "in patients vs controls" |
| `other` | anything else (tau status, vascular risk, ...); name it in `modifier_text` |

Which variable is M? The one the sentence conditions on ("in women", "among ε4 carriers", "depending on amyloid
status", "in MCI but not in CU"). If the sentence is symmetric ("an interaction between amyloid and tau"), take as M
the variable that is in the list above. If both or neither are, take the first named. Set `"symmetric": true` in
these cases.

`modifier_type`: `"subgroups"` when M is used as named groups (women / men; carriers / non-carriers; A+ / A−;
Black / White; age ≥ 75 / < 75; high / low education; CU / MCI / dementia), else `"continuous"`.

### 3.2 `exposure` (X) and `outcome` (Y)

Y is the clinical or later variable. A group variable (sex, APOE, race, diagnosis) is X. Between two biomarkers,
follow the order amyloid → tau → neurodegeneration → cognition. Give the code and the wording (`exposure_text`,
`outcome_text`).

| Code | Meaning |
|---|---|
| `amyloid_pet` | amyloid PET burden, Centiloid, regional amyloid, PET-based amyloid positivity |
| `amyloid_pet_change` | longitudinal change / accumulation rate of amyloid PET |
| `tau_pet` | tau PET (any tracer, region, positivity, PET Braak stage) |
| `tau_pet_change` | longitudinal change / accumulation rate of tau PET |
| `fdg_pet` | FDG PET metabolism (cross-sectional or change) |
| `mri_hippocampus` | hippocampal volume or atrophy, cross-sectional |
| `mri_structure_other` | cortical thickness, other regional / whole-brain / grey-matter volume, cross-sectional |
| `mri_change` | longitudinal atrophy rate, change in volume or thickness |
| `mri_wmh` | white-matter hyperintensities and other small-vessel markers |
| `imaging_other` | functional MRI, diffusion, perfusion, connectivity, other PET targets |
| `plasma_ptau` | plasma or serum phosphorylated tau (any epitope) |
| `plasma_abeta` | plasma amyloid-β measures or ratios |
| `plasma_nfl_gfap` | plasma or serum NfL or GFAP |
| `csf_abeta` | CSF amyloid-β measures or ratios, CSF-defined amyloid status |
| `csf_tau` | CSF p-tau or t-tau and their ratios |
| `fluid_other` | any other fluid marker |
| `cog_global` | global cognition or severity at one time (MMSE, MoCA, CDR-SB, ADAS-Cog, global composite, "cognition" unspecified) |
| `cog_domain` | a domain or a named composite at one time (memory, executive, language, PACC, ...) |
| `cog_global_change` | decline / change / slope of a global measure; "cognitive decline" unspecified |
| `cog_domain_change` | decline / change / slope of a domain or named composite |
| `diagnosis` | clinical diagnosis or stage as a group or outcome (CU, MCI, dementia), cross-sectional |
| `progression` | conversion, incident MCI / dementia, clinical progression, risk or time to it |
| `sex`, `apoe4`, `race_ethnicity`, `age`, `education_reserve` | as in 3.1, when used as X or Y |
| `vascular_metabolic` | hypertension, diabetes, BMI, lipids, vascular risk scores |
| `lifestyle_psychosocial` | physical activity, diet, smoking, alcohol, social factors, stress |
| `neuropsychiatric_sleep` | depression, anxiety, apathy, other neuropsychiatric symptoms, sleep |
| `treatment` | drugs, trials, interventions |
| `genetic_other` | genetic variants or scores other than APOE ε4 |
| `neuropathology` | autopsy measures |
| `other` | anything else; name it |

### 3.3 `form`, `stronger_in` and `xy_direction`

| Code | When |
|---|---|
| `M-sub` | M has named subgroups, and the sentence says in which subgroup the relation is present or stronger (cases 1–4 of §2 with `modifier_type` "subgroups") |
| `M-cont` | M is continuous, and the sentence says how the X–Y relation changes with M (stronger / weaker at higher M) |
| `M-null` | no modification is claimed (case 5) |
| `S-only` | one stratum only (case 6) |
| `U-nodirection` | a modification is claimed, but the abstract does not say which group is stronger |
| `U-form` | the logical form is not a two-variable relation modified by one variable. Give `u_reason`: `three_way` (two modifiers at once), `compound_group` (groups defined by two conditions), `prediction` (a difference between groups in AUC, accuracy, sensitivity, model performance or cut-point validity), `threshold` (group-specific cut-offs or reference ranges), `mediation`, `trajectory` (non-linear shapes, timing, onset age), `other` |
| `U-vague` | X or Y cannot be identified ("biomarkers", "pathology", "risk factors") |

`stronger_in`: the subgroup, or "higher M" / "lower M", in which the relation is present or stronger. Use the stratum
for `S-only`. Use `null` for `M-null`, `U-nodirection`, `U-form` and `U-vague`.

`xy_direction`: the direction of the X–Y relation **where the claim says it is present or stronger** (for `M-null`:
in the whole sample or in both groups). Write it in clinical terms; do not convert it to a sign.
- `"harmful"`: more of X goes with a worse or more pathological Y (more amyloid or tau, less metabolism, less volume,
  more WMH, lower cognition, faster decline, more conversion, a higher-risk diagnosis);
- `"protective"`: more of X goes with a better or less pathological Y;
- for a group-valued X (sex, ε4, race / ethnicity, diagnosis), write `"worse in <group>"`, naming the group with the
  worse or more pathological Y, e.g. `"worse in women"`, `"worse in ε4 carriers"`;
- `"unclear"`: the abstract gives no direction word, no signed statistic and no clinical-direction term.

The order of X and Y does not change the clinical direction. "Lower education was related to more tau" with
X = education gives `"protective"` (more education, less tau).

### 3.4 `evidence`: what the ABSTRACT reports as support (do not guess what the full text did)

| Code | When |
|---|---|
| `interaction_reported` | a results or conclusion sentence reports the interaction, moderation or between-group difference test **for this claim**: an interaction coefficient, its p-value or CI, "a significant interaction", "X × M was significant", "moderated", "modified", a formal test of the difference between group-specific effects |
| `interaction_methods_only` | the abstract mentions interaction / moderation / effect-modification analyses (in the aims or methods, **or by reporting an interaction result for a different claim**), but no interaction result is reported for this claim, and this claim rests on subgroup results or on wording only |
| `subgroup_contrast` | the support is that the relation is present or significant in one subgroup and absent, not significant or smaller in the other, and no interaction or between-group test is mentioned anywhere in the abstract |
| `comparative_unspecified` | a difference in strength is asserted, with no subgroup results and no test mentioned anywhere |
| `null_test` | for `M-null`: an interaction or between-group test that was not significant is reported |
| `null_similar` | for `M-null`: "similar in both groups" / "regardless of", with no test reported |
| `stratum_only` | for `S-only` |

Which forms take which codes:
- `M-sub`, `M-cont` and `U-nodirection` use `interaction_reported`, `interaction_methods_only`, `subgroup_contrast` or
  `comparative_unspecified`;
- `M-null` uses `null_test` or `null_similar`;
- `S-only` uses `stratum_only`;
- `U-form` and `U-vague` use `null`, i.e. no evidence code.

### 3.5 Main effect, effect size and sample size

- `main_effect`: does the abstract also state the relation of the **same X to the same Y in the whole sample** (not
  within a subgroup)?
  - `"present"`: an association is stated (any direction);
  - `"null"`: the abstract says there is no association in the whole sample;
  - `"not_stated"`: neither.
- `main_effect_ref`: the sentence label of that statement, or `null`.
- `effect_reported`: for **this claim's** modification or subgroup results:
  - `"effect"`: the abstract gives an effect size or a test statistic with a CI (β, r, OR, HR, d, η², a CI, a numeric
    difference between slopes);
  - `"p_only"`: it gives only p-values;
  - `"none"`: neither.
- `n_total`: the total number of participants analysed, if the abstract states it (an integer), else `null`.

### 3.6 Other fields

- `cohorts`: the study cohorts or data sources named anywhere in the abstract (ADNI, A4, HABS, HABS-HD, MCSA, AIBL,
  OASIS, BioFINDER, WRAP, NACC, UK Biobank, ...); `[]` when none is named.
- `population`: the study population in a few words ("CU older adults", "MCI", "mixed CU / MCI / dementia").
- `note`: optional, short.

## 4. Output format

Output one JSON object per claim, one per line, in the order of the abstracts. Every abstract gets at least one line.

```
{"a": 17, "no_claim": "<short reason>"}
{"a": 18, "ref": "s9", "claim": "<near-verbatim atomic claim>", "modifier": "sex", "modifier_text": "women vs men",
 "modifier_type": "subgroups", "symmetric": false, "exposure": "amyloid_pet", "exposure_text": "global amyloid burden",
 "outcome": "tau_pet", "outcome_text": "entorhinal tau", "form": "M-sub", "u_reason": null, "stronger_in": "women",
 "xy_direction": "harmful", "evidence": "interaction_reported", "main_effect": "present", "main_effect_ref": "s7",
 "effect_reported": "effect", "n_total": 412, "cohorts": ["ADNI"], "population": "CU older adults", "note": ""}
```

`a` is the abstract index printed with the abstract. Use only the codes listed above.

## 5. Worked examples (invented; not from the corpus)

| Sentence(s) | Coding |
|---|---|
| "Higher entorhinal tau was associated with faster memory decline in women (β = −0.21, p = 0.002) but not in men (p = 0.41)." | modifier `sex`, subgroups; X `tau_pet`; Y `cog_domain_change`; form `M-sub`; stronger_in "women"; xy_direction "harmful"; evidence `subgroup_contrast`; effect_reported "effect" |
| "There was a significant sex × amyloid interaction on tau accumulation (p = 0.01), with steeper amyloid-related accumulation in women." | modifier `sex`; X `amyloid_pet`; Y `tau_pet_change`; form `M-sub`; stronger_in "women"; xy_direction "harmful"; evidence `interaction_reported`; effect_reported "p_only" |
| Methods: "Interactions with APOE ε4 were examined." Results: "Amyloid was related to hippocampal atrophy in ε4 carriers but not in non-carriers." | modifier `apoe4`; X `amyloid_pet`; Y `mri_change`; form `M-sub`; stronger_in "ε4 carriers"; xy_direction "harmful"; evidence `interaction_methods_only` |
| "APOE ε4 status modified the association between plasma p-tau217 and amyloid PET (p-interaction = 0.03)." | modifier `apoe4`; X `plasma_ptau`; Y `amyloid_pet`; form `U-nodirection`; evidence `interaction_reported` |
| "Across the whole sample (n = 610), tau was associated with lower MMSE; this association was stronger in dementia than in MCI." | modifier `clinical_stage`, subgroups; X `tau_pet`; Y `cog_global`; form `M-sub`; stronger_in "dementia"; xy_direction "harmful"; evidence `comparative_unspecified`; main_effect "present"; n_total 610 |
| "The relation of amyloid to cortical thickness did not differ between Hispanic and non-Hispanic White participants." | modifier `race_ethnicity`; X `amyloid_pet`; Y `mri_structure_other`; form `M-null`; xy_direction "unclear"; evidence `null_similar` |
| "The effect of tau on global cognition was attenuated in participants with more years of education." | modifier `education_reserve`, continuous; X `tau_pet`; Y `cog_global`; form `M-cont`; stronger_in "lower M"; xy_direction "harmful"; evidence `comparative_unspecified` |
| "Plasma p-tau217 identified amyloid positivity less accurately in Black than in White participants (AUC 0.81 vs 0.92)." | modifier `race_ethnicity`; X `plasma_ptau`; Y `amyloid_pet`; form `U-form`, u_reason `prediction` |
| "Among amyloid-positive individuals, female ε4 carriers showed the greatest tau burden." | modifier `amyloid`; form `U-form`, u_reason `three_way` |
| "Women had higher tau PET signal than men in temporal regions." | not a claim (level difference only) |
| "In the stratified analysis, amyloid was related to hippocampal volume in ε4 carriers (β = −0.3, p < 0.001)." (nothing said about non-carriers in this sentence) | modifier `apoe4`; X `amyloid_pet`; Y `mri_hippocampus`; form `S-only`; stronger_in "ε4 carriers"; xy_direction "harmful"; evidence `stratum_only` |
| "In transgenic mice, ..." (the whole study) | `{"a": k, "no_claim": "non-human"}` |

## 6. Coding a whole abstract

1. Read the whole abstract once.
2. Note any methods sentence that mentions interaction or moderation analyses (needed for `evidence`).
3. Go through the results and conclusion sentences, and record every claim of §2 (at most 5).
4. For each claim, look for a whole-sample statement of the same X → Y relation (`main_effect`).
5. If there is no claim, output `no_claim` with a short reason.

## 7. Changes from v0 (pilot)

1. New modifier code `clinical_stage`. In the pilot it was the most frequent modifier outside the six families
   (32 of 73 `other`). It was added after the pilot and before the full-corpus freeze.
2. `interaction_test` is split into `interaction_reported` and `interaction_methods_only`. In the pilot, annotators
   coded "an interaction analysis is named in the methods, but no result is given" as an interaction test (21 of 70).
3. `subgroup_contrast` now requires that no interaction test is mentioned **anywhere** in the abstract.
4. Non-human studies are excluded explicitly. The pilot sample contained 2 such studies.
5. New fields `xy_direction`, `main_effect`, `main_effect_ref`, `effect_reported` and `n_total`. These are needed for
   execution (direction), for the paired main-effect design (Fig 3) and for the power benchmark.

## 8. Clarifications from v1 to v1.1 (2026-11-21)

These were written after the v1 run of the local Qwen3.8-27B model on the 300 pilot abstracts. They come from what
that run's validator and log showed, not from the agreement result. They were written before the full corpus or the
human round was coded.

1. §1: the non-human exclusion now applies only when the study has no data from human participants at all. In the v1
   run it was applied to 18 of 300 abstracts, some of them possibly ex-vivo or mixed human/animal studies.
2. §3.4: `interaction_methods_only` also covers abstracts that report an interaction result for a different claim
   while this claim rests on subgroup results. v1 did not cover that case.
3. §3.4: a table now shows which evidence codes go with which form. In v1, U-form and U-vague had no rule; they now
   take `null`.
