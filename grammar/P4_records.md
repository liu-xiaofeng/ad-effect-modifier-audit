# P4 typed record and execution layer (WP5 design note, 2026-11-20)

Code: `main/engine/p4_core.py`. It wraps the engine snapshot and does not edit it. Tables it uses:
- `main/grammar/concept_columns_P4.json`: concept → columns;
- `main/grammar/polarity_P4.json`: system-owned outcome polarity.

Items marked **[decide]** need the main session's decision before the prespecification is frozen. The code
implements the proposal and exposes each one as a parameter.

## 1. From annotation to record (deterministic, no second model step)

A guideline-v1 claim compiles to a record in four steps. Every step is a fixed rule.

1. **Form → reading family.**
   - `M-sub` and `M-cont` → **R2** (primary), **R1** (secondary, `M-sub` only) and **ME** (paired main effect).
   - `M-null` → **EQ** (equivalence) and ME.
   - `S-only` → R1 and ME, outside the R2 family.
   - `U-*` → untestable, reason recorded.
2. **Concept → columns** (`concept_columns_P4.json`). Each X / Y concept has a default column list. Text rules,
   applied to `exposure_text` / `outcome_text` only, can narrow it:
   - regional SUVR when the text names one dictionary ROI of that tracer family;
   - MMSE / CDR-SB / ADAS when the text names the instrument;
   - `amyloid_positive` group when the text says positivity or status.

   Several columns are alternative readings. As in the snapshot, the claim e-value is the minimum over readings.
   Concepts with no column yet carry `"hook": "WP4"`. They compile as untestable `no_column` until WP4 adds the
   column and its polarity entry.
3. **Direction → sign (system-owned polarity).** The annotation gives a clinical direction only:
   - `harmful`: more X goes with a worse Y. Coefficient sign of z(X) on Y-as-coded = +1 when the polarity table says
     Y's worse direction is "higher", else −1.
   - `protective`: the opposite sign.
   - `worse in <group>`: X is the group indicator. The sign is +1 × polarity when the named group is the indicator's
     "inside" level, flipped otherwise.
   - `unclear`: falls back to the guideline's standard pathological directions, written into a frozen
     `DEFAULT_DIRECTION` table (amyloid, tau, ε4, age: harmful; FDG, hippocampal / brain volume: protective).
     Otherwise the claim is untestable (`no_direction`). `direction_source` records which rule applied.
   - Outcomes without a polarity entry are untestable (`no_polarity`).
4. **Modifier → modifier spec.**
   - Binary: `sex` → female; `apoe4` → ε4 carrier; `amyloid` subgroups → snapshot `amyloid_positive` (per-tracer
     cut-offs); `age` with a stated cut → `age_at_least(value)`.
   - Continuous: `age` without a cut; `education_reserve` → years of education; `amyloid` continuous → cortical
     composite SUVR.
   - Levels: `clinical_stage` → levels of `diagnosis`; `race_ethnicity` → levels of the WP4 column (hook).
   - `side` = +1 when the claim's stronger group is the inside group, or "higher M"; −1 otherwise.
     It is parsed from `stronger_in` with fixed keyword lists. If parsing fails, the claim is untestable
     (`modifier_unparsed`).
   - **Multi-level M [decide].** If `stronger_in` names levels A and `modifier_text` names other levels B, the test
     restricts to A ∪ B with M = 1 for A: "stronger in dementia than in MCI" restricts to {MCI, Dementia}. If only
     A is named, the test is A against all other levels present: "only in MCI" in a CN / MCI / dementia sample
     gives MCI against {CN, Dementia}. "Impaired / patients" = {MCI, Dementia}.

## 2. Readings and models

All readings share these conventions:
- Each reading runs within cohort × tracer chunks (snapshot `exec_core.chunk`, with the modifier's column added
  to the family detection).
- Eligibility follows the snapshot rule: complete-case n ≥ 30; X, Y and M vary; ≥ 10 per class of a binary
  outcome; ≥ 10 inside and outside a binary or levels modifier.
- OLS (logistic for a binary outcome; diagnosis ordered 0 / 1 / 2), predictors z-scored on the analysis sample,
  one-sided p in the claimed direction.

The readings:
- **R2 (primary).** y ~ z(X) + M + z(X)·M, where M is 0 / 1, or z(M) for a continuous M. Test of the product
  term with h1 = sign(X→Y) × side. For a 0 / 1 M this is identical to the frozen `modification` test of the snapshot; a unit
  test checks the p-values are equal.
- **R1 (secondary, `M-sub` and `S-only`).** y ~ z(X) within the named group, in the claimed direction. The
  complement R1-out is run only in the gate simulation (Fig 2 mechanism).
- **ME (paired main effect, Fig 3).** y ~ z(X) on **the same analysis sample as R2** (same people, including the
  level restriction), with the same adjustment and the same direction. Using the same sample is what makes the
  R2 versus ME comparison paired.
- **Scale reading [decide].**
  - For outcomes that are positive by definition (SUVR, volumes, hippocampus / ICV ratio; fixed by column name,
    not by data), each reading is also run on log Y. The claim e-value is the minimum over raw and log (snapshot
    min-over-readings).
  - Proposal: apply it to R2 and to ME alike, so that the pairing stays symmetric. The pilot measured the reason:
    log-scale main effects tested on the raw scale gave R2 size 0.12–0.13.
- **Adjustment [decide].** Proposal: none, following the snapshot convention (an `association` record is unadjusted
  unless the claim names an adjustment, and guideline v1 does not code adjustments). Sensitivity analysis: age +
  sex, with a term dropped when it is X or M. HC3 variance is a second sensitivity analysis (`cov="HC3"`).
- **e-values.** As the snapshot:
  - chunk e = mixture-LR(p, n) on the frozen d grid;
  - reading e = product over eligible non-source chunks;
  - claim e = minimum over its readings (column options × scale);
  - e-BH at q = 0.10, run separately within each family (R2, ME, R1).

## 3. M-null claims: equivalence [decide]

Proposal: **pooled TOST**, reported **outside e-BH** and gated.
- Per chunk, the interaction coefficient b is estimated on standardised Y: OLS of z(Y), so b is the difference in
  SD-per-SD slope between groups, or per SD of M. A binary Y uses log-OR.
- b is pooled across the claim's eligible non-source chunks by fixed-effect inverse variance.
- TOST at margin δ: p_eq = max(Φ̄((b̂ + δ)/SE), Φ̄((δ − b̂)/SE)). Proposed δ = 0.15 SD (binary: log 1.5).
- Verdicts:
  - "no modification supported" when p_eq < 0.05 (90% CI within ±δ);
  - "modification found" when the two-sided 95% CI excludes 0;
  - "inconclusive" otherwise.
- Why: an equivalence claim's null is a union, so the product of chunk e-values does not apply. Taking the minimum
  over chunks would let the smallest chunk decide. Pooling answers the claim as written ("does not differ") at the
  precision the data allow. Keeping M-null claims outside e-BH stops them from diluting the R2 family.
- Alternative kept in code: e_eq = mixture-LR calibration of the pooled p_eq. It is valid because p_eq is a valid
  p-value and the calibrator integrates to 1, so these claims could enter an e-BH family of their own.
- Gate: the rate of "no modification supported" when the true b = ±δ must be ≤ 0.07 (nominal 0.05; 400 draws).

## 4. Gates on D (planted truth; `main/scripts/p4_gates.py`, prespecified before running)

Real X, M and chunks; only Y is simulated.

| Gate | Requirement |
|---|---|
| G1 R2 size (worlds W0 and W0h, 10 templates incl. continuous M and 3-level stage) | pooled rejection in [0.05, 0.15] at α = 0.10, and claim-level e ≥ 10 rate ≤ 0.10 |
| G2 scale | with the scale reading, W2 (k = 1) R2 rate ≤ 0.15 |
| G3 R1 pattern | descriptive (Fig 2 number) |
| G4 power | descriptive (Fig 3 benchmark) |
| G5 equivalence size | ≤ 0.07 at ±δ |

## 5. Decisions applied (2026-11-21, `main/provenance/decisions_design_20261121.txt`)

- **D1 variance.** HC3 is the default variance for every OLS reading (`CONFIG["cov"]`), with a normal reference
  distribution as in statsmodels. Model-based variance is the sensitivity analysis. Logistic readings keep the
  model-based MLE variance.
- **D5 / D6 verdicts.** `verdicts()` compares two inputs:
  - the e-BH discoveries from `ebh_flags()`;
  - the pooled standardised effect from `evaluate()`. Every option's fixed-effect pooled 90% CI comes from the
    `std_spec` companion run on the same rows: coefficient of z(X) × M, or of z(X), on z(Y). For a binary Y it is
    the log-OR.

  The verdicts:

  | Reading | Verdict | Rule |
  |---|---|---|
  | R2 / ME | replicated | discovered |
  | R2 / ME | bounded small | not discovered, and every option's CI is within ±0.15 (log 1.5) |
  | R2 / ME | inconclusive | otherwise |
  | M-null | modification found | R2pm discovered |
  | M-null | no modification supported | every EQ option's CI is within the bounds |
  | M-null | inconclusive | otherwise |

  Notes:
  - R2pm is the either-direction interaction. Its e-value is (e₊ + e₋)/2, each the minimum over options.
  - Discovery takes precedence over boundedness. A discovered effect whose CI also lies within the bounds is flagged
    `*_also_bounded`.
- **D7 expected power.** See `scripts/expected_power.py`: planted truth in the claim's own non-source chunks, with sizes
  on the standardised (z(Y)) scale. The ME world is intercept-only, so that a path through M cannot leak a marginal
  X–Y slope. The approximation for the e-BH depth is t = m / (q R).
- **D8 G5.** 2,000 draws per sign per cell. The gate passes if the mean over cells is ≤ 0.06 and every cell is ≤ 0.08.
- **Concept map (WP5, 2026-11-21).** The race levels follow WP4's coding (NH_White / NH_Black / Hispanic / Asian /
  Other). `cog_domain`, `cog_domain_change` and `mri_wmh` are mapped to WP4's p4ext columns, which are higher = better
  for the cognitive scores, with polarity entries added. WP4 may extend these entries but should not overwrite them.

## 6. Record amendment 1 (2026-11-21, before the run of record)

- **FDG change.** "change / decline / longitudinal / slope / over time / annual / trajectory" in the FDG text maps to
  `fdg_metaroi_suvr_slope_per_year`. "Rate" is excluded, so "cerebral metabolic rate" stays cross-sectional.
- **D14.** A4's `executive_score` (Digit Symbol) is never used for executive function: `cohort_column_exclusions`
  makes its chunks ineligible, enforced in `chunk()`. "Processing speed / digit symbol" text is no longer mapped to
  executive function, so such claims are untestable (`no_column`).
- **D13.** Each concept has an `instrument_equivalent` tag, overridden by tags on individual columns.
  `claim_instrument_equivalent(rec)` is true only when every column and group the claim uses is equivalent.
- **D16.** An outcome without a polarity entry (BMI, sleep hours) compiles only when `outcome_text` gives the raw
  direction in words: "higher BMI", "shorter sleep". With a group-valued X, the group named in `xy_direction` is
  read as the group with that Y.
- **D2, extended.** The suffix `_icv_ratio` and `thickness_ad_signature_mm` are positive by definition, so they get
  the log-scale reading.
