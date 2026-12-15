#!/usr/bin/env python3
"""P4 WP4: concept x cohort availability for the main study (aggregates only).

Internal cohorts: number of D people with a non-missing harmonised column, from the P4 D tables
(main/engine/fig3/data/D/<cohort>.csv and <cohort>_p4ext.csv). A concept is available in a cohort when at least one
of its columns has >= min_n (100) D people. That is the pilot rule, now applied to built columns instead of raw ones.
External cohorts (OASIS, AIBL; HABS_MK excluded as in the pilot): no E person is read before the P4 freeze (D17).
Base concepts keep the pilot entries (whole-cohort counts already printed by the frozen reference build). Concepts covered by
the WP4 E loaders are marked 'h' (header level; sources in E_NEW). Integrity counts follow the freeze.
Race groups: cohorts with >= 2 groups of >= min_subgroup_n (45) D people.
Writes main/grammar/availability_P4_main.json and main/results/WP4_availability.txt.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
D = MAIN / "engine/fig3/data/D"
sys.path.insert(0, str(MAIN / "engine/fig3/scripts/harmonise"))
import p4ext_labels as pl  # noqa: E402

PILOT = json.load(open(MAIN.parent / "pilot/grammar/availability_P4.json"))
INTERNAL = ["ADNI", "HABS_HD", "SCAN", "MCSA", "A4LEARN", "POINTER", "HABS", "ADNI_DOD"]
EXTERNAL = ["OASIS", "AIBL"]
MIN_N, MIN_SUB = 100, 45

# guideline v1 section 3.2 concept code -> harmonised columns (base table or p4ext table), in order of preference
CONCEPTS = {
    "sex": ["sex"], "age": ["age"], "education_reserve": ["education_years"], "apoe4": ["apoe4_carrier"],
    "race_ethnicity": ["race_ethnicity"],
    "amyloid_pet": ["amyloid_cortical_composite_suvr"], "amyloid_pet_change": ["amyloid_composite_suvr_slope_per_year"],
    "tau_pet": ["tau_temporal_metaroi_suvr"], "tau_pet_change": ["tau_metaroi_suvr_slope_per_year"],
    "fdg_pet": ["fdg_metaroi_suvr", "fdg_metaroi_suvr_slope_per_year"],
    "mri_hippocampus": ["hippocampus_icv_ratio"],
    "mri_structure_other": ["ad_signature_icv_ratio", "cortical_gm_icv_ratio", "lateral_ventricle_icv_ratio",
                            "thickness_ad_signature_mm"],
    "mri_change": ["hippocampus_icv_ratio_slope_per_year"],
    "mri_wmh": ["wmh_tcv_pct", "wmh_volume_cm3"],
    "cog_global": ["cdr_sb", "mmse", "adas_cog13"],
    "cog_global_change": ["cdr_sb_slope_per_year", "mmse_slope_per_year", "adas_cog13_slope_per_year"],
    "cog_domain": ["memory_score", "executive_score"],
    "cog_domain_change": ["memory_score_slope_per_year", "executive_score_slope_per_year"],
    "diagnosis": ["diagnosis"], "progression": ["progressed_to_worse_diagnosis"],
    "vascular_metabolic": ["hypertension", "diabetes", "bmi"],
    "lifestyle_psychosocial": ["smoking_ever", "physical_activity"],
    "neuropsychiatric_sleep": ["depression_score", "npiq_total", "sleep_hours"],
}
# columns present in the pinned D tables but excluded by a design decision (counted as absent here)
EXCLUDED = {("A4LEARN", "executive_score"): "D14 (Digit Symbol = processing speed; the pinned D table, built before D14, still "
                                            "has the column; the grammar must not map it)"}
WP4_CONCEPTS = {"race_ethnicity", "amyloid_pet_change", "tau_pet_change", "mri_structure_other", "mri_change", "mri_wmh",
                "cog_domain", "cog_domain_change", "vascular_metabolic", "lifestyle_psychosocial", "neuropsychiatric_sleep"}
MODIFIER_TO_CONCEPT = {"sex": "sex", "apoe4": "apoe4", "race_ethnicity": "race_ethnicity", "age": "age",
                       "education_reserve": "education_reserve", "amyloid": "amyloid_pet", "clinical_stage": "diagnosis"}
NOT_BUILT = ["plasma_ptau", "plasma_abeta", "plasma_nfl_gfap", "csf_abeta", "csf_tau", "fluid_other", "imaging_other",
             "treatment", "genetic_other", "neuropathology", "other"]
# E cohorts (D17): coverage BY HEADER ONLY. The extension loaders (p4ext_labels.load_oasis / load_aibl) were written from
# file headers and dictionaries; no E person is read before the freeze. 'h' = source columns / images exist.
E_NEW = {
    "OASIS": {"race_ethnicity": "OASIS3_demographics ETHNIC + WHITE / AA / ASIAN / AIAN / NHPI (codes undocumented: post-freeze check)",
              "education_reserve": "education_years = OASIS3_demographics EDUC (ext overlay, D23d; base column missing in OASIS)",
              "apoe4": "apoe4_count / apoe4_carrier from OASIS3_demographics APOE genotype (ext overlay, D23d)",
              "cog_domain": "memory_score = UDSc1 MEMUNITS; executive_score = -(trailb, else tmb)",
              "cog_domain_change": "slopes of the same (repeated UDS visits)",
              "vascular_metabolic": "UDSa5 HYPERTEN / DIABETES; bmi from UDSb1 WEIGHT / HEIGHT",
              "lifestyle_psychosocial": "smoking_ever = UDSa5 TOBAC100 (no physical activity)",
              "neuropsychiatric_sleep": "depression_score = UDSb6 GDS; npiq_total = UDSb5 NPI-Q",
              "mri_wmh": "wmh_volume_cm3 from truenet_oasis3 probability maps (p >= 0.5); no wmh_tcv_pct",
              "mri_structure_other": "label-map volumes (anchor-scan label maps, as internal cohorts)",
              "mri_change": "hippocampus ratio slope from repeated label maps",
              "amyloid_pet_change": "same-tracer PET slopes (manifest scans)", "tau_pet_change": "same-tracer PET slopes"},
    "AIBL": {"cog_domain": "memory_score = neurobat LDELTOTAL (no executive test)",
             "cog_domain_change": "memory slope (repeated neurobat)",
             "lifestyle_psychosocial": "smoking_ever = medhist MH16SMOK",
             "mri_structure_other": "label-map volumes", "mri_change": "hippocampus ratio slope",
             "amyloid_pet_change": "same-tracer PET slopes (manifest scans)"},
}


def main():
    counts, race, notes = {}, {}, {}
    for c in INTERNAL:
        b = pd.read_csv(D / f"{c}.csv", low_memory=False)
        e = pd.read_csv(D / f"{c}_p4ext.csv", low_memory=False)
        assert (b.person_code.values == e.person_code.values).all(), f"{c}: person_code order differs"
        t = pd.concat([b, e.drop(columns="person_code")], axis=1)
        counts[c] = {col: int(t[col].notna().sum()) for col in t.columns
                     if col not in ("person_code", "cohort") and (c, col) not in EXCLUDED}
        rc = t.race_ethnicity.value_counts()
        race[c] = {k: int(v) for k, v in rc.items()}
        notes[c] = {"notes": pl.NOTES[c], "instruments": pl.MEASURE[c], "D_people": int(len(t))}
    concepts = {}
    for k, cols in CONCEPTS.items():
        per = {}
        for c in INTERNAL:
            best = max((counts[c].get(col, 0), col) for col in cols)
            if best[0] >= MIN_N:
                per[c] = {"n": best[0], "column": best[1],
                          "all": {col: counts[c].get(col, 0) for col in cols if counts[c].get(col, 0) > 0}}
        for c in EXTERNAL:
            pv = PILOT["concepts"].get(k, {}).get(c)
            if pv is not None and k not in WP4_CONCEPTS:     # WP4-owned concepts: the E loaders decide, not the pilot
                per[c] = {"n": pv, "column": "pilot (reference build count or header)"}
            if k in E_NEW.get(c, {}):           # WP4 loaders (header level) take precedence over the pilot entry
                per[c] = {"n": "h", "column": E_NEW[c][k]}
        concepts[k] = per
    groups = {c: {g: n for g, n in race[c].items() if n >= MIN_SUB} for c in INTERNAL}
    race_cohorts = {c: g for c, g in groups.items() if len(g) >= 2}
    out = {
        "_doc": __doc__.strip(),
        "min_n": MIN_N, "min_subgroup_n": MIN_SUB, "cohorts": INTERNAL + EXTERNAL,
        "concepts": concepts, "modifier_to_concept": MODIFIER_TO_CONCEPT,
        "race_groups_D": {"eligible": race_cohorts,
                          "_below_rule": {c: {g: (n if n >= 10 else "<10") for g, n in race[c].items()}
                                          for c in INTERNAL if c not in race_cohorts and race[c]}},
        "not_built": NOT_BUILT, "cohort_notes": notes, "source_alias": PILOT["source_alias"],
        "column_instrument_equivalent": pl.COLUMN_INSTRUMENT_EQUIVALENT,
        "excluded_columns": {f"{c}.{col}": why for (c, col), why in EXCLUDED.items()},
        "e_cohort_notes": {c: {"notes": pl.NOTES[c], "instruments": pl.MEASURE[c]} for c in EXTERNAL},
    }
    (MAIN / "grammar").mkdir(exist_ok=True)
    json.dump(out, open(MAIN / "grammar/availability_P4_main.json", "w"), indent=1)
    lines = ["P4 WP4 availability on the D role (people with a non-missing harmonised column; min n 100); E cohorts from "
             "the pilot file or 'h' (headers only)", ""]
    w = max(len(k) for k in CONCEPTS)
    lines.append(f"{'concept':<{w}}  " + "  ".join(f"{c:>8}" for c in INTERNAL + EXTERNAL))
    for k in CONCEPTS:
        row = [str(concepts[k][c]["n"]) if c in concepts[k] else "-" for c in INTERNAL + EXTERNAL]
        lines.append(f"{k:<{w}}  " + "  ".join(f"{x:>8}" for x in row))
    lines += ["", "columns per cohort (D non-missing):"]
    for c in INTERNAL:
        new = {col: n for col, n in counts[c].items() if col in pd.read_csv(D / f"{c}_p4ext.csv", nrows=0).columns}
        if any(k[0] == c for k in EXCLUDED):
            lines.append(f"  {c}: excluded by decision: " + ", ".join(f"{k[1]} ({v.split(' ')[0]})" for k, v in EXCLUDED.items() if k[0] == c))
        lines.append(f"  {c}: " + ", ".join(f"{col} {n}" for col, n in new.items() if n > 0))
    lines += ["", "race / ethnicity groups (D people; cells < 10 suppressed):"]
    for c in INTERNAL:
        if race[c]:
            lines.append(f"  {c}: " + ", ".join(f"{g} {n if n >= 10 else '<10'}" for g, n in race[c].items())
                         + ("   [eligible: >= 2 groups of >= 45]" if c in race_cohorts else ""))
    lines += ["", "concepts not built (no harmonised column): " + ", ".join(NOT_BUILT)]
    (MAIN / "results/WP4_availability.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
