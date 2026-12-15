"""HABS label adapter (Harvard Aging Brain Study, PDR3 release). Manifest subject_id = PDR3 subject_id.

Time axis: the PDR3 release dates (NP_date, PIB_date, TAU_date, FDG_date) are already shifted per person (years
2022-2215), and the manifest study_date is that same shifted date (every D PIB / FTP manifest scan matches a PDR3
(subject_id, PIB_date / TAU_date) row exactly). Label dates are therefore used as they are (identity mapping)."""
import numpy as np
import pandas as pd

import common as cm

COHORT = "HABS"
SRC = cm.DATASETS / "HABS"
NOTES = [
    "sources: HABS_PDR3_ClinicalMeasures.csv (subject_id, NP_date, NP_Diag_HABS_Dx, NP_MMSE_MMSE, NP_CDR_SB, "
    "NP_CDR_CDR), HABS_PDR3_demographics.csv (BiologicalSex, YrsEd, APOE_haplotype)",
    "time axis: PDR3 dates are shifted per person and the manifest study_date is on the same shifted axis (D PIB / FTP "
    "manifest scans match a PDR3 PET-table (subject_id, date) row exactly); NP_date used unchanged as the visit date",
    "diagnosis: NP_Diag_HABS_Dx consensus diagnosis CN / MCI / Dementia used as is (HABS records no presumed "
    "aetiology, so dementia is kept regardless of aetiology); missing stays missing",
    "mmse = NP_MMSE_MMSE; cdr_sb = NP_CDR_SB; cdr_global = NP_CDR_CDR; adas_cog13 not collected in HABS (all-NaN)",
    "demo: sex BiologicalSex F/M -> Female/Male; education_years = YrsEd; apoe4_count = number of '4' digits in "
    "APOE_haplotype (e.g. 34 -> 1; agrees with E4_Status); dob NaT (PDR3 has no date of birth, only NP_Age at the "
    "shifted baseline np_date) -> the framework uses the scan-CSV Age, which equals NP_Age + (scan date - np_date)",
]


def load(subject_ids):
    c = pd.read_csv(SRC / "HABS_PDR3_ClinicalMeasures.csv",
                    usecols=["subject_id", "NP_date", "NP_Diag_HABS_Dx", "NP_MMSE_MMSE", "NP_CDR_SB", "NP_CDR_CDR"])
    c = c[c.subject_id.astype(str).isin(subject_ids)]
    visits = pd.DataFrame({
        "subject_id": c.subject_id.astype(str),
        "date": cm.dt(c.NP_date),
        "diagnosis": c.NP_Diag_HABS_Dx.where(c.NP_Diag_HABS_Dx.isin(["CN", "MCI", "Dementia"])),
        "mmse": pd.to_numeric(c.NP_MMSE_MMSE, errors="coerce"),
        "cdr_sb": pd.to_numeric(c.NP_CDR_SB, errors="coerce"),
        "cdr_global": pd.to_numeric(c.NP_CDR_CDR, errors="coerce"),
        "adas_cog13": np.nan,
    })
    visits = visits.dropna(subset=["date"])
    visits = visits.dropna(subset=["diagnosis", "mmse", "cdr_sb", "cdr_global"], how="all")
    visits = visits.drop_duplicates(["subject_id", "date"]).reset_index(drop=True)

    d = pd.read_csv(SRC / "HABS_PDR3_demographics.csv", usecols=["subject_id", "BiologicalSex", "YrsEd", "APOE_haplotype"])
    d = d[d.subject_id.astype(str).isin(subject_ids)].drop_duplicates("subject_id")
    hap = pd.to_numeric(d.APOE_haplotype, errors="coerce")
    hap_s = hap.astype("Int64").astype(str)
    ok = hap_s.str.fullmatch(r"[234]{2}")
    demo = pd.DataFrame({
        "subject_id": d.subject_id.astype(str),
        "sex": d.BiologicalSex.map({"F": "Female", "M": "Male"}),
        "education_years": pd.to_numeric(d.YrsEd, errors="coerce"),
        "apoe4_count": hap_s.str.count("4").where(ok).astype(float),
        "dob": pd.NaT,
    })
    demo["dob"] = pd.to_datetime(demo.dob)
    return {"visits": visits, "demo": demo.reset_index(drop=True)}
