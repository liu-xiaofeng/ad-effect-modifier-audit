"""MCSA (Mayo Clinic Study of Aging) label adapter.

Single source: studydata/MCSA/MCSA_Data_12Jul2026.csv (one row per clinical visit; dictionary
MCSA_Data_Dictionary_12Jul2026.csv), linked by MCSA_ID (manifest subject_id = MCSA_ID, same 'MCSA_nnnnn' form).
Time axis: MCSA de-identifies dates by setting every person's baseline VisitDate to 1950-01-01 and counting forward;
ImagingDate is on the same axis, and every manifest PIB study_date of the D people equals an ImagingDate of the same
person exactly, so VisitDate is used unchanged as the visit date.
"""
import numpy as np
import pandas as pd

import common as cm

COHORT = "MCSA"
SRC = cm.STUDY / "MCSA/MCSA_Data_12Jul2026.csv"
NOTES = [
    "source: MCSA_Data_12Jul2026.csv (MCSA_ID = manifest subject_id); date = VisitDate (de-identified axis: baseline "
    "visit 1950-01-01 for every person; ImagingDate on the same axis matches every manifest PIB study_date exactly)",
    "diagnosis: FCOGIMPR 0 CN, 1 MCI, 3 Dementia; code 4 (not in the data dictionary, 7 D-visit rows) and missing -> "
    "NaN; no aetiology field in this release, so Dementia is kept regardless of aetiology",
    "cdr_sb = CDRSUM, cdr_global = CDRGLOB; mmse all-NaN: the file has only MMSEcalc, an MMSE estimated from the "
    "Short Test of Mental Status (crosswalk, excluded by rule) and SHTOTSC (STMS, a different instrument); "
    "adas_cog13 all-NaN (not collected)",
    "sex: Male 1 -> Male, 0 -> Female; education_years = EDUC (MCSA truncates values < 9 to 8); constant within person",
    "apoe4_carrier from Any_E4 (0 No, 1 Yes; added by the main session 2026-11-17); apoe4_count all-NaN: the release has only Any_E4 (carrier yes/no), which cannot give a 0/1/2 count; coding "
    "non-carriers 0 and carriers NaN would make the missingness depend on the value, so the column is left empty",
    "dob: no date of birth is released and the scan-CSV 'Age' is 0 for every MCSA scan, so a pseudo date of birth "
    "on the shifted axis is derived from MCSA's own age definition: dob = baseline VisitDate (1950-01-01) - "
    "calc_age_vis at the baseline visit. calc_age_vis is the baseline age rounded down to an integer plus time since "
    "baseline, so age at the anchor = MCSA age at that date (biased low by 0-1 y, mean ~0.5 y, by MCSA's flooring)",
]


def load(subject_ids):
    cols = ["MCSA_ID", "visit_num", "VisitDate", "FCOGIMPR", "CDRSUM", "CDRGLOB", "Male", "EDUC", "calc_age_vis", "Any_E4"]
    d = pd.read_csv(SRC, usecols=cols, low_memory=False)
    d["subject_id"] = d.MCSA_ID.astype(str).str.strip()
    d = d[d.subject_id.isin(subject_ids)].copy()
    d["date"] = cm.dt(d.VisitDate)
    d = d.dropna(subset=["date"])

    dx = pd.to_numeric(d.FCOGIMPR, errors="coerce").map({0: "CN", 1: "MCI", 3: "Dementia"})
    visits = pd.DataFrame({
        "subject_id": d.subject_id, "date": d.date, "diagnosis": dx, "mmse": np.nan,
        "cdr_sb": pd.to_numeric(d.CDRSUM, errors="coerce").where(lambda s: s.between(0, 18)),
        "cdr_global": pd.to_numeric(d.CDRGLOB, errors="coerce").where(lambda s: s.isin([0, 0.5, 1, 2, 3])),
        "adas_cog13": np.nan})
    visits = visits.dropna(subset=["diagnosis", "cdr_sb", "cdr_global"], how="all")
    visits = visits.drop_duplicates(["subject_id", "date"]).reset_index(drop=True)

    # demographics (time-invariant in the file); pseudo dob from the baseline (earliest) visit's age
    d = d.sort_values(["subject_id", "date"])
    first_nonmiss = lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan  # noqa: E731
    g = d.groupby("subject_id")
    male = pd.to_numeric(g.Male.agg(first_nonmiss), errors="coerce")
    educ = pd.to_numeric(g.EDUC.agg(first_nonmiss), errors="coerce")
    carrier = pd.to_numeric(g.Any_E4.agg(first_nonmiss), errors="coerce")   # 0 = No, 1 = Yes (no conflicts in D)
    bl = d.drop_duplicates("subject_id").set_index("subject_id")
    age0 = pd.to_numeric(bl.calc_age_vis, errors="coerce")
    dob = bl.date - pd.to_timedelta((age0 * 365.25).round(), unit="D")
    demo = pd.DataFrame({"sex": male.map({1: "Male", 0: "Female"}), "education_years": educ,
                         "apoe4_count": np.nan, "apoe4_carrier": carrier, "dob": dob.reindex(male.index)})
    demo = demo.rename_axis("subject_id").reset_index()
    return {"visits": visits, "demo": demo[["subject_id", "sex", "education_years", "apoe4_count", "apoe4_carrier", "dob"]]}
