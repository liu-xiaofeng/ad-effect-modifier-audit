"""US POINTER (imaging study) label adapter.

The POINTER imaging release (studydata/POINTER) has imaging metadata and imaging-derived tables only: no diagnosis,
cognitive test, APOE, education or demographic table (checked: POINTER_DATA_DIC_05Nov2026.csv lists only UC Berkeley
FBB / MK6240 / amyloid status, UCD MRI / DTI / ASL, Mayo MRI QC / findings, TBM-SyN, scan lists and scanner tables).
Participants were cognitively unimpaired at trial enrolment by protocol, so the only label is 'CN' at the baseline
imaging visit. Sex comes from the LONI 'Sex' field of the manifest's scan CSVs. Dates are real calendar dates (manifest
study_date equals the PET metadata scan dates), so no shift is needed. PID = manifest subject_id (8 digits).
"""
import numpy as np
import pandas as pd

import common as cm

COHORT = "POINTER"
STUDY = cm.STUDY / "POINTER"
SCAN_CSVS = ["/path/to/ADPETothertracer/AB_FBB/POINTER/POINTER_FBB_processed.csv",
             "/path/to/ADPETothertracer/Tau_MK6240/POINTER/POINTER_MK6240_processed.csv",
             "/path/to/ADdatasets/POINTER/POINTER_processed.csv"]
NOTES = [
    "no diagnosis / cognition / APOE / education tables exist in the POINTER imaging release (data dictionary "
    "checked); mmse, cdr_sb, cdr_global, adas_cog13, education_years, apoe4_count all-NaN",
    "diagnosis: 'CN' at the baseline imaging visit by protocol (US POINTER enrolled cognitively unimpaired adults); "
    "one visit row per person dated at the earliest baseline-coded (visitCode 'blb') imaging date in "
    "MRI_Metadata (d_scan, scanconducted 1), Amyloid_PET_Metadata (d_amypet) and Tau_PET_Metadata (d_taupet) "
    "(conducted 1, not deleted); no later diagnoses (none recorded), so progression is undefined",
    "date axis: real dates; manifest FBB / MK6240 study_date equals the metadata scan date for >= 99% of D scans",
    "sex: LONI 'Sex' (F / M) of the scan CSVs listed as manifest source_csv (POINTER_FBB_processed, "
    "POINTER_MK6240_processed, POINTER_processed); no person has conflicting values",
    "dob: none released -> NaT; age comes from the scan-CSV 'Age' at the anchor scan (some scans carry Age 0 -> the "
    "framework sets age missing for those)",
]


def baseline_dates(subject_ids):
    parts = []
    for name, dcol, okcol in (("MRI_Metadata", "d_scan", "scanconducted"), ("Amyloid_PET_Metadata", "d_amypet", "conducted"),
                              ("Tau_PET_Metadata", "d_taupet", "conducted")):
        d = pd.read_csv(STUDY / f"{name}_05Nov2026.csv", usecols=["pid", "visitCode", "deleted", dcol, okcol],
                        low_memory=False)
        d["subject_id"] = d.pid.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        d = d[d.subject_id.isin(subject_ids) & d.visitCode.eq("blb") & d.deleted.isna() &
              pd.to_numeric(d[okcol], errors="coerce").eq(1)]
        parts.append(pd.DataFrame({"subject_id": d.subject_id, "date": cm.dt(d[dcol])}))
    b = pd.concat(parts).dropna()
    return b.groupby("subject_id").date.min()


def load(subject_ids):
    bl = baseline_dates(subject_ids)
    visits = pd.DataFrame({"subject_id": bl.index, "date": bl.values, "diagnosis": "CN", "mmse": np.nan,
                           "cdr_sb": np.nan, "cdr_global": np.nan, "adas_cog13": np.nan})

    sx = []
    for p in SCAN_CSVS:
        c = pd.read_csv(cm.resolve(p), usecols=["Subject ID", "Sex"], low_memory=False)
        sx.append(pd.DataFrame({"subject_id": c["Subject ID"].astype(str).str.strip(),
                                "sex": c.Sex.map({"F": "Female", "M": "Male"})}))
    sx = pd.concat(sx).dropna()
    sx = sx[sx.subject_id.isin(subject_ids)]
    n_sex = sx.groupby("subject_id").sex.nunique()
    sex = sx.groupby("subject_id").sex.first().where(n_sex == 1)         # conflicting records -> missing
    ids = sorted(set(sex.index) | set(bl.index))
    demo = pd.DataFrame({"subject_id": ids, "sex": sex.reindex(ids).values, "education_years": np.nan,
                         "apoe4_count": np.nan, "dob": pd.NaT})
    return {"visits": visits.reset_index(drop=True), "demo": demo}
