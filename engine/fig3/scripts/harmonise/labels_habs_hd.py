"""HABS-HD (Health and Aging Brain Study - Health Disparities) label adapter.

Clinical release tables *_05Nov2026.csv (one row per MED_ID x VISIT_ID; visit timing given only as VISIT_MONTH (Jan..Dec)
+ VISIT_YEAR, real calendar years 2017-2026). Manifest subject_id = MED_ID (4-digit, identical to the processed scan CSV
'Subject ID'); manifest study_date = real PET acquisition date (2019-2024, = processed CSV 'Study Date').
Interface: see common.py. Never prints rows or identifiers.
"""
import numpy as np
import pandas as pd

import common as cm

COHORT = "HABS_HD"
STUDY = cm.STUDY / "HABS_HD"
REL = "05Nov2026"
NOTES = [
    "Linkage: manifest subject_id = HABS-HD MED_ID (4-digit, as in the processed FBB / PI2620 scan CSVs 'Subject ID').",
    "Time axis: clinical tables carry only VISIT_MONTH (Jan..Dec) and VISIT_YEAR (real calendar year, 2017-2026); visit "
    "date := the 15th of that month (resolution +-16 d). Manifest study_date is the real PET date (= processed CSV "
    "'Study Date'), so both are on the calendar axis; no shift.",
    "EXCLUDED marker (framework: blocks fall-through, then missing) for vascular dementia and 9 Undetermined; diagnosis: dx_05Nov2026 CDX_COG (final consensus diagnosis): 0 Cognitively Unimpaired -> CN (CDX_SCC subjective "
    "concern stays CN), 1 MCI -> MCI, 2 Dementia -> Dementia, 9 Undetermined / -9999 / -8888 -> missing. Dementia "
    "aetiology CDX_DEMN: 1 possible AD, 2 probable AD -> Dementia; 3 vascular dementia (purely non-AD) -> missing; "
    "4 dementia NOS and not recorded (-9999, the majority of dementia visits) -> kept as Dementia (aetiology not "
    "specified, so not known to be non-AD). CDX_DEMN on non-dementia visits is ignored. Preliminary dx / QC override "
    "tables not used (final consensus only).",
    "mmse: mmse_05Nov2026 MMSE_TOTAL (0-30; -9999 -> missing).",
    "cdr_sb / cdr_global: consensuscdr_05Nov2026 CDR_SUM / CDR_GLOBAL (consensus CDR; -9999 -> missing).",
    "adas_cog13: not collected in HABS-HD -> all missing.",
    "sex: interviewdemographics_05Nov2026 ID_GENDER (0 Male, 1 Female; codebook), first non-missing by VISIT_ID "
    "(no person has conflicting values).",
    "education_years: residence_05Nov2026 ID_EDUCATION (highest grade passed, 0-20), max over visits (as the ADNI "
    "adapter; ~1% of people report different values across visits).",
    "apoe4_count: genomics_05Nov2026 APOE4_GENOTYPE (E2E2..E4E4) -> number of E4 alleles (agrees 100% with "
    "APOE4_POSITIVITY). Not in RP_HD_7_Biomarkers.xlsx (no APOE column).",
    "dob: no date of birth released (interviewdemographics AGE = interview date - DOB in decimal years, but the "
    "interview day is not released) -> NaT; age from the scan CSV 'Age' (integer years) at the anchor scan.",
]

MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                      "Dec"], start=1)}
KEY = ["MED_ID", "VISIT_ID", "VISIT_MONTH", "VISIT_YEAR"]


def visit_date(month: pd.Series, year: pd.Series) -> pd.Series:
    mo = month.astype(str).str.strip().str[:3].str.title().map(MONTHS)
    yr = pd.to_numeric(year, errors="coerce")
    ok = mo.notna() & yr.between(1990, 2100)
    out = pd.Series(pd.NaT, index=month.index, dtype="datetime64[ns]")
    out[ok] = pd.to_datetime(pd.DataFrame({"year": yr[ok].astype(int), "month": mo[ok].astype(int), "day": 15}))
    return out


def read(name: str, cols: list[str], subject_ids) -> pd.DataFrame:
    t = pd.read_csv(STUDY / f"{name}_{REL}.csv", usecols=[c for c in KEY if c not in cols] + cols, low_memory=False)
    mid = pd.to_numeric(t.MED_ID, errors="coerce")
    t["subject_id"] = mid.astype("Int64").astype(str)
    t = t[mid.notna() & t.subject_id.isin(subject_ids)].copy()
    if "VISIT_MONTH" in t:
        t["date"] = visit_date(t.VISIT_MONTH, t.VISIT_YEAR)
    for c in cols:
        if c not in ("VISIT_MONTH", "VISIT_YEAR") and t[c].dtype.kind in "if":
            t[c] = t[c].where(t[c] >= 0)            # -9999 missing, -8888 refused
    return t


def load(subject_ids):
    subject_ids = {str(s) for s in subject_ids}
    dx = read("dx", ["CDX_COG", "CDX_DEMN"], subject_ids)
    cog = pd.to_numeric(dx.CDX_COG, errors="coerce")
    diag = cog.map({0: "CN", 1: "MCI", 2: "Dementia"})
    demn = pd.to_numeric(dx.CDX_DEMN, errors="coerce")
    diag[(cog == 2) & (demn == 3)] = "EXCLUDED"                 # vascular dementia: purely non-AD aetiology
    diag[cog == 9] = "EXCLUDED"                                  # undetermined (assessed, not codable)
    dx = pd.DataFrame({"subject_id": dx.subject_id, "date": dx.date, "diagnosis": diag})

    mm = read("mmse", ["MMSE_TOTAL"], subject_ids)
    mm = pd.DataFrame({"subject_id": mm.subject_id, "date": mm.date,
                       "mmse": pd.to_numeric(mm.MMSE_TOTAL, errors="coerce").where(lambda s: s.between(0, 30))})
    cdr = read("consensuscdr", ["CDR_SUM", "CDR_GLOBAL"], subject_ids)
    cdr = pd.DataFrame({"subject_id": cdr.subject_id, "date": cdr.date,
                        "cdr_sb": pd.to_numeric(cdr.CDR_SUM, errors="coerce").where(lambda s: s.between(0, 18)),
                        "cdr_global": pd.to_numeric(cdr.CDR_GLOBAL, errors="coerce")
                        .where(lambda s: s.isin([0, 0.5, 1, 2, 3]))})
    parts = []
    for d, cols in ((dx, ["diagnosis"]), (mm, ["mmse"]), (cdr, ["cdr_sb", "cdr_global"])):
        d = d.dropna(subset=["date"]).dropna(subset=cols, how="all")
        parts.append(d.drop_duplicates(["subject_id", "date"]))
    visits = pd.concat(parts, ignore_index=True)
    visits["adas_cog13"] = np.nan

    # demographics
    idm = read("interviewdemographics", ["ID_GENDER"], subject_ids).sort_values(["subject_id", "VISIT_ID"])
    idm["sex"] = pd.to_numeric(idm.ID_GENDER, errors="coerce").map({0: "Male", 1: "Female"})
    sex = idm.dropna(subset=["sex"]).drop_duplicates("subject_id").set_index("subject_id").sex
    res = read("residence", ["ID_EDUCATION"], subject_ids)
    edu = (pd.to_numeric(res.ID_EDUCATION, errors="coerce").where(lambda s: s.between(0, 30))
           .groupby(res.subject_id).max())
    gen = pd.read_csv(STUDY / f"genomics_{REL}.csv", usecols=["MED_ID", "APOE4_GENOTYPE"], low_memory=False)
    mid = pd.to_numeric(gen.MED_ID, errors="coerce")
    gen["subject_id"] = mid.astype("Int64").astype(str)
    gen = gen[mid.notna() & gen.subject_id.isin(subject_ids)]
    g = gen.APOE4_GENOTYPE.astype(str).str.strip().str.upper()
    gen = gen[g.str.fullmatch(r"E[234]E[234]")].assign(apoe4_count=g.str.count("4"))
    apoe = gen.drop_duplicates("subject_id").set_index("subject_id").apoe4_count

    ids = sorted(set(sex.index) | set(edu.index) | set(apoe.index))
    demo = pd.DataFrame({"subject_id": ids})
    demo["sex"] = demo.subject_id.map(sex)
    demo["education_years"] = demo.subject_id.map(edu)
    demo["apoe4_count"] = demo.subject_id.map(apoe)
    demo["dob"] = pd.NaT
    return {"visits": visits, "demo": demo[["subject_id", "sex", "education_years", "apoe4_count", "dob"]]}
