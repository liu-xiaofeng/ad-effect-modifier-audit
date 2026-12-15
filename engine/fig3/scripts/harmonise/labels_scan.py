"""SCAN label adapter (NACC Standardized Centralized Alzheimer's & Related Dementias Neuroimaging).

Labels come from the NACC UDS investigator file released with the SCAN / CLARiTI data (freeze nacc75,
uds_np_genetics_ftld_lbd/investigator_ftldlbd_nacc75.csv: UDS v1-v4 visits + derived variables), linked by NACCID
(manifest subject_id = NACCID, e.g. NACC000133). VISITDATE is the real visit date; the manifest study_date of SCAN is
the real LONI scan date (2019-2026), so both are on the same (real calendar) axis and no shift is applied.
The scan CSVs of SCAN carry no usable labels (Age 0, Sex 'X', Research Group 'PT', MMSE / CDR empty), so age comes
from the UDS birth month / year (dob) and every label from UDS.
"""
import numpy as np
import pandas as pd

import common as cm

COHORT = "SCAN"
UDS = cm.STUDY / "NACC_SCAN_CLARiTI/uds_np_genetics_ftld_lbd/investigator_ftldlbd_nacc75.csv"
COLS = ["NACCID", "VISITDATE", "FORMVER", "PACKET", "NACCUDSD", "NACCALZP", "NACCMMSE", "CDRSUM", "CDRGLOB",
        "NACCSEX", "EDUC", "BIRTHYR", "BIRTHMO", "NACCNE4S"]
NOTES = [
    "source: NACC UDS investigator file investigator_ftldlbd_nacc75.csv (studydata/NACC_SCAN_CLARiTI/"
    "uds_np_genetics_ftld_lbd/), all packets (I, I4, IT, F, T; UDS v1-v4), linked by NACCID = manifest subject_id",
    "time axis: VISITDATE (real date) vs manifest study_date (real LONI scan date; same-day agreement with the UC "
    "Berkeley SCANDATE of the same person 95.6%), no shift applied",
    "diagnosis: NACCUDSD 1 normal cognition (incl. SCD) -> CN; 3 MCI (any subtype / aetiology) -> MCI; "
    "EXCLUDED marker (framework: blocks fall-through to a farther visit, then missing) for non-AD dementia, impaired-not-MCI and code 8; "
    "4 dementia -> Dementia only if NACCALZP in {1 AD primary, 2 AD contributing}; dementia with NACCALZP 3 "
    "(AD non-contributing) or 7 (no AD aetiology) -> missing; 2 impaired-not-MCI and 8 (v4, unknown) -> missing",
    "mmse: NACCMMSE 0-30 only (MMSE actually administered: UDS v1/v2 and v3 visits on the legacy C1 form; never "
    "present on the same visit as MoCA); UDS v3/v4 MoCA (NACCMOCA) is NOT used and NOT crosswalked; codes -4, 88, "
    "95-98 -> missing. In practice MMSE is almost never within 365 d of a SCAN PET (UDS v3+ era)",
    "cdr_sb: CDRSUM 0-18; cdr_global: CDRGLOB in {0, 0.5, 1, 2, 3} (99 -> missing); telephone packets kept",
    "adas_cog13: not collected in UDS -> all missing",
    "sex: NACCSEX 1 Male, 2 Female (constant within person)",
    "education_years: EDUC 0-30 (99 unknown -> missing) from the earliest UDS visit with a valid value "
    "(UDS v4 re-collects education; it differs from the earlier value in ~28% of people, median difference 0)",
    "apoe4_count: NACCNE4S 0/1/2 (9 unknown -> missing); identical to the count derived from NACCAPOE",
    "dob: 15th of BIRTHMO / BIRTHYR (day not released); age at visit from this dob reproduces NACCAGE in 95% of "
    "visits (100% within 1 y). The scan CSV Age of SCAN is 0 for every scan (redacted), so dob is required",
    "people without any UDS visit in nacc75 (CLARiTI / SCAN participants not in this freeze) have no labels",
]


def load(subject_ids):
    u = pd.read_csv(UDS, usecols=COLS, low_memory=False)
    u["NACCID"] = u.NACCID.astype(str).str.strip()
    u = u[u.NACCID.isin(subject_ids)].copy()
    u["date"] = cm.dt(u.VISITDATE)
    u = u[u.date.notna()]
    num = {c: pd.to_numeric(u[c], errors="coerce") for c in COLS[2:]}

    udsd, alzp = num["NACCUDSD"], num["NACCALZP"]
    dx = pd.Series(np.nan, index=u.index, dtype=object)
    dx[udsd.eq(1)] = "CN"
    dx[udsd.eq(3)] = "MCI"
    dx[udsd.eq(4) & alzp.isin([1, 2])] = "Dementia"
    # assessed but not codable as CN / MCI / AD dementia: marked so that the framework does not fall through to a
    # farther visit (main session 2026-11-17)
    dx[(udsd.eq(4) & ~alzp.isin([1, 2])) | udsd.isin([2, 8])] = "EXCLUDED"
    cdrg = num["CDRGLOB"]
    visits = pd.DataFrame({
        "subject_id": u.NACCID,
        "date": u.date,
        "diagnosis": dx,
        "mmse": num["NACCMMSE"].where(num["NACCMMSE"].between(0, 30)),
        "cdr_sb": num["CDRSUM"].where(num["CDRSUM"].between(0, 18)),
        "cdr_global": cdrg.where(cdrg.isin([0, 0.5, 1, 2, 3])),
        "adas_cog13": np.nan,
    })
    visits = visits.dropna(subset=["diagnosis", "mmse", "cdr_sb", "cdr_global"], how="all")
    # one UDS packet per person-date (rare same-day duplicates: keep the row with most non-missing labels)
    visits["_n"] = visits[["diagnosis", "mmse", "cdr_sb", "cdr_global"]].notna().sum(axis=1)
    visits = (visits.sort_values(["subject_id", "date", "_n"], ascending=[True, True, False])
              .drop_duplicates(["subject_id", "date"]).drop(columns="_n").reset_index(drop=True))

    d = pd.DataFrame({"subject_id": u.NACCID, "date": u.date,
                      "sex": num["NACCSEX"].map({1: "Male", 2: "Female"}),
                      "educ": num["EDUC"].where(num["EDUC"].between(0, 30)),
                      "e4": num["NACCNE4S"].where(num["NACCNE4S"].isin([0, 1, 2])),
                      "by": num["BIRTHYR"].where(num["BIRTHYR"].between(1900, 2010)),
                      "bm": num["BIRTHMO"].where(num["BIRTHMO"].between(1, 12))}).sort_values(["subject_id", "date"])
    g = d.groupby("subject_id")
    demo = pd.DataFrame({"sex": g.sex.first(), "education_years": g.educ.first(), "apoe4_count": g.e4.first(),
                         "by": g.by.first(), "bm": g.bm.first()})   # first() = earliest non-missing value
    ok = demo.by.notna() & demo.bm.notna()
    demo["dob"] = pd.NaT
    demo.loc[ok, "dob"] = pd.to_datetime(dict(year=demo.by[ok].astype(int), month=demo.bm[ok].astype(int), day=15))
    demo["dob"] = pd.to_datetime(demo.dob)
    demo = demo.reset_index()
    return {"visits": visits, "demo": demo[["subject_id", "sex", "education_years", "apoe4_count", "dob"]]}
