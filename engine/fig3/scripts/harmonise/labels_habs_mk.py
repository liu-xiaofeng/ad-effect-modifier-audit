"""HABS_MK label adapter (E cohort; MK-6240 only). Written 2026-11-17 in phase C from file HEADERS only; never run before
the phase-D freeze (prereg §D0 integrity step and fixing rule apply).
The manifest has no study dates for HABS_MK; scan_dates() supplies pseudo-dates on a common axis
(2000-01-01 + Days_from_Baseline of the processed CSV), and the per-scan Diagnosis / Age / Sex of the same CSV give the
labels at each scan (diagnosis recorded per time point). No cognition, CDR, APOE or education is released."""
import numpy as np
import pandas as pd

import common as cm

COHORT = "HABS_MK"
SRC = cm.DATASETS / "HABS_MK/HABS_MK_processed.csv"
EPOCH = pd.Timestamp("2000-01-01")
NOTES = [
    "dates: none in the manifest; pseudo-date = 2000-01-01 + Days_from_Baseline (processed CSV), used for scans and labels",
    "diagnosis: processed-CSV Diagnosis per scan, text mapped: normal / CN / cognitively unimpaired -> CN; MCI -> MCI; "
    "AD / dementia -> Dementia; anything else -> EXCLUDED",
    "sex: processed-CSV Sex; dob: pseudo-date - Age (years) at the scan; mmse, cdr, adas, apoe, education: not released",
]


def _csv():
    c = pd.read_csv(SRC, usecols=["Subject ID", "Image ID", "Diagnosis", "Sex", "Age", "Days_from_Baseline"],
                    low_memory=False)
    c["subject_id"] = c["Subject ID"].astype(str)
    c["image_id"] = cm.norm_image_id(c["Image ID"])
    c["date"] = EPOCH + pd.to_timedelta(pd.to_numeric(c.Days_from_Baseline, errors="coerce"), unit="D")
    return c


def scan_dates(subject_ids):
    c = _csv()
    c = c[c.subject_id.isin({str(s) for s in subject_ids})]
    return c.drop_duplicates("image_id").set_index("image_id").date


def _dx(s):
    s = str(s).strip().lower()
    if s in ("nan", ""):
        return np.nan
    if s in ("cn", "nc", "normal", "control", "cognitively normal", "cognitively unimpaired", "cu", "hc"):
        return "CN"
    if "mci" in s or "mild cognitive" in s:
        return "MCI"
    if s in ("ad", "dementia", "ad dementia", "alzheimer's disease", "alzheimers disease"):
        return "Dementia"
    return "EXCLUDED"


def load(subject_ids):
    c = _csv()
    c = c[c.subject_id.isin({str(s) for s in subject_ids})].dropna(subset=["date"])
    visits = pd.DataFrame({"subject_id": c.subject_id, "date": c.date, "diagnosis": c.Diagnosis.map(_dx)})
    visits = visits.drop_duplicates(["subject_id", "date"])
    age = pd.to_numeric(c.Age, errors="coerce")
    c = c.assign(dob=c.date - pd.to_timedelta((age * 365.25).round(), unit="D"),
                 sex=c.Sex.astype(str).str.upper().str[0].map({"M": "Male", "F": "Female"}))
    demo = c.sort_values("date").groupby("subject_id").agg(
        sex=("sex", lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan),
        dob=("dob", lambda s: s.dropna().iloc[0] if s.notna().any() else pd.NaT)).reset_index()
    demo["education_years"], demo["apoe4_count"] = np.nan, np.nan
    return {"visits": visits, "demo": demo[["subject_id", "sex", "education_years", "apoe4_count", "dob"]]}
