"""A4LEARN label adapter (A4 and LEARN screening, pre-randomisation public release PRV2, newest files _05Nov2026).
Manifest subject_id = A4 BID.

Time axis: the manifest / IDA study_date of A4LEARN is year-only (Jan 1 of the scan year; one scan at 1970-01-01 =
missing year). The PRV2 tables carry no dates, only REGISTRY.EXAMDAY = days since consent per screening visit
(VISCODE 1 = SCV1 cognition / CDR, 2 = SCV2 florbetapir PET, 4 = SCV4 MRI + flortaucipir PET). Each person's
screening clinical visit (SCV1) is placed on the manifest axis relative to that person's reference scan in the
manifest: date(SCV1) = study_date(reference scan) + EXAMDAY(SCV1) - EXAMDAY(reference visit), reference = earliest
AV45 scan (SCV2), else earliest AV1451 scan (SCV4). The gap between the label visit and the amyloid anchor is therefore
the true SCV1-to-PET gap in days."""
import numpy as np
import pandas as pd

import common as cm

COHORT = "A4LEARN"
SRC = cm.STUDY / "A4LEARN_ADNI"
REL = "PRV2_05Nov2026"
REF_VISIT = {"AV45": 2, "AV1451": 4}          # tracer of the reference scan -> REGISTRY VISCODE of that scan
FALLBACK_DAYS = {2: 29, 4: 64}                # median SCV2 / SCV4 day minus SCV1 day of the D people (2026-11-17)
NOTES = [
    f"sources (newest release, _{REL.split('_')[1]}): A4_REGISTRY (BID, VISCODE, EXAMDAY), A4_MMSE (MMSCORE, DONE; "
    "VISCODE 1), A4_CDR (CDSOB, CDGLOBAL, DONE; VISCODE 1), A4_PETVADATA (BID: completed screening amyloid PET read), "
    "A4_PTDEMOG (PTGENDER, PTEDUCAT), A4_SUBJINFO (APOEGN); manifest (reference scan year)",
    "only screening (pre-randomisation) data are public: one clinical visit per person (SCV1); no follow-up, so slopes "
    "and progression are empty by design",
    "time axis: manifest study_date is year-only (Jan 1 of the scan year); SCV1 placed at reference-scan study_date + "
    "EXAMDAY(SCV1) - EXAMDAY(reference visit); reference = earliest AV45 (SCV2, VISCODE 2), else earliest AV1451 (SCV4, "
    "VISCODE 4); SCV2 = AV45 visit confirmed by scan-CSV Age - SUBJINFO AGEYR (median 0.2 d from EXAMDAY(SCV2)); "
    "missing EXAMDAY(reference) -> D-median offset (SCV2 29 d, SCV4 64 d after SCV1); missing EXAMDAY(SCV1) -> 0 "
    "(consent day)",
    "diagnosis: no diagnosis table in the release; A4 and LEARN screened cognitively unimpaired people (MMSE 25-30, "
    "CDR global 0, Logical Memory IIa 6-18 at SCV1 were preconditions of the SCV2 amyloid PET) -> 'CN' at SCV1 by "
    "protocol for everyone with a screening amyloid PET read (A4_PETVADATA); no later diagnoses",
    "mmse = MMSE.MMSCORE (DONE == 1); cdr_sb = CDR.CDSOB, cdr_global = CDR.CDGLOBAL (DONE == 1); ADAS-Cog 13 not "
    "collected in A4 / LEARN screening (all-NaN)",
    "demo: sex PTGENDER 1 Male / 2 Female; education_years = PTEDUCAT; apoe4_count = number of 'E4' in SUBJINFO "
    "APOEGN (e.g. E3/E4 -> 1); dob NaT (no date of birth released; AGEYR = age at consent) -> the framework uses the "
    "scan-CSV Age (age at the scan, 0.1 y resolution)",
    "rescreens: data are keyed by the final BID (no D person appears as a rescreen PREBID); no further handling",
]


def _read(name, cols):
    return pd.read_csv(SRC / f"A4_{name}_{REL}.csv", usecols=cols, low_memory=False)


def reference_dates(subject_ids):
    """Per person: study_date of the reference scan in the manifest and the REGISTRY VISCODE of that scan."""
    m = pd.read_csv(cm.MAN, low_memory=False, usecols=["dataset", "tracer", "subject_id", "study_date"])
    m = m[(m.dataset == COHORT) & m.tracer.isin(REF_VISIT)].copy()
    m["subject_id"] = m.subject_id.astype(str)
    m = m[m.subject_id.isin(subject_ids)]
    m["date"] = cm.dt(m.study_date)
    m["pref"] = m.tracer.map({"AV45": 0, "AV1451": 1})
    m = m.dropna(subset=["date"]).sort_values(["subject_id", "pref", "date"]).drop_duplicates("subject_id")
    return m.set_index("subject_id")[["date"]].assign(ref_visit=m.set_index("subject_id").tracer.map(REF_VISIT))


def load(subject_ids):
    subject_ids = {str(s) for s in subject_ids}
    ref = reference_dates(subject_ids)
    reg = _read("REGISTRY", ["BID", "VISCODE", "EXAMDAY"])
    reg = reg[reg.BID.astype(str).isin(subject_ids)]
    ed = reg.pivot_table(index="BID", columns="VISCODE", values="EXAMDAY", aggfunc="first")
    ed = ed.reindex(index=ref.index, columns=[1, 2, 4])
    day1 = ed[1].fillna(0.0)
    dref = pd.Series(np.where(ref.ref_visit == 2, ed[2], ed[4]), index=ref.index, dtype=float)
    dref = dref.fillna(day1 + ref.ref_visit.map(FALLBACK_DAYS))
    scv1 = ref.date + pd.to_timedelta(day1 - dref, unit="D")

    pet_read = set(_read("PETVADATA", ["BID"]).BID.astype(str))
    mm = _read("MMSE", ["BID", "VISCODE", "DONE", "MMSCORE"])
    mm = mm[(mm.VISCODE == 1) & (mm.DONE == 1)].drop_duplicates("BID").set_index("BID")
    cdr = _read("CDR", ["BID", "VISCODE", "DONE", "CDSOB", "CDGLOBAL"])
    cdr = cdr[(cdr.VISCODE == 1) & (cdr.DONE == 1)].drop_duplicates("BID").set_index("BID")
    visits = pd.DataFrame({
        "subject_id": ref.index.astype(str),
        "date": scv1.values,
        "diagnosis": np.where(ref.index.isin(pet_read), "CN", None),
        "mmse": pd.to_numeric(mm.MMSCORE, errors="coerce").reindex(ref.index).values,
        "cdr_sb": pd.to_numeric(cdr.CDSOB, errors="coerce").reindex(ref.index).values,
        "cdr_global": pd.to_numeric(cdr.CDGLOBAL, errors="coerce").reindex(ref.index).values,
        "adas_cog13": np.nan,
    })
    visits["diagnosis"] = visits.diagnosis.where(visits.diagnosis.notna(), np.nan)
    visits = visits.dropna(subset=["date"]).dropna(subset=["diagnosis", "mmse", "cdr_sb", "cdr_global"], how="all")

    dem = _read("PTDEMOG", ["BID", "PTGENDER", "PTEDUCAT"]).drop_duplicates("BID").set_index("BID")
    si = _read("SUBJINFO", ["BID", "APOEGN"]).drop_duplicates("BID").set_index("BID")
    ids = pd.Index(sorted(subject_ids & (set(dem.index.astype(str)) | set(si.index.astype(str)))), name="BID")
    g = si.APOEGN.reindex(ids).astype("string")
    ok = g.str.fullmatch(r"E[234]/E[234]").fillna(False).astype(bool)
    demo = pd.DataFrame({
        "subject_id": ids.astype(str),
        "sex": pd.to_numeric(dem.PTGENDER, errors="coerce").reindex(ids).map({1: "Male", 2: "Female"}).values,
        "education_years": pd.to_numeric(dem.PTEDUCAT, errors="coerce").reindex(ids).values,
        "apoe4_count": g.str.count("E4").where(ok).astype(float).values,
        "dob": pd.NaT,
    })
    demo["dob"] = pd.to_datetime(demo.dob)
    return {"visits": visits.reset_index(drop=True), "demo": demo}
