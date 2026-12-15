"""OASIS (OASIS-3) label adapter (E cohort). Written 2026-11-17 in phase C from file HEADERS and NACC UDS coding
conventions only; never run before the phase-D freeze (prereg §D0 integrity step and fixing rule apply).
Time axis: OASIS-3 times are days since entry (UDS days_to_visit; PET session labels '..._d<days>'); the manifest has
pseudo-dates. Per person, base = manifest scan date - session day, estimated by pairing the person's manifest scans with
the OASIS3 PET sessions of the same tracer (all pairs; the base supported by most pairs within +-30 days); UDS visit
date = base + days_to_visit. INTEGRITY records the counts (people with a base, share of scans consistent with it).
Labels: UDSb4 (MMSE, CDRSUM, CDRTOT), UDSd1 (diagnosis flags, NACC UDS coding), 'age at visit' -> dob; sex from the
processed CSV; education and APOE not available locally."""
import re

import numpy as np
import pandas as pd

import common as cm

COHORT = "OASIS"
S = cm.STUDY / "OASIS"
EPOCH = pd.Timestamp("1900-01-01")          # arbitrary origin for day counts before the base is added
TRACER = {"AV45": "AV45", "FBP": "AV45", "FLORBETAPIR": "AV45", "AV1451": "AV1451", "FTP": "AV1451",
          "FLORTAUCIPIR": "AV1451", "FDG": "FDG", "PIB": "PIB"}
NOTES = [
    "time axis: per-person base = manifest date - PET session day (pairs of same-tracer scans, mode within +-30 d); "
    "UDS visit date = base + days_to_visit",
    "diagnosis (UDSd1, NACC UDS): NORMCOG 1 -> CN; any MCI flag 1 -> MCI; DEMENTED 1 with AD aetiology (PROBAD 1 or "
    "POSSAD 1 or alzdis 1 with alzdisif 1/2) -> Dementia; other dementia, IMPNOMCI 1 -> EXCLUDED",
    "mmse: UDSb4 MMSE; cdr_sb: CDRSUM; cdr_global: CDRTOT; adas_cog13: not collected",
    "sex: processed-CSV Sex (first non-missing); dob: visit date - 'age at visit'; education, apoe4_count: not available",
]
INTEGRITY = {}
MCI_FLAGS = ["MCIAMEM", "MCIAPLUS", "MCIAPLAN", "MCIAPATT", "MCIAPEX", "MCIAPVIS", "MCINON1", "MCIN1LAN", "MCIN1ATT",
             "MCIN1EX", "MCIN1VIS", "MCINON2", "MCIN2LAN", "MCIN2ATT", "MCIN2EX", "MCIN2VIS"]


def _tracer(x):
    x = str(x).upper().replace("-", "").replace(" ", "")
    return next((v for k, v in TRACER.items() if k in x), None)


def _bases(ids):
    m = pd.read_csv(cm.MAN, low_memory=False, usecols=["dataset", "tracer", "subject_id", "study_date"])
    m = m[(m.dataset == COHORT) & m.subject_id.astype(str).isin(ids)].copy()
    m["subject_id"] = m.subject_id.astype(str)
    m["date"] = cm.dt(m.study_date)
    ses = []
    for f in ("OASIS3_PET_summary.csv", "OASIS3_AV1451_PET_summary.csv"):
        c = pd.read_csv(S / f, low_memory=False, usecols=lambda x: x in ("subject_id", "session_id", "TracerName"))
        c["day"] = pd.to_numeric(c.session_id.astype(str).str.extract(r"_d(\d+)")[0], errors="coerce")
        c["tr"] = [_tracer(t) or _tracer(s) for t, s in zip(c.get("TracerName", pd.Series([None] * len(c))), c.session_id)]
        ses.append(c[["subject_id", "day", "tr"]])
    ses = pd.concat(ses).dropna().drop_duplicates()
    ses["subject_id"] = ses.subject_id.astype(str)
    base, n_scan, n_ok = {}, 0, 0
    for sid, g in m.dropna(subset=["date"]).groupby("subject_id"):
        s = ses[ses.subject_id == sid]
        cand = [d - pd.Timedelta(days=int(day)) for d, tr in zip(g.date, g.tracer) for day in s.day[s.tr == tr]]
        n_scan += len(g)
        if not cand:
            continue
        cand = pd.Series(cand)
        support = [(abs((cand - c).dt.days) <= 30).sum() for c in cand]
        b = cand.iloc[int(np.argmax(support))]
        base[sid] = b
        n_ok += sum(any(abs((d - (b + pd.Timedelta(days=int(day)))).days) <= 30 for day in s.day[s.tr == tr])
                    for d, tr in zip(g.date, g.tracer))
    INTEGRITY.update(people=len(ids), people_with_base=len(base), manifest_scans=n_scan,
                     scans_consistent_with_base=n_ok)
    return pd.Series(base, dtype="datetime64[ns]")


def _uds(name, cols, base):
    d = pd.read_csv(S / f"OASIS3_{name}.csv", low_memory=False,
                    usecols=lambda x: x in ["OASISID", "days_to_visit", "age at visit"] + cols)
    d["subject_id"] = d.OASISID.astype(str)
    d = d[d.subject_id.isin(base.index)].copy()
    d["date"] = d.subject_id.map(base) + pd.to_timedelta(pd.to_numeric(d.days_to_visit, errors="coerce"), unit="D")
    return d.dropna(subset=["date"])


def load(subject_ids):
    ids = {str(s) for s in subject_ids}
    base = _bases(ids)
    b4 = _uds("UDSb4_cdr", ["MMSE", "CDRSUM", "CDRTOT"], base)
    d1 = _uds("UDSd1_diagnoses", ["NORMCOG", "DEMENTED", "IMPNOMCI", "PROBAD", "POSSAD", "alzdis", "alzdisif"] + MCI_FLAGS,
              base)
    n = lambda c: pd.to_numeric(d1[c], errors="coerce") if c in d1 else pd.Series(np.nan, index=d1.index)  # noqa: E731
    mci = pd.concat([n(c).eq(1) for c in MCI_FLAGS], axis=1).any(axis=1)
    ad = n("PROBAD").eq(1) | n("POSSAD").eq(1) | (n("alzdis").eq(1) & n("alzdisif").isin([1, 2]))
    diag = pd.Series(np.nan, index=d1.index, dtype=object)
    diag[n("NORMCOG").eq(1)] = "CN"
    diag[mci] = "MCI"
    diag[n("IMPNOMCI").eq(1)] = "EXCLUDED"
    diag[n("DEMENTED").eq(1)] = "EXCLUDED"
    diag[n("DEMENTED").eq(1) & ad] = "Dementia"
    visits = pd.concat([
        pd.DataFrame({"subject_id": d1.subject_id, "date": d1.date, "diagnosis": diag}),
        pd.DataFrame({"subject_id": b4.subject_id, "date": b4.date, "mmse": pd.to_numeric(b4.MMSE, errors="coerce"),
                      "cdr_sb": pd.to_numeric(b4.CDRSUM, errors="coerce"),
                      "cdr_global": pd.to_numeric(b4.CDRTOT, errors="coerce")})], ignore_index=True)
    visits = visits.dropna(subset=["diagnosis", "mmse", "cdr_sb", "cdr_global"], how="all")
    age = pd.concat([b4[["subject_id", "date", "age at visit"]], d1[["subject_id", "date", "age at visit"]]])
    age["dob"] = age.date - pd.to_timedelta((pd.to_numeric(age["age at visit"], errors="coerce") * 365.25).round(), unit="D")
    dob = age.dropna(subset=["dob"]).groupby("subject_id").dob.median()
    sx = pd.read_csv(cm.DATASETS / "OASIS/OASIS_processed.csv", usecols=["Subject ID", "Sex"], low_memory=False)
    sx = sx.assign(subject_id=sx["Subject ID"].astype(str), sex=sx.Sex.astype(str).str.upper().str[0].map(
        {"M": "Male", "F": "Female"})).dropna(subset=["sex"]).drop_duplicates("subject_id").set_index("subject_id").sex
    demo = pd.DataFrame(index=sorted(ids))
    demo["sex"], demo["dob"] = sx.reindex(demo.index), dob.reindex(demo.index)
    demo["education_years"], demo["apoe4_count"] = np.nan, np.nan
    demo = demo.rename_axis("subject_id").reset_index()
    INTEGRITY.update(visit_rows=len(visits), people_with_visits=int(visits.subject_id.nunique()),
                     diagnosis_codes=visits.diagnosis.value_counts(dropna=False).to_dict())
    return {"visits": visits, "demo": demo[["subject_id", "sex", "education_years", "apoe4_count", "dob"]]}
