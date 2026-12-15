"""AIBL label adapter (E cohort). Written 2026-11-17 in phase C from file HEADERS and ADNI-style coding conventions
only; never run before the phase-D freeze. Phase-D step 0 prints link / parse / code counts (aggregates) and may fix
only linkage, date parsing or code mapping, never on outcome values or test results (prereg §D0).
Sources: studydata/AIBL/Data_extract_3.3.0/aibl_{pdxconv,mmse,cdr,ptdemog,apoeres}_01-Jun-2018.csv, linked by RID
(manifest subject_id). Dates: EXAMDATE of mmse / cdr (real calendar dates, same axis as the manifest); the diagnosis
form has no date and takes the date of the same (RID, VISCODE) from mmse, else cdr."""
import numpy as np
import pandas as pd

import common as cm

COHORT = "AIBL"
D = cm.STUDY / "AIBL/Data_extract_3.3.0"
NOTES = [
    "diagnosis: pdxconv DXCURREN 1 -> CN, 2 -> MCI, 3 -> Dementia (AIBL AD); other codes -> EXCLUDED; DXOTHDEM == 1 "
    "(other dementia) -> EXCLUDED; dated by the (RID, VISCODE) EXAMDATE of mmse, else cdr",
    "mmse: MMSCORE; cdr_global: CDGLOBAL; cdr_sb: not released in AIBL (all-NaN); adas_cog13: not collected",
    "sex: PTGENDER 1 Male, 2 Female; dob: PTDOB (year only -> July 1); education: not released (NaN); "
    "apoe4_count: APGEN1 / APGEN2 count of 4",
]


def rd(name, cols):
    d = pd.read_csv(D / f"aibl_{name}_01-Jun-2018.csv", usecols=cols, low_memory=False)
    d["subject_id"] = pd.to_numeric(d.RID, errors="coerce").astype("Int64").astype(str)
    return d


def load(subject_ids):
    ids = {str(s) for s in subject_ids}
    mm = rd("mmse", ["RID", "VISCODE", "EXAMDATE", "MMSCORE"])
    cdr = rd("cdr", ["RID", "VISCODE", "EXAMDATE", "CDGLOBAL"])
    for d in (mm, cdr):
        d["date"] = cm.dt(d.EXAMDATE)
    vdate = pd.concat([mm[["subject_id", "VISCODE", "date"]], cdr[["subject_id", "VISCODE", "date"]]]).dropna()
    vdate = vdate.drop_duplicates(["subject_id", "VISCODE"]).set_index(["subject_id", "VISCODE"]).date
    dx = rd("pdxconv", ["RID", "VISCODE", "DXCURREN", "DXOTHDEM"])
    code = pd.to_numeric(dx.DXCURREN, errors="coerce")
    diag = code.map({1: "CN", 2: "MCI", 3: "Dementia"}).astype(object)
    diag[code.notna() & ~code.isin([1, 2, 3])] = "EXCLUDED"
    diag[pd.to_numeric(dx.DXOTHDEM, errors="coerce").eq(1)] = "EXCLUDED"
    dx = pd.DataFrame({"subject_id": dx.subject_id, "date": pd.MultiIndex.from_arrays([dx.subject_id, dx.VISCODE]).map(
        lambda k: vdate.get(k, pd.NaT)), "diagnosis": diag})
    mm = pd.DataFrame({"subject_id": mm.subject_id, "date": mm.date, "mmse": pd.to_numeric(mm.MMSCORE, errors="coerce")})
    cdr = pd.DataFrame({"subject_id": cdr.subject_id, "date": cdr.date,
                        "cdr_global": pd.to_numeric(cdr.CDGLOBAL, errors="coerce")})
    parts = [p[p.subject_id.isin(ids)].dropna(subset=["date"]).drop_duplicates(["subject_id", "date"]) for p in (dx, mm, cdr)]
    visits = pd.concat(parts, ignore_index=True)
    dem = rd("ptdemog", ["RID", "PTGENDER", "PTDOB"])
    dem = dem[dem.subject_id.isin(ids)]
    yr = pd.to_numeric(dem.PTDOB.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    dem = pd.DataFrame({"subject_id": dem.subject_id,
                        "sex": pd.to_numeric(dem.PTGENDER, errors="coerce").map({1: "Male", 2: "Female"}),
                        "dob": pd.to_datetime(yr.astype("Int64").astype(str) + "-07-01", errors="coerce")})
    dem = dem.sort_values("subject_id").groupby("subject_id").agg(
        sex=("sex", lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan),
        dob=("dob", lambda s: s.dropna().iloc[0] if s.notna().any() else pd.NaT))
    ap = rd("apoeres", ["RID", "APGEN1", "APGEN2"])
    g1, g2 = pd.to_numeric(ap.APGEN1, errors="coerce"), pd.to_numeric(ap.APGEN2, errors="coerce")
    ap["apoe4_count"] = (g1.eq(4).astype(int) + g2.eq(4).astype(int)).where(g1.between(2, 4) & g2.between(2, 4))
    ap = ap.dropna(subset=["apoe4_count"]).drop_duplicates("subject_id").set_index("subject_id").apoe4_count
    demo = dem.join(ap, how="left").reset_index()
    demo["education_years"] = np.nan
    return {"visits": visits, "demo": demo[["subject_id", "sex", "education_years", "apoe4_count", "dob"]]}
