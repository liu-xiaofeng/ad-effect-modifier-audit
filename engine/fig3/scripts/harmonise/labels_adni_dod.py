"""ADNI Department of Defense (ADNI-DOD) label adapter.

ADNI-style IDA tables in studydata/ADNI_DOD (*_05Nov2026.csv), linked by SCRNO (manifest subject_id = SCRNO; RID is
a different number). Visit dates: the REGISTRY EXAMDATE of the (SCRNO, VISCODE) visit, used for every instrument
(MMSE / CDR / ADAS have no exam date; DXSUM EXAMDATE is the form-completion date, which lags the visit by up to years).
Dates are real calendar dates, the same axis as the manifest.
"""
import numpy as np
import pandas as pd

import common as cm

COHORT = "ADNI_DOD"
STUDY = cm.STUDY / "ADNI_DOD"
NOTES = [
    "IDA tables *_05Nov2026.csv; subject_id = SCRNO (all D people found by SCRNO, none by RID)",
    "date = REGISTRY EXAMDATE of (SCRNO, VISCODE) for all instruments (found for 100% of D instrument rows); DXSUM "
    "EXAMDATE ('date form completed') used only if the registry date is missing",
    "diagnosis: DXSUM DXCHANGE 1/7/9 CN, 2/4/8 MCI (any subtype / aetiology), 3/5/6 Dementia; Dementia with DXDDUE 2 "
    "(other aetiology) -> NaN (none among D people)",
    "mmse = MMSE MMSCORE; cdr_sb = CDR CDSOB, cdr_global = CDR CDGLOBAL (-1 = missing -> NaN); adas_cog13 = ADAS "
    "TOTAL13; negative codes -> NaN; one row per (subject, date) within each instrument",
    "demo: PTDEMOG PTGENDER 1 Male / 2 Female, PTEDUCAT (max), PTDOB (real full date; age from it agrees with PTAGE, "
    "median |diff| 0.003 y); APOERES APGEN1 / APGEN2 -> number of 4 alleles",
]


def rd(name, cols):
    d = pd.read_csv(STUDY / f"{name}_05Nov2026.csv", usecols=cols, low_memory=False)
    d["subject_id"] = d.SCRNO.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return d


def num(s):
    return pd.to_numeric(s, errors="coerce").where(lambda x: x >= 0)


def load(subject_ids):
    rg = rd("REGISTRY", ["SCRNO", "VISCODE", "EXAMDATE"])
    rg["date"] = cm.dt(rg.EXAMDATE)
    reg = rg.dropna(subset=["date"]).drop_duplicates(["subject_id", "VISCODE"]).set_index(["subject_id", "VISCODE"]).date

    def visit_date(d, fallback=None):
        k = pd.MultiIndex.from_frame(d[["subject_id", "VISCODE"]])
        out = pd.Series(reg.reindex(k).values, index=d.index)
        if fallback is not None:
            out = out.fillna(cm.dt(d[fallback]))
        return out

    dx = rd("DXSUM", ["SCRNO", "VISCODE", "EXAMDATE", "DXCHANGE", "DXDDUE"])
    code = pd.to_numeric(dx.DXCHANGE, errors="coerce")
    lab = code.map({1: "CN", 7: "CN", 9: "CN", 2: "MCI", 4: "MCI", 8: "MCI", 3: "Dementia", 5: "Dementia", 6: "Dementia"})
    lab[(lab == "Dementia") & pd.to_numeric(dx.DXDDUE, errors="coerce").eq(2)] = np.nan
    dx = pd.DataFrame({"subject_id": dx.subject_id, "date": visit_date(dx, "EXAMDATE"), "diagnosis": lab})

    mm = rd("MMSE", ["SCRNO", "VISCODE", "MMSCORE"])
    mm = pd.DataFrame({"subject_id": mm.subject_id, "date": visit_date(mm), "mmse": num(mm.MMSCORE)})
    cdr = rd("CDR", ["SCRNO", "VISCODE", "CDSOB", "CDGLOBAL"])
    cdr = pd.DataFrame({"subject_id": cdr.subject_id, "date": visit_date(cdr), "cdr_sb": num(cdr.CDSOB),
                        "cdr_global": num(cdr.CDGLOBAL)})
    adas = rd("ADAS", ["SCRNO", "VISCODE", "TOTAL13"])
    adas = pd.DataFrame({"subject_id": adas.subject_id, "date": visit_date(adas), "adas_cog13": num(adas.TOTAL13)})

    parts = []
    for d, cols in ((dx, ["diagnosis"]), (mm, ["mmse"]), (cdr, ["cdr_sb", "cdr_global"]), (adas, ["adas_cog13"])):
        d = d[d.subject_id.isin(subject_ids)].dropna(subset=["date"]).dropna(subset=cols, how="all")
        parts.append(d.drop_duplicates(["subject_id", "date"]))
    visits = pd.concat(parts, ignore_index=True)

    pt = rd("PTDEMOG", ["SCRNO", "PTGENDER", "PTDOB", "PTEDUCAT"])
    pt = pt[pt.subject_id.isin(subject_ids)].copy()
    pt["sex"] = pd.to_numeric(pt.PTGENDER, errors="coerce").map({1: "Male", 2: "Female"})
    pt["education_years"] = num(pt.PTEDUCAT).where(lambda s: s <= 30)
    pt["dob"] = cm.dt(pt.PTDOB)
    pt = pt.sort_values("subject_id").groupby("subject_id").agg(
        sex=("sex", lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan),
        education_years=("education_years", "max"), dob=("dob", "first"))
    ap = rd("APOERES", ["SCRNO", "APGEN1", "APGEN2"])
    a1, a2 = pd.to_numeric(ap.APGEN1, errors="coerce"), pd.to_numeric(ap.APGEN2, errors="coerce")
    ok = a1.isin([2, 3, 4]) & a2.isin([2, 3, 4])
    ap = pd.DataFrame({"subject_id": ap.subject_id, "apoe4_count": (a1.eq(4).astype(int) + a2.eq(4).astype(int))})[ok]
    ap = ap[ap.subject_id.isin(subject_ids)].drop_duplicates("subject_id").set_index("subject_id").apoe4_count
    demo = pt.join(ap, how="outer").rename_axis("subject_id").reset_index()
    return {"visits": visits, "demo": demo[["subject_id", "sex", "education_years", "apoe4_count", "dob"]]}
