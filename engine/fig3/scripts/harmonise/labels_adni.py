"""ADNI label adapter (port of the label part of the earlier build_adni_d_table.py; same sources,
same coding). ADNIMERGE2 .rda tables + newer IDA CSVs, linked by PTID (manifest subject_id = PTID)."""
import numpy as np
import pandas as pd
import pyreadr

import common as cm

COHORT = "ADNI"
STUDY = cm.STUDY / "ADNI"
R2 = STUDY / "ADNIMERGE2/data"
NOTES = [
    "DXSUM (ADNIMERGE2 + DXSUM_12Jul2026): DIAGNOSIS 1 CN, 2 MCI, 3 Dementia",
    "MMSE (ADNIMERGE2 + MMSE_05Nov2026) MMSCORE; CDR (ADNIMERGE2 + CDR_05Nov2026) CDRSB, CDGLOBAL; "
    "ADAS (ADNIMERGE2 + ADAS_12Jul2026) TOTAL13",
    "PTDEMOG: sex, education (max), dob (PTDOB, else July 1 of PTDOBYY); APOERES GENOTYPE -> count of '4'",
    "identical to the earlier ADNI D table (dictionary c1d1559108a5) label coding",
]


def rda(name):
    return next(iter(pyreadr.read_r(str(R2 / f"{name}.rda")).values()))


def new(n, cols):
    return pd.read_csv(STUDY / f"{n}_05Nov2026.csv", usecols=cols, low_memory=False)


def load(subject_ids):
    dx = pd.concat([rda("DXSUM")[["PTID", "EXAMDATE", "DIAGNOSIS"]],
                    pd.read_csv(STUDY / "DXSUM_12Jul2026.csv", usecols=["PTID", "EXAMDATE", "DIAGNOSIS"])])
    dx = pd.DataFrame({"subject_id": dx.PTID.astype(str), "date": cm.dt(dx.EXAMDATE),
                       "diagnosis": pd.to_numeric(dx.DIAGNOSIS, errors="coerce").map({1: "CN", 2: "MCI", 3: "Dementia"})})
    mm = pd.concat([rda("MMSE")[["PTID", "VISDATE", "MMSCORE"]], new("MMSE", ["PTID", "VISDATE", "MMSCORE"])])
    mm = pd.DataFrame({"subject_id": mm.PTID.astype(str), "date": cm.dt(mm.VISDATE),
                       "mmse": pd.to_numeric(mm.MMSCORE, errors="coerce")})
    cdr = pd.concat([rda("CDR")[["PTID", "VISDATE", "CDRSB", "CDGLOBAL"]],
                     new("CDR", ["PTID", "VISDATE", "CDRSB", "CDGLOBAL"])])
    cdr = pd.DataFrame({"subject_id": cdr.PTID.astype(str), "date": cm.dt(cdr.VISDATE),
                        "cdr_sb": pd.to_numeric(cdr.CDRSB, errors="coerce"),
                        "cdr_global": pd.to_numeric(cdr.CDGLOBAL, errors="coerce")})
    adas = pd.concat([rda("ADAS")[["PTID", "VISDATE", "TOTAL13"]],
                      pd.read_csv(STUDY / "ADAS_12Jul2026.csv", usecols=["PTID", "VISDATE", "TOTAL13"], low_memory=False)])
    adas = pd.DataFrame({"subject_id": adas.PTID.astype(str), "date": cm.dt(adas.VISDATE),
                         "adas_cog13": pd.to_numeric(adas.TOTAL13, errors="coerce")})
    # one table per measure; de-duplicate (subject, date) within a measure as the earlier builder did
    parts = []
    for d, cols in ((dx, ["diagnosis"]), (mm, ["mmse"]), (cdr, ["cdr_sb", "cdr_global"]), (adas, ["adas_cog13"])):
        d = d[d.subject_id.isin(subject_ids)].dropna(subset=["date"]).dropna(subset=cols, how="all")
        parts.append(d.drop_duplicates(["subject_id", "date"]))
    visits = pd.concat(parts, ignore_index=True)

    dem = rda("PTDEMOG")[["PTID", "PTGENDER", "PTDOB", "PTDOBYY", "PTEDUCAT"]].copy()
    dem["PTEDUCAT"] = pd.to_numeric(dem.PTEDUCAT, errors="coerce").where(lambda s: s.between(0, 30))
    dem["dob"] = cm.dt(dem.PTDOB)
    yy = pd.to_numeric(dem.PTDOBYY, errors="coerce")
    dem["dob"] = dem.dob.fillna(pd.to_datetime(yy.astype("Int64").astype(str) + "-07-01", errors="coerce"))
    dem = dem.sort_values("PTID").groupby("PTID").agg(
        sex=("PTGENDER", lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan),
        dob=("dob", "first"), education_years=("PTEDUCAT", "max"))
    sexmap = {1: "Male", 2: "Female", "1": "Male", "2": "Female", "Male": "Male", "Female": "Female"}
    dem["sex"] = dem.sex.map(lambda s: sexmap.get(s, sexmap.get(str(s).split(".")[0], np.nan)))
    ap = pd.concat([rda("APOERES")[["PTID", "GENOTYPE"]], new("APOERES", ["PTID", "GENOTYPE"])]).dropna()
    ap = ap[ap.GENOTYPE.astype(str).str.match(r"^\d/\d$")]
    ap["apoe4_count"] = ap.GENOTYPE.astype(str).str.count("4")
    ap = ap.drop_duplicates("PTID").set_index("PTID").apoe4_count
    demo = dem.join(ap, how="outer").reset_index().rename(columns={"index": "subject_id", "PTID": "subject_id"})
    demo["subject_id"] = demo.subject_id.astype(str)
    demo = demo[demo.subject_id.isin(subject_ids)]
    return {"visits": visits, "demo": demo[["subject_id", "sex", "education_years", "apoe4_count", "dob"]]}
