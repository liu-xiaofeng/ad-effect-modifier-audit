"""P4 extension loaders (WP4, 2026-11-20). NEW module; no snapshot file is modified.
Interface: see p4ext.py. LOADERS[cohort](subject_ids) -> {"visits", "history", "demo"}; NOTES[cohort] lists the
source and coding of every column. Linkage and time axis are exactly those of the cohort's snapshot label adapter.
Polarity: memory_score and executive_score are oriented so that HIGHER = BETTER. Timed tests are negated (seconds).
DUA: loaders never print rows, identifiers or values.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common as cm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_pylib"))
S = cm.STUDY
NOTES: dict[str, list[str]] = {}
MEASURE: dict[str, dict[str, str]] = {}      # cohort -> {column: instrument}  (written into the availability file)


def num(s, lo=None, hi=None):
    x = pd.to_numeric(s, errors="coerce")
    if lo is not None:
        x = x.where(x >= lo)
    if hi is not None:
        x = x.where(x <= hi)
    return x


def race_map(hisp: pd.Series, race: pd.Series) -> pd.Series:
    """hisp: True / False / NaN; race: one of 'White', 'Black', 'Asian', 'Other' or NaN (already harmonised)."""
    out = pd.Series(np.nan, index=race.index, dtype=object)
    out[hisp.eq(True)] = "Hispanic"
    nh = hisp.eq(False)
    out[nh & race.eq("White")] = "NH_White"
    out[nh & race.eq("Black")] = "NH_Black"
    out[nh & race.eq("Asian")] = "Asian"
    out[nh & race.eq("Other")] = "Other"
    return out


def first_valid(d: pd.DataFrame, by: str, col: str, order: str | None = None) -> pd.Series:
    d = d.dropna(subset=[col])
    if order:
        d = d.sort_values([by, order])
    return d.drop_duplicates(by).set_index(by)[col]


HTN_RX = re.compile(r"hypertens|high blood pressure|\bhtn\b|elevated blood pressure|\bhbp\b", re.I)
HTN_NOT = re.compile(r"(?:pulmonary|ocular|intraocular|intracranial|portal)\s+hypertens|white coat", re.I)
DM_RX = re.compile(r"diabet|\bt2dm\b|\biddm\b|\bniddm\b|\bdm\s*(?:ii|2|type)|\bdm\b", re.I)
DM_NOT = re.compile(r"pre-?\s?diabet|borderline diabet|gestational diabet|diabetes insipidus|family hist|mother|father|"
                    r"sister|brother", re.I)


# ======================================================================================================== ADNI
def load_adni(sids):
    import pyreadr
    R = S / "ADNI/ADNIMERGE2/data"

    def rda(n):
        return next(iter(pyreadr.read_r(str(R / f"{n}.rda")).values()))

    pt = rda("PTDEMOG")
    pt["subject_id"] = pt.PTID.astype(str)
    pt["d"] = cm.dt(pt.VISDATE)
    rid2ptid = pt.dropna(subset=["RID"]).drop_duplicates("RID").set_index("RID").subject_id
    eth = pt.PTETHCAT.astype("string")
    rc = pt.PTRACCAT.astype("string")
    B = lambda x: x.fillna(False).astype(bool).to_numpy()  # noqa: E731  (pandas NA -> False)
    pt["hisp"] = np.where(B(eth.eq("Hispanic or Latino")), 1.0, np.where(B(eth.eq("Not Hispanic or Latino")), 0.0, np.nan))
    pt["race"] = np.select([B(rc.eq("White")), B(rc.eq("Black or African American")), B(rc.eq("Asian")),
                            B(rc.notna() & ~rc.isin(["Unknown", "White", "Black or African American", "Asian"]))],
                           ["White", "Black", "Asian", "Other"], default=None)
    pt = pt[pt.subject_id.isin(sids)].copy()
    pt["race_ethnicity"] = race_map(pt.hisp, pt.race.astype(object))
    demo = first_valid(pt, "subject_id", "race_ethnicity", "d").rename("race_ethnicity").reset_index()

    uw = rda("UWNPSYCHSUM")
    uw["subject_id"] = uw.RID.map(rid2ptid)
    uw = uw[uw.subject_id.isin(sids)]
    cog = pd.DataFrame({"subject_id": uw.subject_id, "date": cm.dt(uw.EXAMDATE),
                        "memory_score": num(uw.ADNI_MEM), "executive_score": num(uw.ADNI_EF)})

    vt = rda("VITALS")
    vt = vt[vt.PTID.astype(str).isin(sids)].copy()
    w = num(vt.VSWEIGHT)
    wu = vt.VSWTUNIT.astype("string")
    kg = np.where(B(wu.eq("pounds")), w * 0.453592, np.where(B(wu.eq("kilograms")), w, np.nan))
    h = num(vt.VSHEIGHT)
    hu = vt.VSHTUNIT.astype("string")
    hm = np.where(B(hu.eq("inches")), h * 0.0254, np.where(B(hu.eq("centimeters")), h / 100,
                  np.where(h > 100, h / 100, np.where(h.between(48, 90), h * 0.0254, np.nan))))
    vt["kg"], vt["m"] = kg, hm
    vt["subject_id"] = vt.PTID.astype(str)
    ht = vt[vt.m.between(1.2, 2.2)].groupby("subject_id").m.median()
    bmi = vt.kg / vt.subject_id.map(ht) ** 2
    bmi_v = pd.DataFrame({"subject_id": vt.subject_id, "date": cm.dt(vt.VISDATE), "bmi": bmi.where(bmi.between(12, 70))})

    gd = rda("GDSCALE")
    gd = gd[gd.PTID.astype(str).isin(sids)]
    gds = pd.DataFrame({"subject_id": gd.PTID.astype(str), "date": cm.dt(gd.VISDATE), "depression_score": num(gd.GDTOTAL, 0, 15)})
    nq = rda("NPIQ")
    nq = nq[nq.PTID.astype(str).isin(sids)]
    npi = pd.DataFrame({"subject_id": nq.PTID.astype(str), "date": cm.dt(nq.VISDATE), "npiq_total": num(nq.NPISCORE, 0, 36)})
    wm = rda("UCD_WMH")
    wm = wm[wm.PTID.astype(str).isin(sids) & ~wm.STATUS.astype("string").fillna("").str.contains("BAD", case=False)]
    tcv = num(wm.CEREBRUM_TCV)
    wmh = pd.DataFrame({"subject_id": wm.PTID.astype(str), "date": cm.dt(wm.EXAMDATE), "wmh_volume_cm3": num(wm.TOTAL_WMH, 0),
                        "wmh_tcv_pct": (num(wm.TOTAL_WMH, 0) / tcv * 100).where(tcv > 0)})
    visits = pd.concat([cog, bmi_v, gds, npi, wmh], ignore_index=True)

    # history: free-text medical history (RECMHIST MHDESC, INITHEALTH IHDESC), smoking item of MEDHIST
    rm = rda("RECMHIST")[["PTID", "VISDATE", "USERDATE", "MHDESC"]].rename(columns={"MHDESC": "txt"})
    ih = rda("INITHEALTH")[["PTID", "VISDATE", "USERDATE", "IHDESC"]].rename(columns={"IHDESC": "txt"})
    mh = pd.concat([rm, ih], ignore_index=True)
    mh = mh[mh.PTID.astype(str).isin(sids)]
    txt = mh.txt.astype("string").fillna("")
    hist = pd.DataFrame({"subject_id": mh.PTID.astype(str), "date": cm.dt(mh.VISDATE).fillna(cm.dt(mh.USERDATE)),
                         "hypertension": (txt.str.contains(HTN_RX) & ~txt.str.contains(HTN_NOT)).astype(float),
                         "diabetes": (txt.str.contains(DM_RX) & ~txt.str.contains(DM_NOT)).astype(float)})
    md = rda("MEDHIST")
    md = md[md.PTID.astype(str).isin(sids)]
    sm = md.MH16SMOK.astype("string")
    smok = pd.DataFrame({"subject_id": md.PTID.astype(str), "date": cm.dt(md.VISDATE),
                         "smoking_ever": np.where(B(sm.eq("Yes")), 1.0, np.where(B(sm.eq("No")), 0.0, np.nan))})
    history = pd.concat([hist, smok], ignore_index=True)
    return {"visits": visits, "history": history, "demo": demo}


NOTES["ADNI"] = [
    "race_ethnicity: ADNIMERGE2 PTDEMOG PTETHCAT 'Hispanic or Latino' -> Hispanic; otherwise, if PTETHCAT is 'Not Hispanic or Latino', PTRACCAT White / Black or "
    "African American / Asian -> NH_White / NH_Black / Asian, any other category (incl. more than one race) -> Other; Unknown -> missing; "
    "earliest record with a valid value",
    "memory_score = UWNPSYCHSUM ADNI_MEM; executive_score = ADNI_EF (UW psychometric composites; RID -> PTID via PTDEMOG; date EXAMDATE)",
    "bmi: VITALS weight (pounds / kilograms) / (person median height)^2; height units inches / centimeters (unit missing: > 100 -> cm, "
    "48-90 -> inches); BMI kept in 12-70",
    "depression_score = GDSCALE GDTOTAL (GDS-15, 0-15); npiq_total = NPIQ NPISCORE (0-36)",
    "wmh_volume_cm3 = UCD_WMH TOTAL_WMH (UC Davis FLAIR pipeline), wmh_tcv_pct = 100 x TOTAL_WMH / CEREBRUM_TCV; STATUS 'BAD FLAIR' excluded",
    "hypertension / diabetes: TEXT-MINED from medical-history free text (RECMHIST MHDESC, INITHEALTH IHDESC) with fixed regexes "
    "(p4ext_labels.HTN_RX / DM_RX, exclusions HTN_NOT / DM_NOT); 0 = medical-history records exist but none matches. Decision D15: "
    "kept, tagged instrument_equivalent = false; vascular claims get a sensitivity analysis without ADNI",
    "smoking_ever = MEDHIST MH16SMOK (Yes / No)",
]
MEASURE["ADNI"] = {"memory_score": "ADNI_MEM composite", "executive_score": "ADNI_EF composite",
                   "depression_score": "GDS-15", "npiq_total": "NPI-Q severity sum", "wmh_volume_cm3": "UCD FLAIR WMH",
                   "hypertension": "text-mined history", "diabetes": "text-mined history", "smoking_ever": "MEDHIST"}


# ======================================================================================================== SCAN
NPI_ITEMS = ["DEL", "HALL", "AGIT", "DEPD", "ANX", "ELAT", "APA", "DISN", "IRR", "MOT", "NITE", "APP"]


def _ucd_mri(path, idcol, sids, qc_t1, qc_flair):
    hdr = pd.read_csv(path, nrows=0).columns
    th = [f"{h}-{r}-avgth" for r in ("entorhinal", "inferiortemporal", "middletemporal", "fusiform") for h in ("lh", "rh")]
    cols = [idcol, "scandt", "wmh", "cerebrumtcv", qc_t1, qc_flair] + [c for c in th if c in hdr]
    d = pd.read_csv(path, usecols=[c for c in cols if c in hdr], low_memory=False)
    d["subject_id"] = d[idcol].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    d = d[d.subject_id.isin(sids)]
    t1ok = num(d[qc_t1]).isin([1, 2]) if qc_t1 in d else True
    flok = num(d[qc_flair]).isin([1, 2]) if qc_flair in d else True
    tcv = num(d.cerebrumtcv)
    wmh = num(d.wmh, 0).where(flok)
    thick = d[[c for c in th if c in d]].apply(pd.to_numeric, errors="coerce")
    thick = thick.where((thick >= 0.5) & (thick <= 6))
    sig = thick.mean(axis=1, skipna=False).where(t1ok) if thick.shape[1] == 8 else np.nan
    return pd.DataFrame({"subject_id": d.subject_id, "date": cm.dt(d.scandt), "wmh_volume_cm3": wmh,
                         "wmh_tcv_pct": (wmh / tcv * 100).where(tcv > 0), "thickness_ad_signature_mm": sig})


def load_scan(sids):
    U = S / "NACC_SCAN_CLARiTI/uds_np_genetics_ftld_lbd/investigator_ftldlbd_nacc75.csv"
    want = ["NACCID", "VISITDATE", "NACCHISP", "NACCNIHR", "CRAFTDRE", "TRAILB", "NACCBMI", "NACCGDS", "HYPERTEN",
            "HYPERT", "DIABETES", "DIABET", "TOBAC100"] + NPI_ITEMS + [f"{i}SEV" for i in NPI_ITEMS]
    u = pd.read_csv(U, usecols=lambda c: c in set(want), low_memory=False)
    u["subject_id"] = u.NACCID.astype(str).str.strip()
    u = u[u.subject_id.isin(sids)].copy()
    u["date"] = cm.dt(u.VISITDATE)
    u = u[u.date.notna()]
    sym = pd.DataFrame({i: num(u[i]) for i in NPI_ITEMS if i in u})
    sev = pd.DataFrame({i: num(u[f"{i}SEV"]) for i in NPI_ITEMS if f"{i}SEV" in u})
    ok = sym.isin([0, 1]).all(axis=1) & (len(sym.columns) == 12)
    contrib = sev.where(sym.eq(1), 0.0)
    ok &= ~(sym.eq(1) & ~sev.isin([1, 2, 3])).any(axis=1)
    npiq = contrib.sum(axis=1).where(ok)
    visits = pd.DataFrame({"subject_id": u.subject_id, "date": u.date,
                           "memory_score": num(u.CRAFTDRE, 0, 25),
                           "executive_score": -num(u.TRAILB, 0, 300),
                           "bmi": num(u.NACCBMI, 12, 70),
                           "depression_score": num(u.NACCGDS, 0, 15),
                           "npiq_total": npiq})
    ucd = _ucd_mri(S / "NACC_SCAN_CLARiTI/UCDMRISBM_05Nov2026.csv", "naccid", sids, "3dt1_qc", "flair_qc")
    visits = pd.concat([visits, ucd], ignore_index=True)
    hy3, hy4 = num(u.get("HYPERTEN")), num(u.get("HYPERT"))
    dm3, dm4 = num(u.get("DIABETES")), num(u.get("DIABET"))
    tb = num(u.get("TOBAC100"))
    htn = np.where(hy3.isin([1, 2]) | hy4.eq(1), 1.0, np.where(hy3.eq(0) | hy4.eq(0), 0.0, np.nan))
    dm = np.where(dm3.isin([1, 2]) | dm4.isin([1, 2, 3]), 1.0, np.where(dm3.eq(0) | dm4.eq(0), 0.0, np.nan))
    history = pd.DataFrame({"subject_id": u.subject_id, "date": u.date, "hypertension": htn, "diabetes": dm,
                            "smoking_ever": np.where(tb.eq(1), 1.0, np.where(tb.eq(0), 0.0, np.nan))})
    hs, nihr = num(u.NACCHISP), num(u.NACCNIHR)
    race = pd.Series(np.select([nihr.eq(1), nihr.eq(2), nihr.eq(5), nihr.isin([3, 4, 6])], ["White", "Black", "Asian", "Other"],
                               default=None), index=u.index).replace({None: np.nan})
    hisp = pd.Series(np.where(hs.eq(1), True, np.where(hs.eq(0), False, None)), index=u.index)
    u["race_ethnicity"] = race_map(hisp, race)
    demo = first_valid(u, "subject_id", "race_ethnicity", "date").reset_index()
    return {"visits": visits, "history": history, "demo": demo}


NOTES["SCAN"] = [
    "UDS (investigator_ftldlbd_nacc75.csv), VISITDATE, linked by NACCID as the snapshot SCAN adapter",
    "race_ethnicity: NACCHISP 1 -> Hispanic; NACCHISP 0 and NACCNIHR 1 / 2 / 5 -> NH_White / NH_Black / Asian, 3 / 4 / 6 -> Other; "
    "NACCHISP 9 or NACCNIHR 99 -> missing",
    "memory_score = CRAFTDRE (Craft Story 21 delayed recall, paraphrase units 0-25; UDS v3+); executive_score = -TRAILB (seconds, 0-300; "
    "codes 995-998 missing)",
    "bmi = NACCBMI (12-70); depression_score = NACCGDS (GDS-15; 88 / -4 missing); npiq_total = sum of NPI-Q severities (DELSEV..APPSEV) over "
    "the 12 symptoms present (all 12 symptom items must be 0 / 1)",
    "hypertension: UDS v1-3 HYPERTEN 1 recent/active or 2 remote/inactive -> 1, 0 -> 0; UDS v4 HYPERT 1 -> 1, 0 -> 0 (8 / 9 / -4 missing)",
    "diabetes: DIABETES 1 / 2 -> 1, 0 -> 0; UDS v4 DIABET 1 / 2 / 3 -> 1, 0 -> 0; smoking_ever = TOBAC100 (smoked > 100 cigarettes in life)",
    "wmh_volume_cm3 / wmh_tcv_pct / thickness_ad_signature_mm: SCAN UCDMRISBM (UC Davis FreeSurfer + FLAIR pipeline), scandt; WMH needs "
    "flair_qc good / fair; thickness = mean of lh / rh entorhinal, inferior temporal, middle temporal, fusiform average thickness, needs "
    "3dt1_qc good / fair",
]
MEASURE["SCAN"] = {"memory_score": "Craft Story delayed recall", "executive_score": "-Trail Making B (s)",
                   "depression_score": "GDS-15", "npiq_total": "NPI-Q severity sum", "wmh_volume_cm3": "UCD FLAIR WMH",
                   "thickness_ad_signature_mm": "UCD FreeSurfer signature thickness", "hypertension": "UDS health history",
                   "diabetes": "UDS health history", "smoking_ever": "UDS TOBAC100"}


# ======================================================================================================== HABS_HD
def load_habs_hd(sids):
    import labels_habs_hd as hd
    sids = {str(s) for s in sids}
    tot = hd.read("totals", ["LM2_AB_TOTAL"], sids)
    tr = hd.read("trails", ["TRAILS_B_TIME"], sids)
    gd = hd.read("gds", ["GDS_TOTAL"], sids)
    ra = hd.read("rapa", ["RAPA_1_TOTAL"], sids)
    visits = pd.concat([
        pd.DataFrame({"subject_id": tot.subject_id, "date": tot.date, "memory_score": num(tot.LM2_AB_TOTAL, 0, 50)}),
        pd.DataFrame({"subject_id": tr.subject_id, "date": tr.date, "executive_score": -num(tr.TRAILS_B_TIME, 0, 300)}),
        pd.DataFrame({"subject_id": gd.subject_id, "date": gd.date, "depression_score": num(gd.GDS_TOTAL, 0, 30)}),
        pd.DataFrame({"subject_id": ra.subject_id, "date": ra.date, "physical_activity": num(ra.RAPA_1_TOTAL, 0, 7)}),
        thickness_habs_hd(sids)], ignore_index=True)
    dx = hd.read("dx", ["CDX_HYPERTENSION", "CDX_DIABETES"], sids)
    au = hd.read("audit", ["SMOKE_EVER"], sids)
    history = pd.concat([
        pd.DataFrame({"subject_id": dx.subject_id, "date": dx.date,
                      "hypertension": num(dx.CDX_HYPERTENSION).where(lambda s: s.isin([0, 1])),
                      "diabetes": num(dx.CDX_DIABETES).where(lambda s: s.isin([0, 1]))}),
        pd.DataFrame({"subject_id": au.subject_id, "date": au.date,
                      "smoking_ever": num(au.SMOKE_EVER).where(lambda s: s.isin([0, 1]))})], ignore_index=True)
    idm = hd.read("interviewdemographics", ["ETHNICITY"], sids)
    e = idm.ETHNICITY.astype("string").str.strip()
    idm["race_ethnicity"] = e.map({"Black": "NH_Black", "Hispanic": "Hispanic", "White": "NH_White"})
    demo = first_valid(idm.sort_values("VISIT_ID"), "subject_id", "race_ethnicity").reset_index()
    return {"visits": visits, "history": history, "demo": demo}


def thickness_habs_hd(sids):
    import openpyxl
    MON = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
    wb = openpyxl.load_workbook(S / "HABS_HD/HABS_HD_RP_8_CorticalThickness_ATN_MetaROI_Data_BraskieLab_20260501.xlsx",
                                read_only=True)
    parts = []
    for ws in wb.worksheets:
        if "inclusion" not in ws.title.lower():
            continue
        rows = ws.iter_rows(values_only=True)
        hdr = [str(h) for h in next(rows)]
        d = pd.DataFrame(list(rows), columns=hdr)
        if "CorticalThickness_MetaROI" not in d:
            continue
        mid = pd.to_numeric(d.Med_ID, errors="coerce")
        mo = d.MRI_month.map(lambda x: x if isinstance(x, (int, float)) else MON.get(str(x).strip()[:3].lower(), np.nan))
        mo, yr = pd.to_numeric(mo, errors="coerce"), pd.to_numeric(d.MRI_year, errors="coerce")
        ok = mid.notna() & mo.between(1, 12) & yr.between(1990, 2100)
        dt = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
        dt[ok] = pd.to_datetime(pd.DataFrame({"year": yr[ok].astype(int), "month": mo[ok].astype(int), "day": 15}))
        parts.append(pd.DataFrame({"subject_id": mid.astype("Int64").astype(str), "date": dt,
                                   "thickness_ad_signature_mm": num(d.CorticalThickness_MetaROI, 0.5, 6)}))
    t = pd.concat(parts, ignore_index=True)
    return t[t.subject_id.isin(sids)]


NOTES["HABS_HD"] = [
    "time axis and linkage as the snapshot HABS-HD adapter (MED_ID; visit date = 15th of VISIT_MONTH / VISIT_YEAR; negative sentinels missing)",
    "race_ethnicity = interviewdemographics ETHNICITY (HABS-HD recruitment group: Black -> NH_Black, Hispanic -> Hispanic, White -> NH_White)",
    "memory_score = totals LM2_AB_TOTAL (WMS Logical Memory II, stories A + B delayed recall); executive_score = -trails TRAILS_B_TIME (s)",
    "depression_score = gds GDS_TOTAL (GDS-30, 0-30: a DIFFERENT scale from the GDS-15 of ADNI / SCAN / A4 / ADNI-DOD); "
    "physical_activity = rapa RAPA_1_TOTAL (RAPA aerobic score)",
    "hypertension / diabetes = dx CDX_HYPERTENSION / CDX_DIABETES (final consensus diagnoses, 0 / 1); smoking_ever = audit SMOKE_EVER (0 / 1)",
    "thickness_ad_signature_mm = RP 8 BraskieLab CorticalThickness_MetaROI (FreeSurfer AD-signature meta-ROI thickness), all 'Inclusion' "
    "sheets; MRI date = 15th of MRI_month / MRI_year. No WMH volume is released for HABS-HD",
]
MEASURE["HABS_HD"] = {"memory_score": "Logical Memory II A+B", "executive_score": "-Trail Making B (s)",
                      "depression_score": "GDS-30", "physical_activity": "RAPA-1", "thickness_ad_signature_mm": "BraskieLab meta-ROI thickness",
                      "hypertension": "consensus dx", "diabetes": "consensus dx", "smoking_ever": "AUDIT smoking"}


# ======================================================================================================== MCSA
def load_mcsa(sids):
    cols = ["MCSA_ID", "VisitDate", "pzmemory", "pzattention", "BMI", "BDITOT", "EXWkEq12score", "HypertensionTxGS",
            "DiabetesGS", "SmokeStat", "race_bin", "ETHNICTY"]
    d = pd.read_csv(S / "MCSA/MCSA_Data_12Jul2026.csv", usecols=lambda c: c in set(cols), low_memory=False)
    d["subject_id"] = d.MCSA_ID.astype(str).str.strip()
    d = d[d.subject_id.isin(sids)].copy()
    d["date"] = cm.dt(d.VisitDate)
    d = d[d.date.notna()]
    visits = pd.DataFrame({"subject_id": d.subject_id, "date": d.date, "memory_score": num(d.pzmemory),
                           "executive_score": num(d.pzattention), "bmi": num(d.BMI, 12, 70),
                           "depression_score": num(d.BDITOT, 0, 63), "physical_activity": num(d.EXWkEq12score, 0, 21)})
    ht, dm, sm = num(d.HypertensionTxGS), num(d.DiabetesGS), num(d.SmokeStat)
    history = pd.DataFrame({"subject_id": d.subject_id, "date": d.date,
                            "hypertension": np.where(ht.isin([1, 2]), 1.0, np.where(ht.eq(0), 0.0, np.nan)),
                            "diabetes": np.where(dm.eq(1), 1.0, np.where(dm.eq(0), 0.0, np.nan)),
                            "smoking_ever": np.where(sm.isin([1, 2]), 1.0, np.where(sm.eq(0), 0.0, np.nan))})
    rb, et = num(d.race_bin), num(d.ETHNICTY)
    race = pd.Series(np.select([rb.eq(1), rb.isin([2, 3])], ["White", "Other"], default=None), index=d.index).replace({None: np.nan})
    hisp = pd.Series(np.where(et.eq(1), True, np.where(et.eq(2), False, None)), index=d.index)
    d["race_ethnicity"] = race_map(hisp, race)
    demo = first_valid(d, "subject_id", "race_ethnicity", "date").reset_index()
    return {"visits": visits, "history": history, "demo": demo}


NOTES["MCSA"] = [
    "MCSA_Data_12Jul2026.csv, VisitDate (shifted axis as the snapshot MCSA adapter)",
    "race_ethnicity: ETHNICTY 1 -> Hispanic; ETHNICTY 2 and race_bin 1 -> NH_White; race_bin 2 (non-European descent, Black and Asian "
    "NOT separable in this release) or 3 (more than one) -> Other; race_bin 4 -> missing",
    "memory_score = pzmemory (population z-scored memory domain); executive_score = pzattention (attention / executive domain: TMT-B, DSST)",
    "bmi = BMI; depression_score = BDITOT (Beck Depression Inventory-II, 0-63: a DIFFERENT instrument from the GDS used elsewhere); "
    "physical_activity = EXWkEq12score (past-year exercise score 0-21)",
    "hypertension = HypertensionTxGS 1 / 2 -> 1, 0 -> 0 (medical record review); diabetes = DiabetesGS 1 -> 1, 0 -> 0, 2 possible -> missing; "
    "smoking_ever = SmokeStat 1 former / 2 current -> 1, 0 never -> 0",
]
MEASURE["MCSA"] = {"memory_score": "MCSA memory domain z", "executive_score": "MCSA attention/executive domain z",
                   "depression_score": "BDI-II", "physical_activity": "MCSA exercise score",
                   "hypertension": "record review", "diabetes": "record review", "smoking_ever": "SmokeStat"}


# ======================================================================================================== A4LEARN
def load_a4learn(sids):
    import labels_a4learn as a4
    sids = {str(s) for s in sids}
    ref = a4.reference_dates(sids)
    reg = a4._read("REGISTRY", ["BID", "VISCODE", "EXAMDAY"])
    reg = reg[reg.BID.astype(str).isin(sids)]
    ed = reg.pivot_table(index="BID", columns="VISCODE", values="EXAMDAY", aggfunc="first").reindex(index=ref.index, columns=[1, 2, 4])
    day1 = ed[1].fillna(0.0)
    dref = pd.Series(np.where(ref.ref_visit == 2, ed[2], ed[4]), index=ref.index, dtype=float)
    dref = dref.fillna(day1 + ref.ref_visit.map(a4.FALLBACK_DAYS))
    scv1 = (ref.date + pd.to_timedelta(day1 - dref, unit="D")).rename("date")

    def tab(name, cols):
        t = a4._read(name, ["BID", "VISCODE", "DONE"] + cols)
        t = t[(t.VISCODE == 1) & (t.DONE == 1)].drop_duplicates("BID")
        t["subject_id"] = t.BID.astype(str)
        return t[t.subject_id.isin(sids)].set_index("subject_id")

    lg, vt, pw, hb = (tab("COGLOGIC", ["LDELTOTAL"]), tab("VITALS", ["STDWT", "STDHT"]),
                      tab("PSYCHWELL", ["GDTOTAL"]), tab("HABITS", ["AEROBIC", "SLEEP"]))
    ids = scv1.index
    bmi = num(vt.STDWT) / (num(vt.STDHT) / 100) ** 2
    visits = pd.DataFrame({"subject_id": ids.astype(str), "date": scv1.values,
                           "memory_score": num(lg.LDELTOTAL, 0, 25).reindex(ids).values,
                           "bmi": bmi.where(bmi.between(12, 70)).reindex(ids).values,
                           "depression_score": num(pw.GDTOTAL, 0, 15).reindex(ids).values,
                           "physical_activity": num(hb.AEROBIC, 0, 40).reindex(ids).values,
                           "sleep_hours": num(hb.SLEEP, 0, 15).reindex(ids).values})
    dm = a4._read("PTDEMOG", ["BID", "PTRACE", "PTETHNIC"])
    dm["subject_id"] = dm.BID.astype(str)
    dm = dm[dm.subject_id.isin(sids)].drop_duplicates("subject_id").copy()
    r = dm.PTRACE.astype("string").str.strip()
    race = pd.Series(np.select([r.eq("5"), r.eq("4"), r.eq("2"), r.str.contains(":").fillna(False) | r.isin(["1", "3"])],
                               ["White", "Black", "Asian", "Other"], default=None), index=dm.index).replace({None: np.nan})
    et = num(dm.PTETHNIC)
    hisp = pd.Series(np.where(et.eq(1), True, np.where(et.eq(2), False, None)), index=dm.index)
    dm["race_ethnicity"] = race_map(hisp, race)
    return {"visits": visits, "history": None, "demo": dm[["subject_id", "race_ethnicity"]]}


NOTES["A4LEARN"] = [
    "screening visit 1 only (VISCODE 1, DONE 1), dated at the SCV1 date of the snapshot A4LEARN adapter (year-only scan axis + REGISTRY EXAMDAY)",
    "race_ethnicity: PTETHNIC 1 -> Hispanic; PTETHNIC 2 and PTRACE 5 / 4 / 2 -> NH_White / NH_Black / Asian, 1 / 3 / multiple ('a:b') -> Other; "
    "6 unknown -> missing",
    "memory_score = COGLOGIC LDELTOTAL (Logical Memory delayed recall, 0-25); executive_score NOT mapped (decision D14, 2026-11-21: "
    "A4's only candidate, COGDIGIT Digit Symbol, measures processing speed, not executive function)",
    "bmi = STDWT (kg) / (STDHT (cm) / 100)^2; depression_score = PSYCHWELL GDTOTAL (GDS-15); physical_activity = HABITS AEROBIC (hours "
    "aerobic exercise per week); sleep_hours = HABITS SLEEP (hours per night)",
    "no slopes (screening only); hypertension / diabetes not available (INITHEALTH codes only body-system categories); smoking: HABITS SMOKE "
    "is current packs per day, not lifetime use -> not used",
]
MEASURE["A4LEARN"] = {"memory_score": "Logical Memory delayed",
                      "depression_score": "GDS-15", "physical_activity": "aerobic h/week", "sleep_hours": "self-report"}


# ======================================================================================================== HABS
def load_habs(sids):
    d = pd.read_csv(cm.DATASETS / "HABS/HABS_PDR3_demographics.csv", usecols=["subject_id", "np_date", "Race", "Ethnicity"])
    d["subject_id"] = d.subject_id.astype(str)
    d = d[d.subject_id.isin(sids)].copy()
    r = d.Race.astype("string").str.strip()
    race = pd.Series(np.select([r.eq("W"), r.eq("B"), r.eq("AS"), r.notna() & ~r.isin(["W", "B", "AS", "Unknown", "UNK", "NA"])],
                               ["White", "Black", "Asian", "Other"], default=None), index=d.index).replace({None: np.nan})
    e = d.Ethnicity.astype("string").str.strip()
    hisp = pd.Series(np.where(e.eq("H"), True, np.where(e.eq("NH"), False, None)), index=d.index)
    d["race_ethnicity"] = race_map(hisp, race)
    d["date"] = cm.dt(d.np_date)
    demo = first_valid(d, "subject_id", "race_ethnicity", "date").reset_index()
    return {"visits": None, "history": None, "demo": demo}


NOTES["HABS"] = [
    "race_ethnicity only: HABS_PDR3_demographics Ethnicity H -> Hispanic; NH and Race W / B / AS -> NH_White / NH_Black / Asian, other -> Other",
    "no memory composite, GDS, vascular or WMH variables in the PDR3 tables available here (ClinicalMeasures: diagnosis, CDR, MMSE only)",
]
MEASURE["HABS"] = {}


# ======================================================================================================== ADNI_DOD
def load_adni_dod(sids):
    import labels_adni_dod as ld
    rg = ld.rd("REGISTRY", ["SCRNO", "VISCODE", "EXAMDATE"])
    rg["date"] = cm.dt(rg.EXAMDATE)
    reg = rg.dropna(subset=["date"]).drop_duplicates(["subject_id", "VISCODE"]).set_index(["subject_id", "VISCODE"]).date

    def dated(d):
        k = pd.MultiIndex.from_frame(d[["subject_id", "VISCODE"]])
        d = d.assign(date=reg.reindex(k).values)
        return d[d.subject_id.isin(sids)]

    nb = dated(ld.rd("NEUROBAT", ["SCRNO", "VISCODE", "LDELTOTAL", "TRABSCOR"]))
    gd = dated(ld.rd("GDSCALE", ["SCRNO", "VISCODE", "GDTOTAL"]))
    visits = pd.concat([
        pd.DataFrame({"subject_id": nb.subject_id, "date": nb.date, "memory_score": num(nb.LDELTOTAL, 0, 25),
                      "executive_score": -num(nb.TRABSCOR, 0, 300)}),
        pd.DataFrame({"subject_id": gd.subject_id, "date": gd.date, "depression_score": num(gd.GDTOTAL, 0, 15)})],
        ignore_index=True)
    pt = ld.rd("PTDEMOG", ["SCRNO", "PTRACCAT", "PTETHCAT"])
    pt = pt[pt.subject_id.isin(sids)].copy()
    rc, et = num(pt.PTRACCAT), num(pt.PTETHCAT)
    race = pd.Series(np.select([rc.eq(5), rc.eq(4), rc.eq(2), rc.isin([1, 3, 6])], ["White", "Black", "Asian", "Other"], default=None),
                     index=pt.index).replace({None: np.nan})
    hisp = pd.Series(np.where(et.eq(1), True, np.where(et.eq(2), False, None)), index=pt.index)
    pt["race_ethnicity"] = race_map(hisp, race)
    demo = first_valid(pt, "subject_id", "race_ethnicity").reset_index()
    return {"visits": visits, "history": None, "demo": demo}


NOTES["ADNI_DOD"] = [
    "IDA tables, SCRNO, date = REGISTRY EXAMDATE of (SCRNO, VISCODE) as the snapshot ADNI-DOD adapter",
    "race_ethnicity: PTETHCAT 1 -> Hispanic; PTETHCAT 2 and PTRACCAT 5 / 4 / 2 -> NH_White / NH_Black / Asian, 1 / 3 / 6 -> Other; 7 -> missing",
    "memory_score = NEUROBAT LDELTOTAL (Logical Memory delayed, 0-25); executive_score = -TRABSCOR (Trail Making B, s); "
    "depression_score = GDSCALE GDTOTAL (GDS-15)",
    "the full NPI (not NPI-Q) is collected: npiq_total left missing (different instrument); no BMI / hypertension / diabetes / smoking items",
]
MEASURE["ADNI_DOD"] = {"memory_score": "Logical Memory delayed", "executive_score": "-Trail Making B (s)", "depression_score": "GDS-15"}


# ======================================================================================================== POINTER
def load_pointer(sids):
    ucd = _ucd_mri(S / "POINTER/UCDMRISBM_05Nov2026.csv", "pointerid", sids, "3dt1qc", "flairqc")
    return {"visits": ucd, "history": None, "demo": None}


NOTES["POINTER"] = [
    "imaging only: UCDMRISBM (UC Davis), pointerid = manifest subject_id, scandt; wmh needs flairqc good / fair; signature thickness as SCAN, "
    "needs 3dt1qc good / fair. No race / cognition / vascular tables in this release",
]
MEASURE["POINTER"] = {"wmh_volume_cm3": "UCD FLAIR WMH", "thickness_ad_signature_mm": "UCD FreeSurfer signature thickness"}

# ======================================================================================================== OASIS (E)
# Written 2026-11-21 from file HEADERS and the OASIS-3 dictionary ('OASIS3_Clinical and Psychometrics_dictionary.xlsx')
# only (decision D17). NOT run on E people before the P4 freeze. The first confirmatory run prints link / parse / code
# counts (aggregates). As in the snapshot's prereg step D0, it may fix only linkage, date parsing or code mapping, never on outcome
# values or test results.
OASIS_WMH_THRESHOLD = 0.5      # TRUENet probability maps: voxel counted as WMH when p >= 0.5 (fixed before any read)


def _code_bool(s: pd.Series, yes, no) -> pd.Series:
    """numeric or text codes -> True / False / NaN (unknown codes stay NaN)."""
    x = s.astype("string").str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[x.isin([str(v).lower() for v in yes]).fillna(False).astype(bool)] = True
    out[x.isin([str(v).lower() for v in no]).fillna(False).astype(bool)] = False
    return out


def _oasis_race(d: pd.DataFrame) -> pd.Series:
    """OASIS3_demographics. ETHNIC: NACC UDS A1 coding 0 = not Hispanic, 1 = Hispanic, 9 = unknown; text labels are
    also accepted. Race: one-hot flags WHITE / AA / ASIAN / AIAN / NHPI (1 = yes); exactly one of WHITE / AA / ASIAN ->
    that group; AIAN, NHPI or more than one flag -> Other; no flag -> the text column 'race' (white / black or african /
    asian / other). The dictionary gives no codes for these columns, so the mapping is checked by the post-freeze
    integrity counts (code-mapping fixes only)."""
    hisp = _code_bool(d.ETHNIC, yes=[1, "1", "1.0", "hispanic", "hispanic or latino", "yes"],
                      no=[0, "0", "0.0", "non-hispanic", "not hispanic", "not hispanic or latino", "no"])
    flag = {c: pd.to_numeric(d[c], errors="coerce").eq(1) for c in ("WHITE", "AA", "ASIAN", "AIAN", "NHPI") if c in d}
    nflag = sum(f.astype(int) for f in flag.values()) if flag else pd.Series(0, index=d.index)
    race = pd.Series(np.nan, index=d.index, dtype=object)
    one = nflag.eq(1)
    for c, lab in (("WHITE", "White"), ("AA", "Black"), ("ASIAN", "Asian"), ("AIAN", "Other"), ("NHPI", "Other")):
        if c in flag:
            race[one & flag[c]] = lab
    race[nflag.ge(2)] = "Other"
    txt = d.race.astype("string").str.lower() if "race" in d else pd.Series(pd.NA, index=d.index, dtype="string")
    none = nflag.eq(0)
    for rx, lab in ((r"white|caucasian", "White"), (r"black|african", "Black"), (r"asian", "Asian"),
                    (r"indian|alaska|hawai|pacific|more than one|multi|other", "Other")):
        m = none & race.isna() & txt.str.contains(rx).fillna(False).astype(bool)
        race[m] = lab
    return race_map(hisp, race)


def _truenet_wmh(sids, base):
    """WMH volume (cm3) per MR session from truenet_oasis3/<OASISID>_MR_d<day>_anat<k>_pmap.nii.gz: voxels with
    p >= OASIS_WMH_THRESHOLD x voxel volume; one map per session (lowest anat index); date = base + day."""
    import nibabel as nib
    rx = re.compile(r"^(OAS3\d+)_MR_d(\d+)_anat(\d+)_pmap\.nii(\.gz)?$")
    rows = []
    for f in sorted((S / "OASIS/truenet_oasis3").iterdir()):
        m = rx.match(f.name)
        if not m or m.group(1) not in sids or m.group(1) not in base.index:
            continue
        rows.append((m.group(1), int(m.group(2)), int(m.group(3)), f))
    if not rows:
        return pd.DataFrame(columns=["subject_id", "date", "wmh_volume_cm3"])
    t = pd.DataFrame(rows, columns=["subject_id", "day", "anat", "path"]).sort_values(["subject_id", "day", "anat"])
    t = t.drop_duplicates(["subject_id", "day"])
    vol = []
    for pth in t.path:
        try:
            im = nib.load(str(pth))
            x = np.asanyarray(im.dataobj, dtype=np.float32)
            vox = float(abs(np.linalg.det(im.affine[:3, :3])))
            vol.append(float((x >= OASIS_WMH_THRESHOLD).sum()) * vox / 1000.0)
        except Exception:
            vol.append(np.nan)
    t["date"] = t.subject_id.map(base) + pd.to_timedelta(t.day, unit="D")
    return pd.DataFrame({"subject_id": t.subject_id, "date": t.date, "wmh_volume_cm3": vol})


def load_oasis(sids):
    import labels_oasis as lo
    ids = {str(s) for s in sids}
    base = lo._bases(ids)                                       # same per-person time base as the snapshot OASIS adapter
    c1 = lo._uds("UDSc1_cognitive_assessments", ["MEMUNITS", "trailb", "tmb"], base)
    gd = lo._uds("UDSb6_gds", ["GDS", "NOGDS"], base)
    nq = lo._uds("UDSb5_npiq", NPI_ITEMS + [f"{i}SEV" for i in NPI_ITEMS], base)
    a5 = lo._uds("UDSa5_health_history", ["HYPERTEN", "DIABETES", "TOBAC100"], base)
    b1 = lo._uds("UDSb1_physical_eval", ["WEIGHT", "HEIGHT"], base)
    tb = num(c1.trailb, 0, 300)
    tb = tb.where(tb.notna(), num(c1.tmb, 0, 300))
    sym = pd.DataFrame({i: num(nq[i]) for i in NPI_ITEMS})
    sev = pd.DataFrame({i: num(nq[f"{i}SEV"]) for i in NPI_ITEMS})
    ok = sym.isin([0, 1]).all(axis=1) & ~(sym.eq(1) & ~sev.isin([1, 2, 3])).any(axis=1)
    npiq = sev.where(sym.eq(1), 0.0).sum(axis=1).where(ok)
    gds = num(gd.GDS, 0, 15).where(~num(gd.NOGDS).eq(1))
    w, h = num(b1.WEIGHT, 70, 450), num(b1.HEIGHT, 48, 84)    # lbs (888 = not assessed), inches (88.8 = not assessed)
    ht = h.groupby(b1.subject_id).median()
    bmi = 703.0 * w / b1.subject_id.map(ht) ** 2
    visits = pd.concat([
        pd.DataFrame({"subject_id": c1.subject_id, "date": c1.date, "memory_score": num(c1.MEMUNITS, 0, 25),
                      "executive_score": -tb}),
        pd.DataFrame({"subject_id": gd.subject_id, "date": gd.date, "depression_score": gds}),
        pd.DataFrame({"subject_id": nq.subject_id, "date": nq.date, "npiq_total": npiq}),
        pd.DataFrame({"subject_id": b1.subject_id, "date": b1.date, "bmi": bmi.where(bmi.between(12, 70))}),
        _truenet_wmh(ids, base)], ignore_index=True)
    hy, dm, sm = num(a5.HYPERTEN), num(a5.DIABETES), num(a5.TOBAC100)
    history = pd.DataFrame({"subject_id": a5.subject_id, "date": a5.date,
                            "hypertension": np.where(hy.isin([1, 2]), 1.0, np.where(hy.eq(0), 0.0, np.nan)),
                            "diabetes": np.where(dm.isin([1, 2]), 1.0, np.where(dm.eq(0), 0.0, np.nan)),
                            "smoking_ever": np.where(sm.eq(1), 1.0, np.where(sm.eq(0), 0.0, np.nan))})
    dem = pd.read_csv(S / "OASIS/OASIS3_demographics.csv", low_memory=False,
                      usecols=lambda c: c in {"OASISID", "race", "ETHNIC", "WHITE", "AA", "ASIAN", "AIAN", "NHPI", "EDUC", "APOE"})
    dem["subject_id"] = dem.OASISID.astype(str)
    dem = dem[dem.subject_id.isin(ids)].drop_duplicates("subject_id").copy()
    dem["race_ethnicity"] = _oasis_race(dem)
    dem["education_years"] = num(dem.EDUC, 0, 30)                       # years; NACC 99 = unknown -> missing
    dem["apoe4_count"] = _apoe4_count(dem.APOE)
    dem["apoe4_carrier"] = (dem.apoe4_count >= 1).astype(float).where(dem.apoe4_count.notna())
    return {"visits": visits, "history": history,
            "demo": dem[["subject_id", "race_ethnicity", "education_years", "apoe4_count", "apoe4_carrier"]]}


def _apoe4_count(s: pd.Series) -> pd.Series:
    """APOE genotype -> number of e4 alleles. The OASIS-3 dictionary gives no coding; accepted forms are two allele
    digits in {2, 3, 4} with optional separators / 'e' prefixes ('34', '3/4', 'E3/E4', 'e3e4', '34.0'). Anything else
    -> missing (post-freeze integrity counts may fix the code mapping only, D23a by analogy)."""
    x = s.astype("string").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
    g = x.str.extract(r"^E?([234])\s*[/,-]?\s*E?([234])$")
    ok = g[0].notna() & g[1].notna()
    cnt = (g[0].eq("4").astype(float) + g[1].eq("4").astype(float)).where(ok)
    return cnt.astype(float)


NOTES["OASIS"] = [
    "E cohort; written from headers and the OASIS-3 clinical / psychometrics dictionary only (D17); never run before the P4 freeze",
    "time axis and linkage as the snapshot OASIS adapter: OASISID; UDS visit date = per-person base (manifest date - PET session day) + "
    "days_to_visit",
    "race_ethnicity: OASIS3_demographics ETHNIC (NACC A1: 0 not Hispanic, 1 Hispanic, 9 unknown) and one-hot WHITE / AA / ASIAN / "
    "AIAN / NHPI (text 'race' as fallback); codes NOT documented in the dictionary -> verified by post-freeze integrity counts",
    "memory_score = UDSc1 MEMUNITS (Logical Memory IIA delayed, 0-25; dictionary 'High score = good'); craftdre (Craft Story, UDS3) and "
    "lmdelay (WMS-III LM II, 0-50) NOT used, so that one instrument is used within the cohort",
    "executive_score = -(Trail Making B seconds): UDS 'trailb', else the Knight battery 'tmb' (same test); 0-300 s",
    "depression_score = UDSb6 GDS (GDS-15, 0-15), missing when NOGDS = 1; npiq_total = NPI-Q severity sum (UDSb5; rule as SCAN)",
    "bmi = 703 x WEIGHT (lbs) / (person median HEIGHT (inches))^2 (UDSb1; 888 / 88.8 = not assessed)",
    "hypertension / diabetes = UDSa5 HYPERTEN / DIABETES 1 recent/active or 2 remote/inactive -> 1, 0 -> 0, 9 -> missing; "
    "smoking_ever = TOBAC100 (1 / 0, 9 missing)",
    "education_years = OASIS3_demographics EDUC (0-30 years; 99 unknown -> missing); apoe4_count = number of e4 alleles in "
    "OASIS3_demographics APOE (genotype digits, e.g. 34 -> 1), apoe4_carrier = count >= 1 (D23d). The dictionary documents neither "
    "column: the code mapping is verified by the post-freeze integrity counts. These fill the base columns, which the snapshot OASIS "
    "adapter leaves missing, via p4ext.merge_base_ext (base value wins where present)",
    f"wmh_volume_cm3 = TRUENet probability map (truenet_oasis3), voxels with p >= {OASIS_WMH_THRESHOLD} (native-space voxel volume), one "
    "map per MR session (lowest anat index); wmh_tcv_pct NOT computed (no cranial volume in the same space and session linkage)",
]
MEASURE["OASIS"] = {"education_years": "demographics EDUC", "apoe4_count": "demographics APOE genotype",
                    "memory_score": "Logical Memory IIA delayed", "executive_score": "-Trail Making B (s)",
                    "depression_score": "GDS-15", "npiq_total": "NPI-Q severity sum", "wmh_volume_cm3": "TRUENet WMH (p >= 0.5)",
                    "hypertension": "UDS health history", "diabetes": "UDS health history", "smoking_ever": "UDS TOBAC100"}


# ======================================================================================================== AIBL (E)
def load_aibl(sids):
    import labels_aibl as la
    ids = {str(s) for s in sids}
    mm = la.rd("mmse", ["RID", "VISCODE", "EXAMDATE"])
    cdr = la.rd("cdr", ["RID", "VISCODE", "EXAMDATE"])
    for d in (mm, cdr):
        d["date"] = cm.dt(d.EXAMDATE)
    vdate = pd.concat([mm[["subject_id", "VISCODE", "date"]], cdr[["subject_id", "VISCODE", "date"]]]).dropna()
    vdate = vdate.drop_duplicates(["subject_id", "VISCODE"]).set_index(["subject_id", "VISCODE"]).date
    nb = la.rd("neurobat", ["RID", "VISCODE", "EXAMDATE", "LDELTOTAL"])
    nb["date"] = cm.dt(nb.EXAMDATE)
    nb["date"] = nb.date.where(nb.date.notna(), pd.MultiIndex.from_arrays([nb.subject_id, nb.VISCODE]).map(
        lambda k: vdate.get(k, pd.NaT)))
    nb = nb[nb.subject_id.isin(ids)]
    visits = pd.DataFrame({"subject_id": nb.subject_id, "date": nb.date, "memory_score": num(nb.LDELTOTAL, 0, 25)})
    mh = la.rd("medhist", ["RID", "VISCODE", "MH16SMOK"])
    mh = mh[mh.subject_id.isin(ids)]
    sm = num(mh.MH16SMOK)
    history = pd.DataFrame({"subject_id": mh.subject_id,
                            "date": pd.MultiIndex.from_arrays([mh.subject_id, mh.VISCODE]).map(lambda k: vdate.get(k, pd.NaT)),
                            "smoking_ever": np.where(sm.eq(1), 1.0, np.where(sm.eq(0), 0.0, np.nan))})
    return {"visits": visits, "history": history, "demo": None}


NOTES["AIBL"] = [
    "E cohort; written from headers (Data_extract_3.3.0) and ADNI-style coding conventions only (no AIBL dictionary in the release "
    "folder; D17); never run before the P4 freeze",
    "linkage RID; dates: neurobat EXAMDATE, else the (RID, VISCODE) date of mmse / cdr (as the snapshot AIBL adapter)",
    "memory_score = neurobat LDELTOTAL (Logical Memory delayed, 0-25); smoking_ever = medhist MH16SMOK (ADNI coding 1 yes / 0 no; "
    "dated by the visit date of the same VISCODE)",
    "not available in this release: race / ethnicity, executive tests, depression scales, NPI-Q, hypertension / diabetes as coded "
    "items (medhist has only body-system categories MH4CARD / MH9ENDO), BMI, WMH",
]
MEASURE["AIBL"] = {"memory_score": "Logical Memory delayed", "smoking_ever": "medhist MH16SMOK"}

LOADERS = {"ADNI": load_adni, "SCAN": load_scan, "HABS_HD": load_habs_hd, "MCSA": load_mcsa, "A4LEARN": load_a4learn,
           "HABS": load_habs, "ADNI_DOD": load_adni_dod, "POINTER": load_pointer, "OASIS": load_oasis, "AIBL": load_aibl}

# Decision D13 / D15 at COLUMN level (concept-level tags live in grammar/concept_columns_P4.json, WP5).
# True = same instrument / pipeline in every cohort that has the column.
COLUMN_INSTRUMENT_EQUIVALENT = {
    "race_ethnicity": True, "education_years": True, "apoe4_count": True, "apoe4_carrier": True,
    "memory_score": False, "memory_score_slope_per_year": False, "executive_score": False,
    "executive_score_slope_per_year": False,
    "hypertension": False, "diabetes": False, "smoking_ever": False, "bmi": False,
    "depression_score": False, "npiq_total": False, "physical_activity": False, "sleep_hours": False,
    "wmh_volume_cm3": False, "wmh_tcv_pct": False, "thickness_ad_signature_mm": False,
    "cortical_gm_volume_mm3": True, "cortical_gm_icv_ratio": True, "ad_signature_volume_mm3": True,
    "ad_signature_icv_ratio": True, "entorhinal_volume_mm3": True, "amygdala_volume_mm3": True,
    "lateral_ventricle_volume_mm3": True, "lateral_ventricle_icv_ratio": True,
    "hippocampus_icv_ratio_slope_per_year": True,
    "amyloid_composite_suvr_slope_per_year": True, "tau_metaroi_suvr_slope_per_year": True,
    "fdg_metaroi_suvr_slope_per_year": True,
}
