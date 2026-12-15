#!/usr/bin/env python3
"""Fig 3 phase A: shared machinery for the harmonised one-row-per-person cohort tables.

Same conventions as the earlier ADNI table builder (build_adni_d_table.py, the source of dictionary c1d1559108a5), extended
to every cohort and every tracer:
  People   : frozen role registry (sha256 checked), one cohort, the requested roles (phase A: D only).
  Scans    : 2026-11-07 clean PET manifest; baseline (earliest) scan per tracer FAMILY with a usable regional SUVR CSV;
             the tracer of that scan is recorded (amyloid_tracer / tau_tracer). FDG is one tracer.
  Imaging  : the manifest's MNI152 1 mm SUVR image (tracer-family reference region as recorded in the manifest) and the
             FastSurfer DKT+aseg label map of the matched T1 in MNI space (same run folder as the source CSV's
             aseg path; the per-scan regional CSVs were not migrated to the analysis cluster, so the regional means are recomputed
             from the images: voxel-weighted bilateral means over finite voxels); composites and ROIs exactly as
             build_adni_d_table.
             Hippocampal / brain-mask volume: voxel counts of the FastSurfer DKT+aseg label map of the matched T1 in MNI152
             1 mm space (native FastSurfer stats were not migrated to the analysis cluster); see VOLUME_NOTE.
  Anchor   : baseline amyloid scan date, else baseline tau, else baseline FDG.
  Labels   : cohort adapter (labels_<cohort>.py, interface below); nearest assessment within +-365 d of the anchor;
             slopes from all visits from anchor - 180 d on (>= 2 visits spanning >= 1 y); progression = any later
             diagnosis (>= 182 d after the anchor) worse than the anchor diagnosis.

Label adapter interface (scripts/harmonise/labels_<cohort>.py)
  COHORT = "<dataset name as in the manifest / registry>"
  NOTES  = [str, ...]                      source files and coding decisions (copied into provenance)
  def load(subject_ids: set[str]) -> dict  with two DataFrames
     "visits": one row per assessment; columns subject_id (manifest form), date (datetime64 on the SAME time axis as
               the manifest study_date of this cohort), diagnosis ('CN' | 'MCI' | 'Dementia' | 'EXCLUDED' (assessed, not
               CN / MCI / AD-spectrum dementia) | NaN), mmse (0-30),
               cdr_sb (0-18), cdr_global (0, 0.5, 1, 2, 3), adas_cog13 (0-85); a measure the cohort lacks is all-NaN.
     "demo"  : one row per subject_id; columns subject_id, sex ('Male' | 'Female'), education_years (0-30),
               apoe4_count (0, 1, 2), dob (datetime64 on the manifest time axis, or NaT -> age from the birth date
               implied by the scan CSV 'Age' of all the person's scans); optional apoe4_carrier (0 / 1) where only
               carrier status is released (used when apoe4_count is missing).
  Rows of people outside subject_ids are dropped by the adapter. Adapters never print rows or identifiers.

DUA: individual-level outputs are written only under fig3/data/ (local disk). Nothing here prints a row, an
identifier or a value of one person; summaries are counts, missingness and distribution summaries.
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]                       # fig3/
sys.path.insert(0, str(ROOT / "_pylib"))                         # pyreadr, openpyxl (project-local, ana env untouched)
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
from paths import resolve  # noqa: E402

DATA = ROOT / "data"
REG = resolve("/path/to/shared/registry/role_registry.csv")
REG_SHA = "85410cc26f4e7fa93a269f19584fa26139aa94b5447be80a17d210702784572e"
MAN = resolve("/path/to/manifests/pet_suvr_mean_clean.csv")
STUDY = resolve("/path/to/ADdatasets/studydata")
DATASETS = resolve("/path/to/ADdatasets")
TOL = 365
EPOCH_IS_MISSING = {"A4LEARN"}
FAM = {"AV45": "amy", "FBB": "amy", "PIB": "amy", "FMM": "amy", "NAV4694": "amy",
       "AV1451": "tau", "MK6240": "tau", "PI2620": "tau", "FDG": "fdg"}
FAMNAME = {"amy": "amyloid", "tau": "tau", "fdg": "FDG"}
VOLUME_NOTE = ("Volumes are voxel counts (1 mm^3) of the FastSurfer DKT+aseg map of the matched T1 in MNI152 space. "
               "Absolute volumes are therefore scaled by the MRI-to-MNI registration (approximately head-size "
               "normalised); the hippocampus / brain-mask ratio is invariant to a global (affine) scaling.")

# ---- FreeSurfer DKT / aseg label ids (lh = 1000+, rh = 2000+ for cortex), copied from build_adni_d_table.py
CTX = dict(caudalanteriorcingulate=2, caudalmiddlefrontal=3, cuneus=5, entorhinal=6, fusiform=7, inferiorparietal=8,
           inferiortemporal=9, isthmuscingulate=10, lateraloccipital=11, lateralorbitofrontal=12, lingual=13,
           medialorbitofrontal=14, middletemporal=15, parahippocampal=16, paracentral=17, parsopercularis=18,
           parsorbitalis=19, parstriangularis=20, pericalcarine=21, postcentral=22, posteriorcingulate=23,
           precentral=24, precuneus=25, rostralanteriorcingulate=26, rostralmiddlefrontal=27, superiorfrontal=28,
           superiorparietal=29, superiortemporal=30, supramarginal=31, transversetemporal=34, insula=35)
SUB = dict(hippocampus=(17, 53), amygdala=(18, 54))


def labels(*names):
    out = []
    for n in names:
        out += list(SUB[n]) if n in SUB else [1000 + CTX[n], 2000 + CTX[n]]
    return out


COMPOSITE = {
    "amy": labels("caudalmiddlefrontal", "lateralorbitofrontal", "medialorbitofrontal", "parsopercularis",
                  "parsorbitalis", "parstriangularis", "rostralmiddlefrontal", "superiorfrontal",
                  "caudalanteriorcingulate", "isthmuscingulate", "posteriorcingulate", "rostralanteriorcingulate",
                  "inferiorparietal", "precuneus", "superiorparietal", "supramarginal", "middletemporal",
                  "superiortemporal"),
    "tau": labels("entorhinal", "amygdala", "parahippocampal", "fusiform", "inferiortemporal", "middletemporal"),
    "fdg": labels("inferiorparietal", "posteriorcingulate", "isthmuscingulate", "inferiortemporal"),
}
ROIS = {
    "amy": ["precuneus", "posteriorcingulate", "isthmuscingulate", "medialorbitofrontal", "superiorfrontal",
            "inferiorparietal", "middletemporal", "lateraloccipital"],
    "tau": ["entorhinal", "parahippocampal", "amygdala", "hippocampus", "fusiform", "inferiortemporal", "precuneus",
            "lateraloccipital"],
    "fdg": ["posteriorcingulate", "isthmuscingulate", "precuneus", "inferiorparietal", "inferiortemporal",
            "superiorfrontal"],
}


# ----------------------------------------------------------------------------------------------- small helpers
def dt(x):
    return pd.to_datetime(x, errors="coerce", format="mixed")


def norm_image_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lstrip("I").str.replace(r"\.0$", "", regex=True)


def check_registry() -> str:
    h = hashlib.sha256(REG.read_bytes()).hexdigest()
    assert h == REG_SHA, f"registry sha256 mismatch: {h}"
    return h


def people(cohort: str, roles=("D",)) -> set[str]:
    """Manifest subject_id strings of the people of one cohort with one of the given roles."""
    check_registry()
    reg = pd.read_csv(REG)
    p = reg.loc[(reg.dataset == cohort) & reg.role.isin(roles), "person"]
    return {x.split("::", 1)[1] for x in p}


# ----------------------------------------------------------------------------------------------- imaging
# scan description keywords per PET family: a scan whose description names another family's tracer and not its own is
# excluded (POINTER 'FDG' series are dynamic FBB / MK6240 acquisitions whose DICOM radiopharmaceutical field says FDG)
import re  # noqa: E402
FAM_KW = {"amy": re.compile(r"AV-?45|florbetapir|amyvid|FBB|florbetaben|neuraceq|\bPI-?B\b|PiB|FMM|flutemet|vizamyl|"
                            r"NAV-?4694|AZD", re.I),
          "tau": re.compile(r"AV-?1451|\bFTP\b|flortaucipir|T807|MK-?6240|\bM62|PI-?2620", re.I),
          "fdg": re.compile(r"FDG|fluorodeoxy", re.I)}
NEEDED = sorted(set(sum(COMPOSITE.values(), [])) | {l for fam in ROIS for r in ROIS[fam] for l in labels(r)})


def dkt_path(aseg_path):
    """The source CSV records <run>/<run>_aseg.auto_noCCseg_MNI152_1mm.nii.gz (not migrated to the analysis cluster); the same run
    folder holds <run>_aparc.DKTatlas+aseg.deep_MNI152_1mm.nii.gz (DKT cortex + aseg), which is the label map used."""
    if not isinstance(aseg_path, str) or not aseg_path:
        return np.nan
    p = Path(aseg_path)
    q = resolve(str(p.parent / f"{p.parent.name}_aparc.DKTatlas+aseg.deep_MNI152_1mm.nii.gz"))
    return str(q) if q.exists() else np.nan


def scan_features(args):
    """Regional SUVR (voxel-weighted bilateral means over DKT+aseg labels) of one MNI-space SUVR image, plus the
    hippocampus and brain-mask voxel volumes of the label map. None if anything is unusable."""
    import nibabel as nib
    fam, suvr, dkt = args
    try:
        si = nib.load(str(suvr))
        li = nib.load(str(dkt))
        x = np.asanyarray(si.dataobj, dtype=np.float32)
        lab = np.asanyarray(li.dataobj).astype(np.int32)
    except Exception:
        return None
    if x.ndim == 4:
        x = x[..., 0]
    if x.shape != lab.shape:
        return None
    ok = np.isfinite(x)
    lab_ok = np.where(ok, lab, 0).ravel()
    n = np.bincount(lab_ok, minlength=3000)
    sm = np.bincount(lab_ok, weights=np.where(ok, x, 0).ravel(), minlength=3000)

    def wm(ids):
        ids = [i for i in ids if i < len(n)]
        tot = n[ids].sum()
        return float(sm[ids].sum() / tot) if tot >= 50 else np.nan

    f = {f"{fam}_composite": wm(COMPOSITE[fam])}
    for roi in ROIS[fam]:
        f[f"{fam}_{roi}"] = wm(labels(roi))
    if not np.isfinite(f[f"{fam}_composite"]):
        return None
    vox = float(abs(np.linalg.det(li.affine[:3, :3])))
    nl = np.bincount(lab.ravel(), minlength=3000)
    f["_hip"] = float(nl[17] + nl[53]) * vox
    f["_brain"] = float(nl[1:].sum()) * vox
    return f


def scans(cohort: str, sids: set[str], date_fn=None) -> pd.DataFrame:
    """Manifest scans of the given people: SUVR image, DKT label map of the matched MRI, scan-CSV age / sex."""
    m = pd.read_csv(MAN, low_memory=False, usecols=["dataset", "tracer", "subject_id", "image_id", "study_date",
                                                     "source_csv", "path"])
    m = m[(m.dataset == cohort) & m.tracer.isin(FAM)].copy()
    m["subject_id"] = m.subject_id.astype(str)
    m = m[m.subject_id.isin(sids)].copy()
    m["image_id"] = norm_image_id(m.image_id)
    m["date"] = dt(m.study_date)
    if date_fn is not None:                   # cohorts without manifest dates (HABS_MK): adapter-supplied pseudo-dates
        m["date"] = m.date.fillna(m.image_id.map(date_fn(sids)))
    if cohort in EPOCH_IS_MISSING:            # year-only cohort: 1970-01-01 means the scan year is missing
        m.loc[m.date == pd.Timestamp("1970-01-01"), "date"] = pd.NaT
    src = []
    for s in m.source_csv.unique():
        c = pd.read_csv(resolve(s), low_memory=False)
        c["image_id"] = norm_image_id(c["Image ID"])
        keep = {"FastSurfer_MNI_Aseg_Path": "aseg", "Age": "scan_age", "Sex": "scan_sex", "Time_Gap_Days": "mri_gap_days",
                "Description": "description"}
        c = c[["image_id"] + [k for k in keep if k in c]].rename(columns=keep)
        c["source_csv"] = s
        src.append(c)
    src = pd.concat(src).drop_duplicates(["source_csv", "image_id"]).set_index(["source_csv", "image_id"])
    idx = pd.MultiIndex.from_arrays([m.source_csv, m.image_id])
    for col in ("aseg", "scan_age", "scan_sex", "mri_gap_days", "description"):
        m[col] = src[col].reindex(idx).values if col in src else np.nan
    m["suvr"] = m.path.map(lambda p: str(resolve(p)) if isinstance(p, str) else np.nan)
    m["dkt"] = m.aseg.map(dkt_path)
    m["fam"] = m.tracer.map(FAM)
    desc = m.description.fillna("").astype(str)
    own = pd.Series([bool(FAM_KW[f].search(x)) for f, x in zip(m.fam, desc)], index=m.index)
    other = pd.Series([any(FAM_KW[g].search(x) for g in FAM_KW if g != f) for f, x in zip(m.fam, desc)], index=m.index)
    m["tracer_conflict"] = other & ~own
    return m


def implied_dob(m: pd.DataFrame) -> pd.Series:
    """Birth date implied by the scan-CSV 'Age' (30-105) of ALL of a person's scans: median of date - age."""
    a = pd.to_numeric(m.scan_age, errors="coerce")
    ok = a.between(30, 105) & m.date.notna()
    x = m.loc[ok, ["subject_id", "date"]].assign(
        dob=lambda d: d.date - pd.to_timedelta((a[ok] * 365.25).round(), unit="D"))
    return x.groupby("subject_id").dob.agg(lambda s: s.sort_values().iloc[len(s) // 2])


def imaging_table(cohort: str, sids: set[str], workers: int = 16, log=print, date_fn=None) -> pd.DataFrame:
    """One row per person (index subject_id): baseline scan features per family (earliest scan whose SUVR image and
    label map are usable), tracers, dates, MNI-space volumes from the anchor scan's label map, scan-CSV age."""
    m = scans(cohort, sids, date_fn)
    log(f"[{cohort}] scans with a parsed date: {int(m.date.notna().sum())} of {len(m)}")
    log(f"[{cohort}] manifest scans of these people: {len(m)}; with SUVR image + DKT label map: "
        f"{(m.suvr.notna() & m.dkt.notna()).sum()}")
    log(f"[{cohort}] scans excluded for a tracer / description conflict: "
        f"{m[m.tracer_conflict].groupby('tracer').size().to_dict()}")
    dob_scan = implied_dob(m)
    m = m[m.suvr.notna() & m.dkt.notna() & ~m.tracer_conflict].sort_values(["subject_id", "fam", "date", "image_id"]).copy()
    m["k"] = m.groupby(["subject_id", "fam"]).cumcount()
    done, feats = set(), {}
    with ProcessPoolExecutor(workers) as ex:
        for k in range(int(m.k.max()) + 1 if len(m) else 0):
            todo = m[(m.k == k) & ~pd.Series(list(zip(m.subject_id, m.fam)), index=m.index).isin(done)]
            if todo.empty:
                break
            res = list(ex.map(scan_features, zip(todo.fam, todo.suvr, todo.dkt), chunksize=4))
            for i, f in zip(todo.index, res):
                if f is not None:
                    feats[i] = f
                    done.add((m.at[i, "subject_id"], m.at[i, "fam"]))
            log(f"[{cohort}] round {k}: {len(todo)} scans tried, {sum(r is not None for r in res)} usable")
    base = m.loc[sorted(feats)].assign(feat=[feats[i] for i in sorted(feats)])
    log(f"[{cohort}] baseline scans with features: {base.fam.value_counts().to_dict()}; "
        f"tracers: {base.groupby('fam').tracer.value_counts().to_dict()}")
    rows = {}
    for _, r in base.iterrows():
        d = rows.setdefault(r.subject_id, {"subject_id": r.subject_id})
        f = dict(r.feat)
        d[f"{r.fam}_hip"], d[f"{r.fam}_brain"] = f.pop("_hip"), f.pop("_brain")
        d.update(f)
        d[f"{r.fam}_date"] = r.date
        d[f"{r.fam}_tracer"] = r.tracer
        d[f"{r.fam}_mri_gap_days"] = r.mri_gap_days
        d[f"{r.fam}_scan_age"] = r.scan_age
        d[f"{r.fam}_scan_sex"] = r.scan_sex
    t = pd.DataFrame(rows.values()).set_index("subject_id")
    for fam in ("amy", "tau", "fdg"):
        for c in ("date", "tracer", "hip", "brain", "mri_gap_days", "scan_age", "scan_sex"):
            if f"{fam}_{c}" not in t:
                t[f"{fam}_{c}"] = pd.NaT if c == "date" else np.nan
        t[f"{fam}_date"] = pd.to_datetime(t[f"{fam}_date"])
    t["anchor"] = t.amy_date.fillna(t.tau_date).fillna(t.fdg_date)
    t["anchor_fam"] = np.where(t.amy_date.notna(), "amy", np.where(t.tau_date.notna(), "tau", "fdg"))
    for fam in ("amy", "tau", "fdg"):
        t[f"{fam}_scan_years_from_anchor"] = ((t[f"{fam}_date"] - t.anchor).dt.days / 365.25).round(2)
    a = t.anchor_fam
    pick = lambda c: pd.Series(np.select([a.eq("amy"), a.eq("tau")], [t[f"amy_{c}"], t[f"tau_{c}"]], t[f"fdg_{c}"]),  # noqa: E731
                               index=t.index)
    gap = pd.to_numeric(pick("mri_gap_days"), errors="coerce").abs()
    vol_ok = gap.isna() | (gap <= TOL + 1)      # 366: cohorts with year-only dates (A4LEARN) give 366-day gaps
    t["hippocampus_volume_mm3"] = pd.to_numeric(pick("hip"), errors="coerce").where(vol_ok)
    t["brain_mask_volume_mm3"] = pd.to_numeric(pick("brain"), errors="coerce").where(vol_ok)
    t.loc[~(t.hippocampus_volume_mm3 > 0), ["hippocampus_volume_mm3", "brain_mask_volume_mm3"]] = np.nan
    t["hippocampus_icv_ratio"] = t.hippocampus_volume_mm3 / t.brain_mask_volume_mm3 * 1000
    # age: the anchor scan's own CSV 'Age' when valid (30-105); else the birth date implied by the person's other scans
    own_age = pd.to_numeric(pick("scan_age"), errors="coerce")
    implied = ((t.anchor - dob_scan.reindex(t.index)).dt.days / 365.25).round(1)
    t["scan_age"] = own_age.where(own_age.between(30, 105), implied)
    t["scan_sex"] = pick("scan_sex")
    log(f"[{cohort}] people with >= 1 baseline PET: {len(t)}; with volumes: {t.hippocampus_volume_mm3.notna().sum()}")
    return t


# ----------------------------------------------------------------------------------------------- labels
def nearest(v: pd.DataFrame, col: str, anchor: pd.Series) -> pd.Series:
    x = v[["subject_id", "date", col]].dropna().merge(anchor.rename("anchor").reset_index(), on="subject_id")
    x["gap"] = (x.date - x.anchor).dt.days.abs()
    x = x[x.gap <= TOL].sort_values(["gap", "date"]).drop_duplicates("subject_id")
    return x.set_index("subject_id")[col]


def slope(v: pd.DataFrame, col: str, anchor: pd.Series) -> dict:
    x = v[["subject_id", "date", col]].dropna().merge(anchor.rename("anchor").reset_index(), on="subject_id")
    x = x[(x.date - x.anchor).dt.days >= -180].copy()
    x["yr"] = (x.date - x.anchor).dt.days / 365.25
    res = {}
    for sid, g in x.groupby("subject_id"):
        g = g.groupby("date", as_index=False)[[col, "yr"]].mean()
        if len(g) >= 2 and g.yr.max() - g.yr.min() >= 1.0:
            res[sid] = (float(np.polyfit(g.yr, g[col], 1)[0]), float(g.yr.max()), len(g))
    return res


def add_labels(t: pd.DataFrame, lab: dict, log=print) -> pd.DataFrame:
    v, demo = lab["visits"].copy(), lab["demo"].copy()
    for c in ("diagnosis", "mmse", "cdr_sb", "cdr_global", "adas_cog13"):
        if c not in v:
            v[c] = np.nan
    v["subject_id"] = v.subject_id.astype(str)
    v["date"] = dt(v.date)
    v = v[v.subject_id.isin(t.index) & v.date.notna()]
    # range checks (out-of-range -> missing)
    rng = dict(mmse=(0, 30), cdr_sb=(0, 18), cdr_global=(0, 3), adas_cog13=(0, 85))
    for c, (lo, hi) in rng.items():
        v[c] = pd.to_numeric(v[c], errors="coerce").where(lambda s: s.between(lo, hi))
    # 'EXCLUDED' = a diagnosis was made but is not CN / MCI / AD-spectrum dementia (adapter-coded). It is kept while
    # picking the nearest visit (so a farther visit cannot stand in for it) and set to missing afterwards.
    v.loc[~v.diagnosis.isin(["CN", "MCI", "Dementia", "EXCLUDED"]), "diagnosis"] = np.nan
    anchor = t.anchor
    order = {"CN": 0, "MCI": 1, "Dementia": 2}
    t["diagnosis"] = nearest(v, "diagnosis", anchor).reindex(t.index).replace("EXCLUDED", np.nan)
    for c in ("mmse", "cdr_sb", "cdr_global", "adas_cog13"):
        t[c] = nearest(v, c, anchor).reindex(t.index)
    for c in ("mmse", "cdr_sb", "adas_cog13"):
        s = slope(v, c, anchor)
        t[f"{c}_slope_per_year"] = pd.Series({k: x[0] for k, x in s.items()}, dtype=float).reindex(t.index)
        if c == "cdr_sb":
            t["followup_years"] = pd.Series({k: x[1] for k, x in s.items()}, dtype=float).reindex(t.index).round(2)
            t["n_followup_visits"] = pd.Series({k: x[2] for k, x in s.items()}, dtype=float).reindex(t.index)
    dx = v.dropna(subset=["diagnosis"]).merge(anchor.rename("anchor").reset_index(), on="subject_id")
    dx["code"] = dx.diagnosis.map(order)
    lat = dx[(dx.date - dx.anchor).dt.days >= 182]
    later = lat.groupby("subject_id").code.max().reindex(t.index)
    later_excl = lat.groupby("subject_id").diagnosis.apply(lambda s: s.eq("EXCLUDED").any()).reindex(t.index).fillna(False)
    bl = t.diagnosis.map(order)
    prog = (later > bl).astype(float)
    prog[later.isna() | bl.isna()] = np.nan
    prog[later_excl.astype(bool) & ~(later > bl)] = np.nan      # a later non-AD / undetermined diagnosis: unknown
    t["progressed_to_worse_diagnosis"] = prog
    # demographics
    demo["subject_id"] = demo.subject_id.astype(str)
    demo = demo.drop_duplicates("subject_id").set_index("subject_id").reindex(t.index)
    sex = demo.get("sex", pd.Series(np.nan, index=t.index))
    t["sex"] = sex.where(sex.isin(["Male", "Female"]))
    t["education_years"] = pd.to_numeric(demo.get("education_years"), errors="coerce").where(lambda s: s.between(0, 30))
    t["apoe4_count"] = pd.to_numeric(demo.get("apoe4_count"), errors="coerce").where(lambda s: s.isin([0, 1, 2]))
    carrier = pd.to_numeric(demo.get("apoe4_carrier", pd.Series(np.nan, index=t.index)), errors="coerce")
    t["apoe4_carrier"] = (t.apoe4_count >= 1).astype(float).where(t.apoe4_count.notna(), carrier.where(carrier.isin([0, 1])))
    dob = dt(demo.get("dob", pd.Series(pd.NaT, index=t.index)))
    age_dob = (t.anchor - dob).dt.days / 365.25
    age_scan = pd.to_numeric(t.scan_age, errors="coerce")
    t["age"] = age_dob.where(age_dob.notna(), age_scan).round(1)
    t.loc[~t.age.between(30, 105), "age"] = np.nan   # HABS-HD enrols from 30
    t["age_source"] = np.where(age_dob.notna(), "dob", np.where(age_scan.notna(), "scan_csv", "none"))
    log(f"[labels] visits {len(v)} rows for {v.subject_id.nunique()} people; age source "
        f"{pd.Series(t.age_source).value_counts().to_dict()}")
    return t


# ----------------------------------------------------------------------------------------------- output
OUT_COLS = (["person_code", "cohort", "age", "sex", "education_years", "apoe4_count", "apoe4_carrier",
             "amyloid_tracer", "amyloid_cortical_composite_suvr"] + [f"amyloid_suvr_{r}" for r in ROIS["amy"]] +
            ["tau_tracer", "tau_temporal_metaroi_suvr"] + [f"tau_suvr_{r}" for r in ROIS["tau"]] +
            ["fdg_metaroi_suvr"] + [f"fdg_suvr_{r}" for r in ROIS["fdg"]] +
            ["hippocampus_volume_mm3", "brain_mask_volume_mm3", "hippocampus_icv_ratio",
             "amyloid_scan_years_from_anchor", "tau_scan_years_from_anchor", "fdg_scan_years_from_anchor",
             "diagnosis", "mmse", "cdr_sb", "cdr_global", "adas_cog13",
             "mmse_slope_per_year", "cdr_sb_slope_per_year", "adas_cog13_slope_per_year",
             "followup_years", "n_followup_visits", "progressed_to_worse_diagnosis"])


def finalize(t: pd.DataFrame, cohort: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ren = {"amy_composite": "amyloid_cortical_composite_suvr", "tau_composite": "tau_temporal_metaroi_suvr",
           "fdg_composite": "fdg_metaroi_suvr", "amy_tracer": "amyloid_tracer", "tau_tracer": "tau_tracer",
           "amy_scan_years_from_anchor": "amyloid_scan_years_from_anchor"}
    for fam in ROIS:
        for r in ROIS[fam]:
            ren[f"{fam}_{r}"] = f"{FAMNAME[fam].lower()}_suvr_{r}"
    t = t.rename(columns=ren)
    t["cohort"] = cohort
    rng = np.random.default_rng(seed)
    t = t.iloc[rng.permutation(len(t))].copy()
    t["person_code"] = [f"{cohort}_{i:05d}" for i in range(1, len(t) + 1)]
    key = pd.DataFrame({"person_code": t.person_code, "person": [f"{cohort}::{s}" for s in t.index]})
    for c in OUT_COLS:
        if c not in t:
            t[c] = np.nan
    out = t[OUT_COLS].copy()
    for c in out.columns:
        if out[c].dtype.kind == "f" and c not in ("age", "followup_years"):
            out[c] = out[c].round(4)
    return out.reset_index(drop=True), key.reset_index(drop=True)


def summary(out: pd.DataFrame) -> str:
    """Aggregate-only description (counts, missingness, level counts, distribution summaries)."""
    lines = [f"rows {len(out)}", "non-missing per column:", out.notna().sum().to_string()]
    for c in ("diagnosis", "amyloid_tracer", "tau_tracer", "sex", "apoe4_count", "progressed_to_worse_diagnosis"):
        lines.append(f"{c}: {out[c].value_counts(dropna=False).to_dict()}")
    lines.append(out.describe().T.round(3).to_string())
    return "\n".join(lines)
