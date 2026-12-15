"""P4 extension columns (WP4, 2026-11-20). NEW module; no snapshot file is modified.

The base one-row-per-person table (common.OUT_COLS) is built exactly as in the snapshot. P4 needs extra variables, so it adds a
second table <cohort>_p4ext.csv keyed by the same person_code. Its columns are computed on the same people and the
same anchor scan as the base table.

Extension sources
  1. Label-map volumes: regional volumes from the FastSurfer DKT+aseg label map of the anchor scan's matched T1 in
     MNI152 1 mm space. This is the same map, the same voxel-count convention and the same MRI-PET gap rule as
     hippocampus_volume_mm3 (a volume is set only where the base hippocampus volume is set). The map path of each
     baseline scan is recorded by wrapping common.scan_features. The wrapper changes no feature value.
  2. Longitudinal label-map volume: hippocampus / brain-mask ratio slope per year, from every distinct label map of
     the person's PET scans with |PET-MRI gap| <= 90 d. Needs >= 2 maps spanning >= 1 y; the PET date is used as the
     MRI date (error <= 90 d).
  3. Cohort clinical and imaging releases, read by the loaders in p4ext_labels.py. Each loader returns:
       visits : subject_id, date, visit-level measures. Value nearest the anchor within +-365 d (common.TOL).
                memory_score and executive_score also get slopes (common.slope: >= 2 visits spanning >= 1 y).
       history: subject_id, date, hypertension / diabetes / smoking_ever (0 / 1). History-by-anchor rule:
                1 if any record dated <= anchor + 365 d says 1; 0 if valid records exist up to then and none says 1;
                otherwise missing.
       demo   : subject_id, race_ethnicity (NH_White | NH_Black | Hispanic | Asian | Other; unknown -> missing).
DUA: nothing here prints a row, an identifier or one person's value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as cm

_ORIG_SCAN_FEATURES = cm.scan_features

VISIT_MEASURES = ["memory_score", "executive_score", "bmi", "depression_score", "npiq_total", "physical_activity",
                  "sleep_hours", "wmh_volume_cm3", "wmh_tcv_pct", "thickness_ad_signature_mm"]
SLOPE_MEASURES = ["memory_score", "executive_score"]
HISTORY = ["hypertension", "diabetes", "smoking_ever"]
VOLUMES = ["cortical_gm_volume_mm3", "cortical_gm_icv_ratio", "ad_signature_volume_mm3", "ad_signature_icv_ratio",
           "entorhinal_volume_mm3", "amygdala_volume_mm3", "lateral_ventricle_volume_mm3",
           "lateral_ventricle_icv_ratio", "hippocampus_icv_ratio_slope_per_year", "n_label_maps_slope"]
PET_SLOPES = ["amyloid_composite_suvr_slope_per_year", "n_amyloid_scans_slope", "tau_metaroi_suvr_slope_per_year",
              "n_tau_scans_slope", "fdg_metaroi_suvr_slope_per_year", "n_fdg_scans_slope"]
EXT_COLS = (["person_code", "race_ethnicity", "memory_score", "memory_score_slope_per_year", "executive_score",
             "executive_score_slope_per_year"] + HISTORY +
            ["bmi", "depression_score", "npiq_total", "physical_activity", "sleep_hours", "wmh_volume_cm3",
             "wmh_tcv_pct", "thickness_ad_signature_mm"] + VOLUMES + PET_SLOPES)
RACE_LEVELS = ["NH_White", "NH_Black", "Hispanic", "Asian", "Other"]
# Base-table modifier columns that an extension loader may supply for cohorts whose snapshot base adapter leaves them missing
# (D23d: OASIS EDUC / APOE). They are emitted ONLY when the cohort's loader returns them in "demo", so the D extension
# tables keep their column set. merge_base_ext() fills them into the base column where the base value is missing; the
# base value always wins where present.
OVERLAY = ("education_years", "apoe4_count", "apoe4_carrier")

# DKT cortex: lh 1000 + id, rh 2000 + id (ids as common.CTX). AD-signature regions (Jack et al. signature, volume form).
SIG = ["entorhinal", "inferiortemporal", "middletemporal", "fusiform"]


def scan_features_rec(args):
    """common.scan_features, plus the label-map and SUVR-image paths under '_dkt_<fam>' / '_suvr_<fam>' (dropped by
    common.finalize; feature values unchanged)."""
    f = _ORIG_SCAN_FEATURES(args)
    if f is not None:
        f[f"_dkt_{args[0]}"] = str(args[2])
        f[f"_suvr_{args[0]}"] = str(args[1])
    return f


# ---- extension 2 (round 4, 2026-11-21): choroid-plexus SUVR of the baseline tau scan (Fig 4 tracer defeater F4c).
# Written to <cohort>_p4ext2.csv so that the pinned <cohort>.csv / <cohort>_p4ext.csv stay byte-identical.
CHOROID = (31, 63)                         # FreeSurfer / FastSurfer aseg Left- / Right-choroid-plexus
EXT2_COLS = ["person_code", "tau_choroid_plexus_suvr", "tau_choroid_plexus_tracer"]


def choroid_suvr(args):
    """Voxel-weighted bilateral mean SUVR over labels 31 / 63, computed exactly as common.scan_features computes the
    regional means: first frame of a 4D image, finite voxels only, the matched T1 label map in MNI space (same
    shape required), NaN when fewer than 50 voxels."""
    import nibabel as nib
    suvr, dkt = args
    try:
        x = np.asanyarray(nib.load(str(suvr)).dataobj, dtype=np.float32)
        lab = np.asanyarray(nib.load(str(dkt)).dataobj).astype(np.int32)
    except Exception:
        return np.nan
    if x.ndim == 4:
        x = x[..., 0]
    if x.shape != lab.shape:
        return np.nan
    ok = np.isfinite(x)
    lab_ok = np.where(ok, lab, 0).ravel()
    n = np.bincount(lab_ok, minlength=3000)
    sm = np.bincount(lab_ok, weights=np.where(ok, x, 0).ravel(), minlength=3000)
    tot = n[list(CHOROID)].sum()
    return float(sm[list(CHOROID)].sum() / tot) if tot >= 50 else np.nan


def ext2_columns(t: pd.DataFrame, cohort: str, workers: int, log=print) -> pd.DataFrame:
    """Baseline tau scan of each person = the scan behind tau_temporal_metaroi_suvr (same SUVR image and label map)."""
    out = pd.DataFrame(index=t.index)
    out["tau_choroid_plexus_suvr"] = np.nan
    out["tau_choroid_plexus_tracer"] = np.nan
    if "_suvr_tau" not in t or "_dkt_tau" not in t:
        log(f"[{cohort}] ext2: no baseline tau scans")
        return out
    ok = t["_suvr_tau"].notna() & t["_dkt_tau"].notna() & t["tau_tracer"].notna()
    res = _pool_map(choroid_suvr, list(zip(t.loc[ok, "_suvr_tau"], t.loc[ok, "_dkt_tau"])), workers)
    out.loc[ok, "tau_choroid_plexus_suvr"] = res
    out["tau_choroid_plexus_tracer"] = t["tau_tracer"].where(out.tau_choroid_plexus_suvr.notna())
    log(f"[{cohort}] ext2: baseline tau scans {int(ok.sum())}; choroid-plexus SUVR computed {int(out.tau_choroid_plexus_suvr.notna().sum())}")
    return out


def finalize_ext2(ext2_t: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    sid = key.person.str.split("::", n=1).str[1]
    e = ext2_t.reindex(sid.values).reset_index(drop=True)
    e.insert(0, "person_code", key.person_code.values)
    e = e[EXT2_COLS].copy()
    e["tau_choroid_plexus_suvr"] = pd.to_numeric(e.tau_choroid_plexus_suvr, errors="coerce").round(4)  # as base SUVRs
    return e


def install():
    cm.scan_features = scan_features_rec


def label_volumes(path: str) -> dict | None:
    import nibabel as nib
    try:
        li = nib.load(str(path))
        lab = np.asanyarray(li.dataobj).astype(np.int32)
    except Exception:
        return None
    vox = float(abs(np.linalg.det(li.affine[:3, :3])))
    n = np.bincount(lab.ravel(), minlength=3000).astype(float) * vox
    ctx = n[1000:1100].sum() + n[2000:2100].sum() + n[3] + n[42]

    def both(name):
        i = cm.CTX[name]
        return n[1000 + i] + n[2000 + i]

    return {"cortical_gm_volume_mm3": ctx,
            "ad_signature_volume_mm3": sum(both(r) for r in SIG),
            "entorhinal_volume_mm3": both("entorhinal"),
            "amygdala_volume_mm3": n[18] + n[54],
            "lateral_ventricle_volume_mm3": n[4] + n[43] + n[5] + n[44],
            "_hip": n[17] + n[53], "_brain": n[1:].sum()}


def _pool_map(fn, items, workers):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, items, chunksize=8))


def volume_columns(t: pd.DataFrame, cohort: str, sids: set[str], workers: int, log=print, date_fn=None) -> pd.DataFrame:
    out = pd.DataFrame(index=t.index)
    fam = t.anchor_fam
    path = pd.Series([t.at[i, f"_dkt_{f}"] if f"_dkt_{f}" in t.columns else np.nan for i, f in zip(t.index, fam)],
                     index=t.index)
    ok = t.hippocampus_volume_mm3.notna() & path.notna()
    res = _pool_map(label_volumes, list(path[ok]), workers)
    v = pd.DataFrame([r if r is not None else {} for r in res], index=path[ok].index)
    for c in ["cortical_gm_volume_mm3", "ad_signature_volume_mm3", "entorhinal_volume_mm3", "amygdala_volume_mm3",
              "lateral_ventricle_volume_mm3"]:
        out[c] = v[c].reindex(t.index) if c in v else np.nan
    # consistency check: the hippocampus volume from this pass equals the base column (same map)
    if "_hip" in v:
        d = (v["_hip"] - t.hippocampus_volume_mm3.reindex(v.index)).abs()
        log(f"[{cohort}] ext volumes: {int(ok.sum())} anchor label maps; hippocampus check max |diff| {d.max():.3g} mm3")
    brain = t.brain_mask_volume_mm3
    for c, r in (("cortical_gm_volume_mm3", "cortical_gm_icv_ratio"), ("ad_signature_volume_mm3", "ad_signature_icv_ratio"),
                 ("lateral_ventricle_volume_mm3", "lateral_ventricle_icv_ratio")):
        out[r] = out[c] / brain * 1000
    # longitudinal: every distinct label map of the person's scans with |gap| <= 90 d
    m = cm.scans(cohort, sids, date_fn)
    m = m[m.dkt.notna() & m.date.notna() & ~m.tracer_conflict].copy()
    gap = pd.to_numeric(m.mri_gap_days, errors="coerce").abs()
    m = m[gap <= 90].sort_values(["subject_id", "date"]).drop_duplicates(["subject_id", "dkt"])
    nmap = m.groupby("subject_id").dkt.nunique()
    span = m.groupby("subject_id").date.agg(lambda s: (s.max() - s.min()).days / 365.25)
    cand = nmap[(nmap >= 2) & (span.reindex(nmap.index) >= 1.0)].index
    mm = m[m.subject_id.isin(cand)]
    log(f"[{cohort}] ext MRI change: people with >= 2 label maps (|gap| <= 90 d) spanning >= 1 y: {len(cand)}; maps {len(mm)}")
    out["hippocampus_icv_ratio_slope_per_year"] = np.nan
    out["n_label_maps_slope"] = np.nan
    if len(mm):
        res = _pool_map(label_volumes, list(mm.dkt), workers)
        mm = mm.assign(r=[(r["_hip"] / r["_brain"] * 1000) if r and r["_brain"] > 0 and r["_hip"] > 0 else np.nan
                          for r in res])
        mm = mm.dropna(subset=["r"])
        mm["yr"] = (mm.date - mm.groupby("subject_id").date.transform("min")).dt.days / 365.25
        sl, nn = {}, {}
        for sid, g in mm.groupby("subject_id"):
            g = g.groupby("date", as_index=False)[["r", "yr"]].mean()
            if len(g) >= 2 and g.yr.max() - g.yr.min() >= 1.0:
                sl[sid] = float(np.polyfit(g.yr, g.r, 1)[0])
                nn[sid] = len(g)
        out["hippocampus_icv_ratio_slope_per_year"] = pd.Series(sl, dtype=float).reindex(t.index)
        out["n_label_maps_slope"] = pd.Series(nn, dtype=float).reindex(t.index)
    return out


def pet_slope_columns(t: pd.DataFrame, cohort: str, sids: set[str], workers: int, log=print, date_fn=None) -> pd.DataFrame:
    """Composite SUVR slope per year for each PET family: every usable scan (SUVR image + label map, no tracer /
    description conflict) of the SAME tracer as the person's baseline scan of that family, dated on or after the
    baseline; >= 2 scan dates spanning >= 1 y; OLS slope on years since the baseline. The composites come from
    common.scan_features, the same regional pipeline as the baseline columns."""
    out = pd.DataFrame(index=t.index)
    m = cm.scans(cohort, sids, date_fn)
    m = m[m.suvr.notna() & m.dkt.notna() & ~m.tracer_conflict & m.date.notna()].copy()
    names = {"amy": ("amyloid_composite_suvr_slope_per_year", "n_amyloid_scans_slope"),
             "tau": ("tau_metaroi_suvr_slope_per_year", "n_tau_scans_slope"),
             "fdg": ("fdg_metaroi_suvr_slope_per_year", "n_fdg_scans_slope")}
    for fam, (cs, cn) in names.items():
        out[cs], out[cn] = np.nan, np.nan
        g = m[m.fam == fam].copy()
        if g.empty:
            continue
        g["bl_tracer"] = g.subject_id.map(t[f"{fam}_tracer"])
        g["bl_date"] = g.subject_id.map(t[f"{fam}_date"])
        g = g[g.tracer.eq(g.bl_tracer) & (g.date >= g.bl_date)]
        span = g.groupby("subject_id").date.agg(lambda s: (s.max() - s.min()).days / 365.25)
        nd = g.groupby("subject_id").date.nunique()
        cand = span[(span >= 1.0) & (nd.reindex(span.index) >= 2)].index
        g = g[g.subject_id.isin(cand)]
        log(f"[{cohort}] ext PET change {fam}: people with >= 2 same-tracer scans spanning >= 1 y: {len(cand)}; scans {len(g)}")
        if g.empty:
            continue
        res = _pool_map(scan_features_rec, list(zip(g.fam, g.suvr, g.dkt)), workers)   # wrapper: picklable by name after install()
        g["v"] = [r[f"{fam}_composite"] if r is not None else np.nan for r in res]
        g = g.dropna(subset=["v"])
        g["yr"] = (g.date - g.bl_date).dt.days / 365.25
        sl, nn = {}, {}
        for sid, x in g.groupby("subject_id"):
            x = x.groupby("date", as_index=False)[["v", "yr"]].mean()
            if len(x) >= 2 and x.yr.max() - x.yr.min() >= 1.0:
                sl[sid] = float(np.polyfit(x.yr, x.v, 1)[0])
                nn[sid] = len(x)
        out[cs] = pd.Series(sl, dtype=float).reindex(t.index)
        out[cn] = pd.Series(nn, dtype=float).reindex(t.index)
    return out


def history_by_anchor(h: pd.DataFrame, col: str, anchor: pd.Series) -> pd.Series:
    x = h[["subject_id", "date", col]].dropna().merge(anchor.rename("anchor").reset_index(), on="subject_id")
    x = x[(x.date - x.anchor).dt.days <= cm.TOL]
    if x.empty:
        return pd.Series(np.nan, index=anchor.index)
    return x.groupby("subject_id")[col].max().reindex(anchor.index)


def label_columns(t: pd.DataFrame, ext: dict, log=print, cohort="") -> pd.DataFrame:
    out = pd.DataFrame(index=t.index)
    anchor = t.anchor
    v = ext.get("visits")
    if v is not None and len(v):
        v = v.copy()
        v["subject_id"] = v.subject_id.astype(str)
        v["date"] = cm.dt(v.date)
        v = v[v.subject_id.isin(t.index) & v.date.notna()]
    for c in VISIT_MEASURES:
        if v is not None and c in v and v[c].notna().any():
            out[c] = cm.nearest(v, c, anchor).reindex(t.index).astype(float)
        else:
            out[c] = np.nan
    for c in SLOPE_MEASURES:
        if v is not None and c in v and v[c].notna().any():
            s = cm.slope(v, c, anchor)
            out[f"{c}_slope_per_year"] = pd.Series({k: x[0] for k, x in s.items()}, dtype=float).reindex(t.index)
        else:
            out[f"{c}_slope_per_year"] = np.nan
    h = ext.get("history")
    if h is not None and len(h):
        h = h.copy()
        h["subject_id"] = h.subject_id.astype(str)
        h["date"] = cm.dt(h.date)
        h = h[h.subject_id.isin(t.index) & h.date.notna()]
    for c in HISTORY:
        out[c] = history_by_anchor(h, c, anchor) if (h is not None and c in h and h[c].notna().any()) else np.nan
    d = ext.get("demo")
    if d is not None and len(d) and "race_ethnicity" in d:
        d = d.copy()
        d["subject_id"] = d.subject_id.astype(str)
        r = d.dropna(subset=["race_ethnicity"]).drop_duplicates("subject_id").set_index("subject_id").race_ethnicity
        out["race_ethnicity"] = r.reindex(t.index).where(lambda s: s.isin(RACE_LEVELS))
    else:
        out["race_ethnicity"] = np.nan
    if d is not None and len(d):
        for c in OVERLAY:
            if c in d:
                v = d.dropna(subset=[c]).drop_duplicates("subject_id").set_index("subject_id")[c]
                out[c] = pd.to_numeric(v, errors="coerce").reindex(t.index)
    return out


def finalize_ext(ext_t: pd.DataFrame, key: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """Rows in the order of the base table's key (person_code); key.person = '<cohort>::<subject_id>'."""
    sid = key.person.str.split("::", n=1).str[1]
    e = ext_t.reindex(sid.values).reset_index(drop=True)
    e.insert(0, "person_code", key.person_code.values)
    for c in EXT_COLS:
        if c not in e:
            e[c] = np.nan
    e = e[EXT_COLS + [c for c in OVERLAY if c in e]].copy()     # overlay columns only for cohorts that supply them
    for c in e.columns:
        if e[c].dtype.kind == "f":
            e[c] = e[c].round(5)
    return e


def merge_ext2(m: pd.DataFrame, ext2: pd.DataFrame) -> pd.DataFrame:
    """One-to-one left merge of an extension-2 table (choroid plexus) on person_code; ext2 columns are new names."""
    assert not (set(ext2.columns) - {"person_code"}) & set(m.columns), "ext2 column names collide"
    return m.merge(ext2, on="person_code", how="left", validate="one_to_one")


def merge_base_ext(base: pd.DataFrame, ext: pd.DataFrame, ext2: pd.DataFrame | None = None) -> pd.DataFrame:
    """One-to-one merge of a base table and its extension table on person_code. OVERLAY columns present in ext are
    not duplicated: the base value is kept where it is present, and the ext value fills it only where it is missing.
    For the D tables (no OVERLAY column in ext) this equals base.merge(ext, on='person_code', how='left').
    ext2 (optional): the <cohort>_p4ext2.csv table, merged by merge_ext2."""
    ov = [c for c in OVERLAY if c in ext.columns]
    m = base.merge(ext.drop(columns=ov), on="person_code", how="left", validate="one_to_one")
    if ov:
        o = ext.set_index("person_code")[ov]
        for c in ov:
            fill = m.person_code.map(o[c])
            m[c] = m[c].where(m[c].notna(), fill) if c in m else fill
    return merge_ext2(m, ext2) if ext2 is not None else m


def _vc(s: pd.Series) -> dict:
    c = s.astype("string").fillna("NA").value_counts()
    return {k: (int(v) if v >= 10 else "<10") for k, v in c.items()}


def summary(e: pd.DataFrame) -> str:
    """Aggregates only: counts (cells < 10 suppressed), mean, SD and quartiles; no minima or maxima."""
    lines = [f"rows {len(e)}", "non-missing per column:", e.notna().sum().to_string(),
             f"race_ethnicity: {_vc(e.race_ethnicity)}"]
    for c in HISTORY:
        lines.append(f"{c}: {_vc(e[c])}")
    num = e.drop(columns=["person_code", "race_ethnicity"]).apply(pd.to_numeric, errors="coerce")
    d = num.describe().T[["count", "mean", "std", "25%", "50%", "75%"]]
    d.loc[d["count"] < 10, ["mean", "std", "25%", "50%", "75%"]] = np.nan
    lines.append(d.round(4).to_string())
    return "\n".join(lines)
