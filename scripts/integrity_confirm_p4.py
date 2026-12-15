#!/usr/bin/env python3
"""P4 integrity checks after the confirmation build (prespecified_P4_main.txt section 3, items a-c, plus ext2).
Runs BEFORE any test. Aggregates only: counts, with cells < 10 shown as '<10'. No association, no test, and no
outcome summary by group.
  a  people (table rows vs registry), baseline scans per tracer family / tracer, complete-case counts of key columns,
     per cohort and role
  b  D23f: P4 C2 / E BASE tables (and keys) vs the reference build of C2 / E (read-only), sha256 per file
  c  D23a: OASIS race / ETHNIC / EDUC / APOE category labels and counts among the built E OASIS people; flags any label
     the frozen mapping leaves unmapped
  d  ext2: choroid-plexus SUVR present for every baseline tau scan; tracer agreement
Writes main/results/integrity_confirm_P4.txt."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
DATA = MAIN / "engine/fig3/data"
REFDATA = MAIN.parents[1] / "reference_build/data"
sys.path.insert(0, str(MAIN / "engine/fig3/scripts/harmonise"))
import common as cm  # noqa: E402
import p4ext  # noqa: E402
import p4ext_labels as pl  # noqa: E402

INTERNAL = ["ADNI", "ADNI_DOD", "A4LEARN", "HABS", "HABS_HD", "MCSA", "POINTER", "SCAN"]
BUILDS = [(c, r) for r in ("C1", "C2") for c in INTERNAL] + [("OASIS", "E"), ("AIBL", "E")]
KEY = ["age", "sex", "education_years", "apoe4_carrier", "race_ethnicity", "diagnosis", "amyloid_cortical_composite_suvr",
       "tau_temporal_metaroi_suvr", "fdg_metaroi_suvr", "hippocampus_icv_ratio", "mmse", "cdr_sb", "cdr_sb_slope_per_year",
       "progressed_to_worse_diagnosis", "memory_score", "executive_score", "tau_choroid_plexus_suvr"]
L = []


def say(s=""):
    L.append(s)
    print(s, flush=True)


def sup(n):
    n = int(n)
    return str(n) if n >= 10 or n == 0 else "<10"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    say(f"P4 confirmation integrity (aggregates only); registry {cm.check_registry()[:16]}; prespecification sha256 "
        f"{sha(MAIN / 'provenance/prespecified_P4_main.txt')[:16]}")
    reg = pd.read_csv(cm.REG)
    say("\n== a. people, scans and complete cases per cohort x role")
    hdr = f"{'cohort':<9}{'role':<5}{'reg':>6}{'rows':>6}  " + "  ".join(f"{k[:12]:>12}" for k in KEY)
    say(hdr)
    tracers = []
    d_check = []
    for c, r in BUILDS:
        d = DATA / r
        if not (d / f"{c}.csv").exists():
            say(f"{c:<9}{r:<5} TABLE MISSING")
            continue
        b = pd.read_csv(d / f"{c}.csv", low_memory=False)
        e = pd.read_csv(d / f"{c}_p4ext.csv", low_memory=False)
        e2 = pd.read_csv(d / f"{c}_p4ext2.csv", low_memory=False)
        t = p4ext.merge_base_ext(b, e, e2)
        nreg = int(((reg.dataset == c) & (reg.role == r)).sum())
        say(f"{c:<9}{r:<5}{nreg:>6}{len(t):>6}  " + "  ".join(f"{sup(t[k].notna().sum()) if k in t else '-':>12}" for k in KEY))
        for fam, col, trc in (("amyloid", "amyloid_cortical_composite_suvr", "amyloid_tracer"),
                              ("tau", "tau_temporal_metaroi_suvr", "tau_tracer"), ("fdg", "fdg_metaroi_suvr", None)):
            if trc:
                vc = t.loc[t[col].notna(), trc].value_counts()
                tracers.append(f"{c:<9}{r:<4}{fam:<8}" + ", ".join(f"{k} {sup(v)}" for k, v in vc.items()))
            else:
                tracers.append(f"{c:<9}{r:<4}{fam:<8}{sup(t[col].notna().sum())}")
        has_tau = t.tau_temporal_metaroi_suvr.notna()
        has_cp = t.tau_choroid_plexus_suvr.notna()
        mism = int((has_cp & (t.tau_choroid_plexus_tracer.astype(str) != t.tau_tracer.astype(str))).sum())
        d_check.append(f"{c:<9}{r:<4}tau scans {sup(has_tau.sum())}, choroid present {sup(has_cp.sum())}, "
                       f"tau without choroid {sup((has_tau & ~has_cp).sum())}, choroid without tau {sup((has_cp & ~has_tau).sum())}, "
                       f"tracer mismatches {mism}")
    say("\n   baseline scans by tracer family / tracer:")
    for x in tracers:
        say("   " + x)

    say("\n== b. D23f: P4 C2 / E BASE tables vs reference build (read-only), sha256")
    allmatch = True
    for c, r in BUILDS:
        if r not in ("C2", "E"):
            continue
        for name in (f"{c}.csv", f"{c}_key.csv"):
            p4, p3 = DATA / r / name, REFDATA / r / name
            if not p3.exists():
                say(f"   {r}/{name}: reference file absent")
                allmatch = False
                continue
            if not p4.exists():
                say(f"   {r}/{name}: P4 file absent")
                allmatch = False
                continue
            ok = sha(p4) == sha(p3)
            allmatch &= ok
            say(f"   {r}/{name}: {'MATCH' if ok else 'MISMATCH'}  (P4 {sha(p4)[:16]} / reference {sha(p3)[:16]})")
    say(f"   D23f overall: {'ALL MATCH' if allmatch else 'MISMATCH -> STOP'}")

    say("\n== c. D23a: OASIS race / ETHNIC / EDUC / APOE labels among built E OASIS people (counts; < 10 suppressed)")
    key = pd.read_csv(DATA / "E/OASIS_key.csv")
    ids = set(key.person.str.split("::", n=1).str[1])
    dem = pd.read_csv(cm.STUDY / "OASIS/OASIS3_demographics.csv", low_memory=False,
                      usecols=lambda x: x in {"OASISID", "race", "racecode", "ETHNIC", "WHITE", "AA", "ASIAN", "AIAN", "NHPI",
                                              "EDUC", "APOE"})
    dem = dem[dem.OASISID.astype(str).isin(ids)].drop_duplicates("OASISID")
    say(f"   E OASIS people in the built table: {len(ids)}; with a demographics row: {len(dem)}")
    for col in ["ETHNIC", "race", "racecode", "WHITE", "AA", "ASIAN", "AIAN", "NHPI", "APOE"]:
        if col in dem:
            vc = dem[col].astype("string").fillna("NA").value_counts()
            say(f"   {col}: " + ", ".join(f"{k}: {sup(v)}" for k, v in vc.items()))
    ed = pd.to_numeric(dem.EDUC, errors="coerce")
    say(f"   EDUC: numeric in 0-30 {sup(ed.between(0, 30).sum())}; outside 0-30 (codes) "
        + (", ".join(f"{k}: {sup(v)}" for k, v in dem.EDUC[~ed.between(0, 30)].astype('string').fillna('NA').value_counts().items()) or "none"))
    race = pl._oasis_race(dem.rename(columns={"OASISID": "subject_id"}))
    apoe = pl._apoe4_count(dem.APOE)
    say("   mapped race_ethnicity: " + ", ".join(f"{k}: {sup(v)}" for k, v in race.fillna("missing").value_counts().items()))
    say(f"   APOE parsed to an e4 count: {sup(apoe.notna().sum())}; unparsed non-missing labels: "
        + (", ".join(f"{k}: {sup(v)}" for k, v in dem.APOE[apoe.isna() & dem.APOE.notna()].astype('string').value_counts().items()) or "none"))
    eth = dem.ETHNIC.astype("string").str.strip().str.lower()
    known_eth = {"0", "1", "0.0", "1.0", "hispanic", "hispanic or latino", "non-hispanic", "not hispanic", "not hispanic or latino",
                 "yes", "no"}
    unm = eth[eth.notna() & ~eth.isin(known_eth)].value_counts()
    say("   ETHNIC labels outside the frozen mapping: " + (", ".join(f"{k}: {sup(v)}" for k, v in unm.items()) or "none"))
    e = pd.read_csv(DATA / "E/OASIS_p4ext.csv", low_memory=False)
    for col in ("race_ethnicity", "education_years", "apoe4_count", "apoe4_carrier"):
        if col in e:
            say(f"   E OASIS ext {col}: non-missing {sup(e[col].notna().sum())}")

    say("\n== d. ext2 choroid plexus vs baseline tau scans")
    for x in d_check:
        say("   " + x)
    (MAIN / "results/integrity_confirm_P4.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
