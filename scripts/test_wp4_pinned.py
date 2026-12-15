#!/usr/bin/env python3
"""WP4 unit tests (round 4). D only, aggregates only.
  T1  every D table pinned in prespecified_WP5_gates_record.txt Amendment 1 (16 files) still has its pinned sha256
  T2  every <cohort>_p4ext2.csv has exactly the person_code sequence of the base table and the EXT2 columns
  T3  tau_choroid_plexus_tracer equals the base tau_tracer wherever the choroid value exists; the choroid value exists
      only where the base tau SUVR exists
  T4  p4ext.merge_base_ext(base, ext, ext2) on the real D tables = plain base / ext merge + ext2 columns (no other
      column changed, no row added or lost)
  T5  synthetic: merge_ext2 refuses colliding names; OVERLAY precedence unchanged
Prints PASS / FAIL per test and writes main/results/WP4_tests_round4.txt."""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
P4 = MAIN.parent
D = MAIN / "engine/fig3/data/D"
sys.path.insert(0, str(MAIN / "engine/fig3/scripts/harmonise"))
import p4ext  # noqa: E402

COHORTS = ["A4LEARN", "ADNI", "ADNI_DOD", "HABS", "HABS_HD", "MCSA", "POINTER", "SCAN"]
OUT = []


def say(s):
    OUT.append(s)
    print(s, flush=True)


def pinned():
    txt = (MAIN / "provenance/prespecified_WP5_gates_record.txt").read_text()
    i = txt.index("AMENDMENT 1")
    j = txt.find("AMENDMENT 2", i)
    block = txt[i:j if j > 0 else len(txt)]
    pins = re.findall(r"([0-9a-f]{64})  (main/engine/fig3/data/D/\S+\.csv)", block)
    return {p: h for h, p in pins}


def t1():
    pins = pinned()
    assert len(pins) == 16, f"expected 16 pinned D tables, found {len(pins)}"
    bad = [p for p, h in pins.items() if hashlib.sha256((P4 / p).read_bytes()).hexdigest() != h]
    return not bad, f"16 pinned D tables; changed: {bad if bad else 'none'}"


def t2():
    bad = []
    for c in COHORTS:
        b = pd.read_csv(D / f"{c}.csv", usecols=["person_code"])
        e2 = pd.read_csv(D / f"{c}_p4ext2.csv", low_memory=False)
        if list(e2.columns) != p4ext.EXT2_COLS or list(e2.person_code) != list(b.person_code):
            bad.append(c)
    return not bad, f"ext2 layout / person_code order; failing cohorts: {bad if bad else 'none'}"


def t3():
    bad, lines = [], []
    for c in COHORTS:
        b = pd.read_csv(D / f"{c}.csv", usecols=["person_code", "tau_tracer", "tau_temporal_metaroi_suvr"])
        e2 = pd.read_csv(D / f"{c}_p4ext2.csv", low_memory=False)
        m = b.merge(e2, on="person_code", validate="one_to_one")
        has = m.tau_choroid_plexus_suvr.notna()
        mism = int((has & (m.tau_choroid_plexus_tracer.astype(str) != m.tau_tracer.astype(str))).sum())
        orphan = int((has & m.tau_temporal_metaroi_suvr.isna()).sum())
        missing = int((m.tau_temporal_metaroi_suvr.notna() & ~has).sum())
        if mism or orphan:
            bad.append(c)
        lines.append(f"{c}: tracer mismatches {mism}, choroid without tau SUVR {orphan}, tau SUVR without choroid {missing}")
    return not bad, "; ".join(lines)


def t4():
    bad = []
    for c in COHORTS:
        b = pd.read_csv(D / f"{c}.csv", low_memory=False)
        e = pd.read_csv(D / f"{c}_p4ext.csv", low_memory=False)
        e2 = pd.read_csv(D / f"{c}_p4ext2.csv", low_memory=False)
        plain = b.merge(e, on="person_code", how="left", validate="one_to_one")
        m = p4ext.merge_base_ext(b, e, e2)
        same = (len(m) == len(plain) and list(m.columns[:plain.shape[1]]) == list(plain.columns)
                and m[plain.columns].equals(plain) and list(m.columns[plain.shape[1]:]) == p4ext.EXT2_COLS[1:])
        if not same:
            bad.append(c)
    return not bad, f"merge_base_ext(base, ext, ext2) = plain merge + ext2 columns; failing: {bad if bad else 'none'}"


def t5():
    base = pd.DataFrame({"person_code": ["a", "b"], "education_years": [12.0, np.nan], "x": [1, 2]})
    ext = pd.DataFrame({"person_code": ["a", "b"], "education_years": [16.0, 14.0], "y": [3.0, 4.0]})
    e2 = pd.DataFrame({"person_code": ["a", "b"], "tau_choroid_plexus_suvr": [1.1, np.nan],
                       "tau_choroid_plexus_tracer": ["PI2620", np.nan]})
    m = p4ext.merge_base_ext(base, ext, e2)
    ok = m.education_years.tolist() == [12.0, 14.0] and m.tau_choroid_plexus_tracer.iloc[0] == "PI2620"
    try:
        p4ext.merge_ext2(m, e2.rename(columns={"tau_choroid_plexus_suvr": "x"}))
        ok = False
    except AssertionError:
        pass
    return ok, "synthetic: overlay precedence kept; colliding ext2 names refused"


if __name__ == "__main__":
    allpass = True
    for name, fn in (("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5)):
        try:
            ok, msg = fn()
        except Exception as ex:  # noqa: BLE001
            ok, msg = False, f"error {type(ex).__name__}: {ex}"
        allpass &= ok
        say(f"{name} {'PASS' if ok else 'FAIL'}: {msg}")
    say("ALL PASS" if allpass else "SOME FAILED")
    (MAIN / "results/WP4_tests_round4.txt").write_text("\n".join(OUT) + "\n")
    sys.exit(0 if allpass else 1)
