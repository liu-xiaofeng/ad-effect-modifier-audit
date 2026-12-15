#!/usr/bin/env python3
"""Fig 3 execution layer on top of the FROZEN Fig 2 compiler / executor (fig2_typed/scripts/typed_core.py, imported
read-only with -B). Four extensions, nothing else changes:
  1. amyloid_positive uses a per-tracer cut-off table (grammar/amyloid_cutoffs.json; AV45 1.11 and FBB 1.08 exactly as
     the frozen Fig 2 subgroup definition, the other tracers derived on D, see derive_amyloid_cutoffs.py).
  1b. apoe4_carrier uses the table's apoe4_carrier column (= apoe4_count >= 1 where the count exists; carrier status
     where a cohort releases only carrier status, MCSA).
  2. chunk(): the cohort x tracer partition a reading is tested in. People are partitioned by the tracer of each PET
     family the reading uses (amyloid tracer if it uses amyloid columns or the amyloid_positive subgroup, tau tracer if it
     uses tau columns); FDG is one tracer. Different chunks are different people.
  3. sample(): the analysis sample of a reading in one chunk WITHOUT fitting anything (complete cases and the
     estimability / minimum-size rule below). Phase A uses only this on D: no test is run on any claim before freeze.
Eligibility rule of a (reading, chunk) (fixed here, in phase A, on availability only):
  complete-case n >= 30; the exposure(s), outcome and modifier vary (typed_core addendum A); a binary / level outcome
  has >= 10 people in each outcome class; a modification has >= 10 people inside and outside the modifier group.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3.parent / "fig2_typed/scripts"))
import typed_core as tc  # noqa: E402

CUTS_FILE = F3 / "grammar/amyloid_cutoffs.json"
N_MIN, CLASS_MIN = 30, 10
AMY_COLS_PREFIX, TAU_COLS_PREFIX = "amyloid_", "tau_"
_frozen_indicator = tc.indicator


def load_cuts():
    return json.load(open(CUTS_FILE))["cutoffs"] if CUTS_FILE.exists() else {"AV45": 1.11, "FBB": 1.08}


CUTS = load_cuts()


def indicator(df: pd.DataFrame, base: str, value) -> pd.Series:
    if base == "amyloid_positive":
        comp = df["amyloid_cortical_composite_suvr"]
        key = df["amyloid_tracer"].astype(str)
        if "cohort" in df:
            key = np.where((df["cohort"] + ":" + key).isin(CUTS), df["cohort"] + ":" + key, key)
            key = pd.Series(key, index=df.index)
        cut = key.map(CUTS).astype(float)
        return pd.Series(np.where(comp.notna() & cut.notna(), (comp >= cut).astype(float), np.nan), index=df.index)
    if base == "apoe4_carrier" and "apoe4_carrier" in df:
        c = pd.to_numeric(df["apoe4_carrier"], errors="coerce")
        return pd.Series(np.where(c.notna(), (c >= 1).astype(float), np.nan), index=df.index)
    return _frozen_indicator(df, base, value)


tc.indicator = indicator           # typed_core.execute looks the function up at call time


def families(spec: dict) -> set:
    cols = [spec["y"]] + [t[1] for t in spec["x"] if t[0] == "col"] + list(spec["adjust"])
    bases = [t[1] for t in spec["x"] if t[0] == "grp"]
    if spec["population"]:
        bases.append(spec["population"][0])
    if spec["modifier"]:
        bases.append(spec["modifier"][0])
    f = set()
    for c in cols:
        if c.startswith(AMY_COLS_PREFIX):
            f.add("amy")
        elif c.startswith(TAU_COLS_PREFIX):
            f.add("tau")
        elif c.startswith("fdg_"):
            f.add("fdg")
    if any(b in ("amyloid_positive", "tracer_fbb") for b in bases):
        f.add("amy")
    return f


def chunk(spec: dict, df: pd.DataFrame) -> pd.Series:
    """Chunk label per person for this reading (NaN where a needed tracer is missing)."""
    f = families(spec)
    lab = df["cohort"].astype(str)
    if "amy" in f:
        lab = lab + "|amy:" + df["amyloid_tracer"].astype(str).where(df["amyloid_tracer"].notna(), "nan")
    if "tau" in f:
        lab = lab + "|tau:" + df["tau_tracer"].astype(str).where(df["tau_tracer"].notna(), "nan")
    if "fdg" in f:
        lab = lab + "|fdg"
    return lab.where(~lab.str.contains(":nan"))


def sample(spec: dict, df: pd.DataFrame) -> dict:
    """n and eligibility of one reading on one chunk's rows; mirrors typed_core.execute up to the model fit."""
    d = df
    if spec["population"]:
        base, v, pos = spec["population"]
        d = d[indicator(d, base, v).eq(1.0 if pos else 0.0)]
    t = pd.DataFrame(index=d.index)
    if spec["y_mode"] == "ordered":
        lv = tc.POLARITY["diagnosis"]["ordered_levels"]
        t["y"] = d[spec["y"]].map({k: i for i, k in enumerate(lv)})
    elif spec["y_mode"] == "level_vs":
        keep = d[spec["y"]].isin([spec["level"]] + spec["versus"])
        d, t = d[keep], t[keep]
        t["y"] = d[spec["y"]].eq(spec["level"]).astype(float)
    else:
        t["y"] = pd.to_numeric(d[spec["y"]], errors="coerce")
    names = []
    for i, term in enumerate(spec["x"]):
        t[f"x{i}"] = pd.to_numeric(d[term[1]], errors="coerce") if term[0] == "col" else indicator(d, term[1], term[2])
        names.append(f"x{i}")
    for a in spec["adjust"]:
        t[f"adj_{a}"] = d[a] if a in tc.CATEGORICAL else pd.to_numeric(d[a], errors="coerce")
    if spec["kind"] == "interaction":
        t["m"] = indicator(d, *spec["modifier"])
    t = t.dropna()
    n = int(len(t))
    why = None
    if n < N_MIN:
        why = f"n<{N_MIN}"
    else:
        for c in names + (["m"] if spec["kind"] == "interaction" else []) + ["y"]:
            if t[c].nunique() < 2:
                why = f"{c} constant"
                break
    if why is None and spec["y_mode"] in ("binary", "level_vs") and t["y"].value_counts().min() < CLASS_MIN:
        why = f"outcome class <{CLASS_MIN}"
    if why is None and spec["kind"] == "interaction" and t["m"].value_counts().min() < CLASS_MIN:
        why = f"modifier group <{CLASS_MIN}"
    return {"n": n, "eligible": why is None, "why": why}
