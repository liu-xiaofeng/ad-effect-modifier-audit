#!/usr/bin/env python3
"""Plan DM (main/provenance/posthoc_DM_demographics_20261205.txt): descriptive characteristics of the participants.

Reads, for each role, the analysis tables exactly as merged for the confirmation runs (run_confirm.load_tables:
p4ext.merge_base_ext of <cohort>.csv and <cohort>_p4ext.csv), but only the plan's columns: cohort, age, sex,
education_years, apoe4_carrier, diagnosis and race_ethnicity (plus person_code for the merge). For C1, C2 and E every
table's SHA-256 is checked against results/confirm_tables_sha256.txt before it is read; the role registry is checked
first. No test, no outcome, no claim. Aggregates only: any count from 1 to 9 is printed as "<10" and its percentage is
suppressed; a mean or s.d. is printed only when at least 10 values enter it.
usage: dm_describe.py --roles D                 (development run)
       dm_describe.py --roles D,C1,C2,E         (the single run of the plan; writes results/posthoc/DM/)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
P4 = MAIN.parent
sys.path.insert(0, str(MAIN / "engine/fig3/scripts/harmonise"))
import common as cm  # noqa: E402
import p4ext  # noqa: E402

INTERNAL = ["A4LEARN", "ADNI", "ADNI_DOD", "HABS", "HABS_HD", "MCSA", "POINTER", "SCAN"]   # as run_confirm.py
E_COHORTS = ["OASIS", "AIBL"]
NAMES = {"A4LEARN": "A4/LEARN", "ADNI": "ADNI", "ADNI_DOD": "ADNI-DoD", "HABS": "HABS", "HABS_HD": "HABS-HD",
         "MCSA": "MCSA", "POINTER": "U.S. POINTER", "SCAN": "SCAN", "OASIS": "OASIS-3", "AIBL": "AIBL"}
BASE_COLS = ["person_code", "cohort", "age", "sex", "education_years", "apoe4_carrier", "diagnosis"]
EXT_COLS = ["person_code", "race_ethnicity"]
DX = [("CN", "cognitively unimpaired"), ("MCI", "MCI"), ("Dementia", "dementia")]
RACE = [("NH_White", "non-Hispanic White"), ("NH_Black", "non-Hispanic Black"), ("Hispanic", "Hispanic"),
        ("Asian", "Asian")]           # all other recorded levels -> "other"
OUT = MAIN / "results/posthoc/DM"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frozen_hashes():
    h = {}
    for ln in (MAIN / "results/confirm_tables_sha256.txt").read_text().splitlines():
        if ln.strip():
            v, p = ln.split(None, 1)
            h[p.strip()] = v
    return h


def load(role, hashes):
    parts = []
    for c in (E_COHORTS if role == "E" else INTERNAL):
        d = cm.DATA / role
        base, ext = d / f"{c}.csv", d / f"{c}_p4ext.csv"
        if role != "D":
            for f in (base, ext):
                rel = str(f.resolve().relative_to(P4.resolve()))
                if hashes.get(rel) != sha(f):
                    raise SystemExit(f"SHA-256 check failed for {rel}")
        ecols = list(pd.read_csv(ext, nrows=0).columns)
        ov = [x for x in p4ext.OVERLAY if x in ecols and x in BASE_COLS]
        b = pd.read_csv(base, usecols=BASE_COLS, low_memory=False)
        e = pd.read_csv(ext, usecols=EXT_COLS + ov, low_memory=False)
        t = p4ext.merge_base_ext(b, e)
        t["_role"] = role
        parts.append(t)
    return pd.concat(parts, ignore_index=True, sort=False)


def sup(n):
    n = int(n)
    return n if (n == 0 or n >= 10) else "<10"


def npct(n, d):
    n = int(n)
    if 0 < n < 10:
        return {"n": "<10", "pct": None}
    return {"n": n, "pct": (round(100.0 * n / d, 1) if d else None)}


def msd(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) < 10:
        return {"n": sup(len(s)), "mean": None, "sd": None}
    return {"n": int(len(s)), "mean": round(float(s.mean()), 1), "sd": round(float(s.std(ddof=1)), 1)}


def describe(t):
    n = len(t)
    r = {"participants": int(n)}
    r["women"] = npct(t.sex.eq("Female").sum(), n)
    r["men"] = npct(t.sex.eq("Male").sum(), n)
    r["sex_not_recorded"] = npct(t.sex.isna().sum(), n)
    r["age"] = msd(t.age)
    r["age_not_recorded"] = npct(t.age.isna().sum(), n)
    r["education_years"] = msd(t.education_years)
    g = pd.to_numeric(t.apoe4_carrier, errors="coerce")
    ng = int(g.notna().sum())
    r["apoe_genotyped"] = sup(ng)
    r["apoe4_carriers"] = npct((g == 1).sum(), ng)
    for k, lab in DX:
        r[f"dx_{lab}"] = npct(t.diagnosis.eq(k).sum(), n)
    r["dx_not_recorded"] = npct(t.diagnosis.isna().sum(), n)
    rec = t.race_ethnicity.notna()
    r["race_recorded"] = bool(rec.any())
    if rec.any():
        known = [k for k, _ in RACE]
        for k, lab in RACE:
            r[f"race_{lab}"] = npct(t.race_ethnicity.eq(k).sum(), n)
        r["race_other"] = npct((rec & ~t.race_ethnicity.isin(known)).sum(), n)
        r["race_not_recorded"] = npct((~rec).sum(), n)
    return r


def fmt(r):
    def c(x):
        return str(x["n"]) if x["pct"] is None else f"{x['n']} ({x['pct']:.1f}%)"

    def m(x):
        return "n<10" if x["mean"] is None else f"{x['mean']:.1f} ({x['sd']:.1f}), n {x['n']}"
    lines = [f"  participants {r['participants']}",
             f"  women {c(r['women'])}; men {c(r['men'])}; sex not recorded {c(r['sex_not_recorded'])}",
             f"  age mean (s.d.) {m(r['age'])}; age not recorded {c(r['age_not_recorded'])}",
             f"  education years mean (s.d.) {m(r['education_years'])}",
             (f"  APOE e4 carriers {c(r['apoe4_carriers'])} of {r['apoe_genotyped']} genotyped" if r["apoe_genotyped"]
              else "  APOE e4: not genotyped in this cohort"),
             "  diagnosis: " + "; ".join(f"{lab} {c(r['dx_' + lab])}" for _, lab in DX)
             + f"; not recorded {c(r['dx_not_recorded'])}"]
    if r["race_recorded"]:
        lines.append("  race and ethnicity: " + "; ".join(f"{lab} {c(r['race_' + lab])}" for _, lab in RACE)
                     + f"; other {c(r['race_other'])}; not recorded {c(r['race_not_recorded'])}")
    else:
        lines.append("  race and ethnicity: not recorded in this cohort")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", default="D")
    a = ap.parse_args()
    roles = [x.strip() for x in a.roles.split(",") if x.strip()]
    reg = cm.check_registry()
    hashes = frozen_hashes()
    tabs = {r: load(r, hashes) for r in roles}
    res, txt = {"registry_sha256": reg, "roles": roles, "splits": {}, "by_cohort_confirmation": {}}, []
    txt.append(f"Plan DM descriptive characteristics (aggregates only; counts 1-9 shown as <10). Registry {reg[:16]}.")
    for r in roles:
        res["splits"][r] = describe(tabs[r])
        txt += [f"\n== split {r}", fmt(res["splits"][r])]
    conf = [r for r in roles if r in ("C1", "C2", "E")]
    if conf == ["C1", "C2", "E"]:
        t = pd.concat([tabs[r] for r in conf], ignore_index=True)
        res["splits"]["C1+C2+E"] = describe(t)
        txt += ["\n== C1 + C2 + E", fmt(res["splits"]["C1+C2+E"])]
        for c in INTERNAL + E_COHORTS:
            s = t[t.cohort.eq(c)]
            if len(s):
                res["by_cohort_confirmation"][NAMES[c]] = describe(s)
                txt += [f"\n-- {NAMES[c]} (C1 + C2 + E)", fmt(res["by_cohort_confirmation"][NAMES[c]])]
    elif roles == ["D"]:
        for c in INTERNAL:
            s = tabs["D"][tabs["D"].cohort.eq(c)]
            if len(s):
                txt += [f"\n-- {NAMES[c]} (D)", fmt(describe(s))]
    out = "\n".join(txt) + "\n"
    print(out)
    if conf == ["C1", "C2", "E"]:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "dm_table.txt").write_text(out)
        (OUT / "dm.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
