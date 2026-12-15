#!/usr/bin/env python3
"""Fig 2 prototype core: validate a typed claim record, compile it to ONE canonical one-sided test, execute it.

Arms
  A1 (typed-semantic): directions in the claim's own terms. Exposures: higher / lower (group membership = in the group).
      Outcomes with a system polarity (grammar/polarity.json): worse / better; other outcomes: higher / lower.
      The compiler maps them to a coefficient sign with the frozen polarity table.
  A2 (typed-raw-sign): the agent gives the expected sign of each exposure's regression coefficient on the outcome
      AS CODED ("positive" / "negative"); the compiler uses it as given.

Claim types (both arms)
  association              exposure, outcome, [population]                    -> slope of z(X)
  independent_association  + adjust (columns)                                  -> slope of z(X) adjusted for z(Z)
  comparison               exposures [A, B], stronger (0/1), outcome, [pop.]   -> contrast of oriented coefficients
  modification             exposure, outcome, modifier (group), stronger_in    -> interaction z(X) x M, oriented
Outcome forms: {"column", direction} (numeric / binary / ordered diagnosis) or {"column", "level", "versus"} for a
comparison between levels of a categorical outcome (binary: 1 = level).

Canonical test spec (dict) = everything that determines the p-value; two records that compile to the same spec are the
same test. Estimators: OLS (numeric and ordered outcomes, ordered codes CN = 0, MCI = 1, Dementia = 2), logistic
(binary and level-versus outcomes); predictors z-scored on the complete cases, as in the E2/E3 oracle tests.
No data are printed anywhere in this module.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
POLARITY = json.load(open(ROOT / "grammar/polarity.json"))["outcomes"]
_C = json.load(open(ROOT / "grammar/columns.json"))
CATEGORICAL, BINARY, NOT_USABLE = _C["categorical"], set(_C["binary"]), set(_C["not_usable"])
SUBGROUPS = json.load(open(ROOT / "grammar/subgroups.json"))["subgroups"]
# name -> (base indicator, positive?)   complements share a base
NAMED = {"amyloid_positive": ("amyloid_positive", True), "amyloid_negative": ("amyloid_positive", False),
         "apoe4_carrier": ("apoe4_carrier", True), "apoe4_noncarrier": ("apoe4_carrier", False),
         "female": ("female", True), "male": ("female", False),
         "age_at_least": ("age_at_least", True), "age_below": ("age_at_least", False)}
VALUED = {"age_at_least", "age_below"}
TWO_LEVEL = {("sex", "Female"): ("female", True), ("sex", "Male"): ("female", False),
             ("amyloid_tracer", "FBB"): ("tracer_fbb", True), ("amyloid_tracer", "AV45"): ("tracer_fbb", False)}
TYPES = ("association", "independent_association", "comparison", "modification")


class Invalid(Exception):
    pass


class NotEstimable(Exception):
    """The record compiled, but its test cannot be estimated on this dataset (an exposure, the modifier or the outcome
    does not vary in the analysis sample, e.g. population 'female' with exposure 'female'). Treated as NOT validated,
    like an invalid record (added 2026-11-15 after production typing, before any endpoint; see prereg addendum A)."""
    pass


# ----------------------------------------------------------------------------------------------- parsing helpers
def _need(cond, msg):
    if not cond:
        raise Invalid(msg)


def _group(g, where):
    """-> (base, value, positive)"""
    _need(isinstance(g, dict), f"{where}: a group must be an object")
    if "subgroup" in g:
        n = g["subgroup"]
        _need(n in NAMED, f"{where}: unknown subgroup '{n}' (allowed: {', '.join(NAMED)})")
        base, pos = NAMED[n]
        v = None
        if n in VALUED:
            try:
                v = float(g.get("value"))
            except (TypeError, ValueError):
                raise Invalid(f"{where}: subgroup '{n}' needs a numeric \"value\"")
        return (base, v, pos)
    if "column" in g and "level" in g:
        c, lv = g["column"], g["level"]
        _need(c in CATEGORICAL, f"{where}: column '{c}' is not categorical (categorical: {', '.join(CATEGORICAL)})")
        _need(lv in CATEGORICAL[c], f"{where}: level '{lv}' not in {CATEGORICAL[c]}")
        if (c, lv) in TWO_LEVEL:
            base, pos = TWO_LEVEL[(c, lv)]
            return (base, None, pos)
        return (f"{c}={lv}", None, True)
    raise Invalid(f"{where}: a group is {{\"subgroup\": name}} or {{\"column\": categorical column, \"level\": level}}")


def _column(c, columns, where, numeric=True):
    _need(isinstance(c, str) and c in columns, f"{where}: column '{c}' is not in the data dictionary")
    _need(c not in NOT_USABLE, f"{where}: column '{c}' is an identifier")
    if numeric:
        _need(c not in CATEGORICAL, f"{where}: '{c}' is categorical; write it as a group: {{\"group\": {{\"column\": \"{c}\", "
                                    f"\"level\": <one of {CATEGORICAL.get(c)}>}}}}")
    return c


def _sign_word(w, where, allowed):
    _need(w in allowed, f"{where}: must be one of {list(allowed)}, got {w!r}")
    return allowed[w]


def _outcome(o, arm, columns):
    """-> (y-spec dict, factor) ; factor = sign that converts 'exposure direction' into a coefficient sign (A1)."""
    _need(isinstance(o, dict) and "column" in o, "outcome: needs {\"column\": ...}")
    c = o["column"]
    _column(c, columns, "outcome", numeric=False)
    if "level" in o:
        _need(c in CATEGORICAL, f"outcome: 'level' is only for categorical outcomes ({', '.join(CATEGORICAL)})")
        lv = o["level"]
        _need(lv in CATEGORICAL[c], f"outcome: level '{lv}' not in {CATEGORICAL[c]}")
        vs = o.get("versus") or [x for x in CATEGORICAL[c] if x != lv]
        vs = [vs] if isinstance(vs, str) else list(vs)
        _need(all(v in CATEGORICAL[c] and v != lv for v in vs), f"outcome: 'versus' must be other levels of {c}")
        _need(arm == "A2" or "direction" not in o, "outcome: with 'level' the direction is given by the exposure, omit 'direction'")
        return dict(y=c, y_mode="level_vs", level=lv, versus=sorted(vs)), 1
    if c == "diagnosis":
        mode = "ordered"
    elif c in BINARY:
        mode = "binary"
    else:
        _need(c not in CATEGORICAL, f"outcome: '{c}' is categorical; give \"level\" (and optionally \"versus\")")
        mode = "numeric"
    y = dict(y=c, y_mode=mode)
    if arm == "A2":
        _need("direction" not in o, "outcome: in this task give coefficient signs on the exposures, not an outcome direction")
        return y, 1
    d = o.get("direction")
    if c in POLARITY:
        cs = _sign_word(d, f"outcome '{c}' direction", {"worse": 1, "better": -1})
        w = 1 if POLARITY[c]["worse"] == "higher" else -1
        return y, cs * w
    return y, _sign_word(d, f"outcome '{c}' direction", {"higher": 1, "lower": -1})


def _term(e, arm, columns, factor, where):
    """exposure -> (canonical term, coefficient sign on the canonical term)"""
    _need(isinstance(e, dict), f"{where}: must be an object")
    if "group" not in e and e.get("column") in CATEGORICAL and "level" in e:
        # unambiguous shorthand for group membership: {"column": <categorical>, "level": L} == {"group": {...}}
        e = {**{k: v for k, v in e.items() if k not in ("column", "level")}, "group": {"column": e["column"], "level": e["level"]}}
    if "group" in e:
        base, v, pos = _group(e["group"], where + ".group")
        term = ("grp", base, v)
        flip = 1 if pos else -1
        if arm == "A1":
            _need("direction" not in e or e["direction"] == "higher",
                  f"{where}: for a group exposure omit 'direction' (membership is compared with non-membership)")
            return term, factor * flip
        s = _sign_word(e.get("coefficient_sign"), f"{where}.coefficient_sign", {"positive": 1, "negative": -1})
        return term, s * flip
    _column(e.get("column"), columns, where)
    _need(e["column"] not in BINARY, f"{where}: '{e['column']}' is an outcome-type binary column")
    term = ("col", e["column"], None)
    if arm == "A1":
        d = _sign_word(e.get("direction"), f"{where}.direction", {"higher": 1, "lower": -1})
        return term, d * factor
    return term, _sign_word(e.get("coefficient_sign"), f"{where}.coefficient_sign", {"positive": 1, "negative": -1})


def compile_record(rec: dict, arm: str, columns) -> dict:
    """Validate a record and return its canonical test spec; raises Invalid with a readable message."""
    columns = set(columns)
    _need(isinstance(rec, dict), "the record must be a JSON object")
    t = rec.get("type")
    if t == "untypable":
        raise Invalid("untypable")
    _need(t in TYPES, f"type must be one of {list(TYPES)} or 'untypable', got {t!r}")
    y, factor = _outcome(rec.get("outcome"), arm, columns)
    pop = _group(rec["population"], "population") if rec.get("population") else None
    spec = dict(type=t, **y, population=pop, adjust=[], modifier=None, h1_interaction=None)
    if t in ("association", "independent_association", "modification"):
        term, s = _term(rec.get("exposure"), arm, columns, factor, "exposure")
        spec.update(x=[term], s=[s])
    if t == "association":
        _need(not rec.get("adjust"), "association: no 'adjust' (use independent_association for 'independently of')")
        spec["kind"] = "slope"
    elif t == "independent_association":
        adj = rec.get("adjust")
        _need(isinstance(adj, list) and len(adj) > 0, "independent_association: 'adjust' must be a non-empty list of columns")
        for a in adj:
            _column(a, columns, "adjust", numeric=False)
        xs = {spec["x"][0][1]} if spec["x"][0][0] == "col" else set()
        _need(not (set(adj) & (xs | {y["y"]})), "adjust: must not contain the exposure or the outcome")
        spec.update(kind="slope", adjust=sorted(set(adj)))
    elif t == "comparison":
        ex = rec.get("exposures")
        _need(isinstance(ex, list) and len(ex) == 2, "comparison: 'exposures' must list exactly two exposures")
        _need(y["y_mode"] != "level_vs", "comparison: outcome must be a column with a direction")
        k = rec.get("stronger")
        _need(k in (0, 1), "comparison: 'stronger' must be 0 or 1 (index of the exposure claimed stronger)")
        terms = [_term(e, arm, columns, factor, f"exposures[{i}]") for i, e in enumerate(ex)]
        _need(all(tm[0][0] == "col" for tm in terms), "comparison: both exposures must be numeric columns")
        _need(terms[0][0] != terms[1][0], "comparison: the two exposures must differ")
        a, b = terms[k], terms[1 - k]
        spec.update(kind="contrast", x=[a[0], b[0]], s=[a[1], b[1]])
    elif t == "modification":
        _need(spec["x"][0][0] == "col", "modification: the exposure must be a numeric column")
        _need(y["y_mode"] != "level_vs", "modification: outcome must be a column with a direction")
        base, v, pos = _group(rec.get("modifier"), "modifier")
        side = _sign_word(rec.get("stronger_in"), "stronger_in", {"inside": 1, "outside": -1})
        spec.update(kind="interaction", modifier=(base, v), h1_interaction=spec["s"][0] * side * (1 if pos else -1))
    if spec["y_mode"] == "level_vs" and len(spec["versus"]) == 1:
        # 'X lower in CN than in Dementia' == 'X higher in Dementia than in CN': orient two-level comparisons so that
        # the focal level is the later one in the column's level order (logistic z flips sign with y)
        order = CATEGORICAL[spec["y"]]
        if order.index(spec["level"]) < order.index(spec["versus"][0]):
            spec["level"], spec["versus"] = spec["versus"][0], [spec["level"]]
            spec["s"] = [-x for x in spec["s"]]
    return spec


def spec_key(spec: dict) -> str:
    """Canonical string of a spec (for exact-equivalence scoring)."""
    keep = {k: spec.get(k) for k in ("kind", "y", "y_mode", "level", "versus", "x", "s", "adjust", "population",
                                     "modifier", "h1_interaction")}
    if keep["kind"] == "interaction":
        keep["s"] = None          # only the oriented interaction sign enters the test
    return json.dumps(keep, sort_keys=True, default=list)


def compare_to_gold(spec: dict, gold: dict) -> str:
    """'exact' | 'adjust_superset' (valid, includes the gold adjustment set) | 'wrong'"""
    if spec_key(spec) == spec_key(gold):
        return "exact"
    if gold["kind"] == "slope" and gold["adjust"] and spec["kind"] == "slope" and set(gold["adjust"]) <= set(spec["adjust"]):
        g2, s2 = dict(gold), dict(spec)
        g2["adjust"] = s2["adjust"] = []
        if spec_key(g2) == spec_key(s2):
            return "adjust_superset"
    return "wrong"


# ----------------------------------------------------------------------------------------------- execution
def indicator(df: pd.DataFrame, base: str, value) -> pd.Series:
    """Group indicator (1.0 / 0.0, NaN where undefined). amyloid_positive mirrors the E2 generator exactly."""
    if base == "amyloid_positive":
        comp = df["amyloid_cortical_composite_suvr"]
        cut = np.where(df["amyloid_tracer"].eq("FBB"), 1.08, 1.11)
        return pd.Series(np.where(comp.notna(), (comp >= cut).astype(float), np.nan), index=df.index)
    if base == "apoe4_carrier":
        a = df["apoe4_count"]
        return pd.Series(np.where(a.notna(), (a >= 1).astype(float), np.nan), index=df.index)
    if base == "female":
        s = df["sex"]
        return pd.Series(np.where(s.notna(), s.eq("Female").astype(float), np.nan), index=df.index)
    if base == "age_at_least":
        a = df["age"]
        return pd.Series(np.where(a.notna(), (a >= value).astype(float), np.nan), index=df.index)
    if base == "tracer_fbb":
        s = df["amyloid_tracer"]
        return pd.Series(np.where(s.notna(), s.eq("FBB").astype(float), np.nan), index=df.index)
    if "=" in base:
        c, lv = base.split("=", 1)
        s = df[c]
        return pd.Series(np.where(s.notna(), s.eq(lv).astype(float), np.nan), index=df.index)
    raise ValueError(base)


def _z(x):
    return (x - x.mean()) / x.std()


def _x(df, term):
    return df[term[1]].astype(float) if term[0] == "col" else indicator(df, term[1], term[2])


def execute(spec: dict, df: pd.DataFrame) -> dict:
    """Run the compiled test. Returns dict(p, stat, n). One-sided p for the claim's direction."""
    d = df
    if spec["population"]:
        base, v, pos = spec["population"]
        ind = indicator(d, base, v)
        d = d[ind.eq(1.0 if pos else 0.0)]
    t = pd.DataFrame(index=d.index)
    if spec["y_mode"] == "ordered":
        lv = POLARITY["diagnosis"]["ordered_levels"]
        t["y"] = d[spec["y"]].map({k: i for i, k in enumerate(lv)})
    elif spec["y_mode"] == "level_vs":
        keep = d[spec["y"]].isin([spec["level"]] + spec["versus"])
        d, t = d[keep], t[keep]
        t["y"] = d[spec["y"]].eq(spec["level"]).astype(float)
    else:
        t["y"] = d[spec["y"]].astype(float)
    names = []
    for i, term in enumerate(spec["x"]):
        t[f"x{i}"] = _x(d, term)
        names.append(f"x{i}")
    adj_cols = []
    for a in spec["adjust"]:
        if a in CATEGORICAL:
            dm = pd.get_dummies(d[a], prefix=f"adj_{a}", drop_first=True, dtype=float)
            dm.loc[d[a].isna()] = np.nan
            for c in dm:
                t[c] = dm[c]
                adj_cols.append(c)
        else:
            t[f"adj_{a}"] = d[a].astype(float)
            adj_cols.append(f"adj_{a}")
    if spec["kind"] == "interaction":
        t["m"] = indicator(d, *spec["modifier"])
    t = t.dropna()
    # addendum A: a test whose exposure / modifier / outcome is constant in the analysis sample is not estimable;
    # an adjustment column that is constant in the analysis sample is absorbed by the intercept and is dropped (no-op)
    for c in names + (["m"] if spec["kind"] == "interaction" else []) + ["y"]:
        if t[c].nunique() < 2:
            raise NotEstimable(f"{c} is constant in the analysis sample (n {len(t)})")
    adj_cols = [c for c in adj_cols if t[c].nunique() >= 2]
    logit = spec["y_mode"] in ("binary", "level_vs")
    X = pd.DataFrame(index=t.index)
    for c in names:
        X[c] = _z(t[c])
    if spec["kind"] == "interaction":
        X["m"] = t["m"]
        X["x0_m"] = X["x0"] * t["m"]
    for c in adj_cols:
        X[c] = _z(t[c]) if not c.startswith(tuple(f"adj_{k}_" for k in CATEGORICAL)) else t[c]
    X = sm.add_constant(X, has_constant="add")
    fit = (sm.Logit(t["y"], X).fit(disp=0, maxiter=200) if logit else sm.OLS(t["y"], X).fit())
    sf = (lambda s: float(stats.norm.sf(s))) if logit else (lambda s: float(stats.t.sf(s, fit.df_resid)))
    if spec["kind"] == "slope":
        stat = float(fit.tvalues["x0"]) * spec["s"][0]
    elif spec["kind"] == "contrast":
        L = np.zeros(len(fit.params))
        L[list(fit.params.index).index("x0")] = spec["s"][0]
        L[list(fit.params.index).index("x1")] = -spec["s"][1]
        stat = float(np.squeeze(fit.t_test(L).tvalue))
    else:
        stat = float(fit.tvalues["x0_m"]) * spec["h1_interaction"]
    p = sf(stat)
    if not math.isfinite(p):
        p = 1.0
    return dict(p=p, stat=stat, n=int(len(t)))


def load_dataset(ds_dir) -> pd.DataFrame:
    return pd.read_csv(Path(ds_dir) / "adni_pet_cohort.csv", low_memory=False)


def dictionary_columns(ds_dir) -> list:
    m = json.load(open(Path(ds_dir) / "metadata.json"))
    return [c["name"] for c in m["datasets"][0]["columns"]["raw"]]
