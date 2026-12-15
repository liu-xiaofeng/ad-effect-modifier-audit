#!/usr/bin/env python3
"""[XG] extended typed grammar = VERBATIM copy of fig_xd/coverage/scripts/typed_core_db.py (base types association,
independent_association, comparison, modification; unchanged specs and spec keys) + the XG extension at the end of this
file (new types level, ranking, trend, equivalence; optional 'derive' and 'window' blocks). The base part below is not
edited; the extension wraps compile_record / spec_key / execute. No data are printed anywhere in this module.
"""
# ---- BEGIN verbatim base (typed_core_db.py docstring omitted)

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

# [XD-C copy of fig2_typed/scripts/typed_core.py, 2026-11-19] Changes: (1) no AD grammar is loaded at import; configure()
# sets the dictionary of ONE DiscoveryBench table (categorical = text columns with listed levels; binary = 0/1 numeric);
# no named subgroups and no polarity; (2) a binary 0/1 column may be a numeric exposure (1 vs 0); (3) load_table().
POLARITY, CATEGORICAL, BINARY, NOT_USABLE, SUBGROUPS = {}, {}, set(), set(), {}
NAMED, VALUED, TWO_LEVEL = {}, set(), {}


def configure(table_dict):
    """table_dict: one table entry of items.jsonl 'dictionary' (columns with type / levels)."""
    global CATEGORICAL, BINARY, NOT_USABLE
    CATEGORICAL, BINARY, NOT_USABLE = {}, set(), set()
    for c in table_dict["columns"]:
        lv = c.get("levels")
        if c.get("type") == "text":
            if lv:
                CATEGORICAL[c["name"]] = list(lv)
            else:
                NOT_USABLE.add(c["name"])
        elif c.get("type") == "numeric" and lv and set(lv) <= {"0", "1", "0.0", "1.0", "False", "True"}:
            BINARY.add(c["name"])
    return [c["name"] for c in table_dict["columns"]]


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


def load_table(path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False, encoding_errors="replace")


# ---- END verbatim base


# =====================================================================================================================
# XG EXTENSION (2026-11-19; developed on the DEV split only, fig_xg/split.json)
#
# New record types (alpha 0.10 is applied by the caller; every p below is one-sided for the claim):
#   level        one quantity of one column in one group vs a reference: mean (one-sample t), median (exact sign test),
#                proportion of rows meeting a condition (exact binomial); "above" / "below" the reference.
#   ranking      IUT (reject only if every pairwise one-sided test rejects; p = max of the pairwise p):
#                over "exposures": focal exposure(s) have a larger oriented standardized coefficient than |coefficient| of
#                  every competitor, in ONE joint model (pairs: s_f b_f - b_j > 0 and s_f b_f + b_j > 0);
#                over "groups": the focal level (combination of levels of 1-2 categorical columns) has the highest /
#                  lowest mean (Welch t), median (Mann-Whitney), proportion of a binary outcome (two-proportion z) or
#                  row count (conditional binomial) vs every other combination with >= 5 rows;
#                over "columns": the focal numeric column(s) have the highest / lowest mean among listed columns of the
#                  same rows (paired t; Newey-West HAC when a window on a time column is given).
#   trend        outcome vs an ordered time column: increasing / decreasing (slope) or U / inverted_U (quadratic term);
#                time centred and scaled in the analysis sample; rows in time order with an equal-weighted cosine (EWC)
#                long-run variance and t(nu) reference (Lazarus et al. 2018), or cluster-robust SE (t, G-1 df) when a unit
#                column is given. The same EWC t is used for means over a time window (level, ranking over columns).
#   equivalence  TOST for "no association / no difference": numeric outcome -> standardized slope of z(Y) on z(X) within
#                +-0.10; binary outcome -> log odds ratio per SD of X within +-log(1.25); supported if both one-sided tests
#                reject (p = max).
#   derive       optional list of steps before any record: row-wise ratio / difference / sum / mean / log; then at most one
#                group aggregate (group_mean / group_count / group_proportion by 1-2 columns) that replaces the table by
#                the aggregated one (the record may then use only the 'by' columns and the new column).
#   window       {"column": numeric column, "from": a, "to": b} (inclusive) in level / trend / ranking-over-columns only.
# =====================================================================================================================
_compile_base, _execute_base, _spec_key_base = compile_record, execute, spec_key
BASE_KINDS = ("slope", "contrast", "interaction")
TYPES_XG = ("level", "ranking", "trend", "equivalence")
ROW_OPS = {"ratio": 2, "difference": 2, "sum": 0, "mean": 0, "log": 1}   # 0 = two or more arguments
AGG_OPS = ("group_mean", "group_count", "group_proportion")
EQ_MARGIN_SD, EQ_MARGIN_LOGOR = 0.10, math.log(1.25)
MIN_GROUP_N = 5
MIN_TIME_N = 8          # time-ordered tests (trend; HAC means in a window) need >= 8 complete rows
_TRUE, _FALSE = {"1", "1.0", "True", "true"}, {"0", "0.0", "False", "false"}


def _num(v, where):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise Invalid(f"{where}: must be a number, got {v!r}")
    _need(math.isfinite(x), f"{where}: must be finite")
    return x


def _ncol(c, cols, where):
    """a numeric column (incl. binary 0/1 and derived columns)"""
    return _column(c, cols, where, numeric=True)


def _cond(c, cols, where):
    """condition on rows -> ('level', col, value) | ('above'|'below', col, number)"""
    _need(isinstance(c, dict) and "column" in c, f"{where}: a condition is {{\"column\", \"level\"}} or {{\"column\", \"above\"|\"below\": number}}")
    col = c["column"]
    _need(isinstance(col, str) and col in cols, f"{where}: column '{col}' is not in the data dictionary")
    _need(col not in NOT_USABLE, f"{where}: column '{col}' is an identifier")
    if "level" in c:
        lv = str(c["level"])
        if col in CATEGORICAL:
            _need(lv in CATEGORICAL[col], f"{where}: level '{lv}' not in {CATEGORICAL[col]}")
            return ("level", col, lv)
        _need(col in BINARY, f"{where}: 'level' needs a categorical or binary column")
        _need(lv in _TRUE | _FALSE, f"{where}: a binary column has levels 1 / 0")
        return ("level", col, 1.0 if lv in _TRUE else 0.0)
    ks = [k for k in ("above", "below") if k in c]
    _need(len(ks) == 1, f"{where}: give exactly one of 'level', 'above', 'below'")
    _ncol(col, cols, where)
    return (ks[0], col, _num(c[ks[0]], f"{where}.{ks[0]}"))


def _window(w, cols, where="window"):
    """{"column", "from", "to"}; one bound may be omitted (open-ended, e.g. 'from 1700 BCE onwards')"""
    _need(isinstance(w, dict) and "column" in w, f"{where}: {{\"column\": numeric column, \"from\": a, \"to\": b}}")
    _ncol(w["column"], cols, where)
    _need(w.get("from") is not None or w.get("to") is not None, f"{where}: give 'from', 'to' or both")
    a = _num(w["from"], f"{where}.from") if w.get("from") is not None else None
    b = _num(w["to"], f"{where}.to") if w.get("to") is not None else None
    _need(a is None or b is None or a <= b, f"{where}: 'from' must not exceed 'to'")
    return (w["column"], a, b)


def _derive(steps, cols):
    """-> (normalised steps, columns available to the record)"""
    _need(isinstance(steps, list) and steps, "derive: must be a non-empty list of steps")
    cols, out, agg = set(cols), [], None
    for i, s in enumerate(steps):
        w = f"derive[{i}]"
        _need(isinstance(s, dict), f"{w}: must be an object")
        name, op = s.get("name"), s.get("op")
        _need(isinstance(name, str) and name.strip() and name not in cols, f"{w}: 'name' must be a NEW column name")
        if op in ROW_OPS:
            _need(agg is None, f"{w}: row-wise steps come before the group aggregate")
            args = s.get("args")
            k = ROW_OPS[op]
            _need(isinstance(args, list) and (len(args) == k if k else len(args) >= 2),
                  f"{w}: '{op}' takes {k if k else 'two or more'} column(s) in 'args'")
            for a in args:
                _ncol(a, cols, f"{w}.args")
            out.append(dict(name=name, op=op, args=list(args)))
        elif op in AGG_OPS:
            _need(agg is None, f"{w}: at most one group aggregate")
            by = s.get("by")
            by = [by] if isinstance(by, str) else by
            _need(isinstance(by, list) and 1 <= len(by) <= 2, f"{w}: 'by' must list 1 or 2 columns")
            for b in by:
                _column(b, cols, f"{w}.by", numeric=False)
            st = dict(name=name, op=op, by=list(by), column=None, condition=None)
            if op == "group_mean":
                st["column"] = _ncol(s.get("column"), cols, f"{w}.column")
            if op == "group_proportion":
                st["condition"] = _cond(s.get("condition"), cols, f"{w}.condition")
            agg = st
            out.append(st)
        else:
            raise Invalid(f"{w}: op must be one of {list(ROW_OPS) + list(AGG_OPS)}")
        cols.add(name)
    if agg:
        cols = set(agg["by"]) | {agg["name"]}
    return out, cols


def _outcome_col(o, cols, where="outcome"):
    _need(isinstance(o, dict) and "column" in o, f"{where}: needs {{\"column\": ...}}")
    return _ncol(o["column"], cols, where)


def _exposure_any(e, cols, where):
    """exposure without a required direction (equivalence): -> canonical term"""
    _need(isinstance(e, dict), f"{where}: must be an object")
    if "group" not in e and e.get("column") in CATEGORICAL and "level" in e:
        e = {"group": {"column": e["column"], "level": e["level"]}}
    if "group" in e:
        base, v, pos = _group(e["group"], where + ".group")
        return ("grp", base, v), (1 if pos else -1)
    _ncol(e.get("column"), cols, where)
    return ("col", e["column"], None), 1


def _check_pop_cols(pop, cols):
    if pop and "=" in pop[0]:
        _need(pop[0].split("=", 1)[0] in cols, "population: its column is not available (after the group aggregate?)")


def compile_record(rec: dict, arm: str, columns) -> dict:
    """Base types -> unchanged base spec (plus 'derive' when used); new types -> XG spec. Raises Invalid."""
    _need(isinstance(rec, dict), "the record must be a JSON object")
    cols0 = set(columns)
    der, cols = (None, cols0)
    if rec.get("derive") is not None:
        der, cols = _derive(rec["derive"], cols0)
    t = rec.get("type")
    if t not in TYPES_XG:
        _need("window" not in rec, f"'window' is not allowed for type {t!r}")
        spec = _compile_base({k: v for k, v in rec.items() if k != "derive"}, arm, cols)
        _check_pop_cols(spec.get("population"), cols)
        if der:
            spec["derive"] = der
        return spec
    pop = _group(rec["population"], "population") if rec.get("population") else None
    _check_pop_cols(pop, cols)
    spec = dict(type=t, population=pop, derive=der)
    if t == "level":
        q = rec.get("quantity")
        _need(q in ("mean", "median", "proportion"), "level: 'quantity' must be mean, median or proportion")
        side = _sign_word(rec.get("direction"), "level.direction", {"above": 1, "below": -1})
        ref = _num(rec.get("reference"), "level.reference")
        if q == "proportion":
            _need(0 < ref < 1, "level: a proportion reference must be strictly between 0 and 1")
            cond, y = _cond(rec.get("condition"), cols, "level.condition"), None
        else:
            _need("condition" not in rec, "level: 'condition' is only for quantity 'proportion'")
            y, cond = _outcome_col(rec.get("outcome"), cols), None
        win = _window(rec["window"], cols) if rec.get("window") else None
        spec.update(kind="level", quantity=q, y=y, condition=cond, reference=ref, side=side, window=win)
    elif t == "trend":
        tm = rec.get("time")
        tm = tm.get("column") if isinstance(tm, dict) else tm
        _ncol(tm, cols, "trend.time")
        y = _outcome_col(rec.get("outcome"), cols)
        _need(y != tm, "trend: outcome and time must differ")
        shape = rec.get("shape")
        _need(shape in ("increasing", "decreasing", "inverted_U", "U"), "trend: 'shape' must be increasing, decreasing, inverted_U or U")
        win = None
        if rec.get("window"):
            w = dict(rec["window"])
            w.setdefault("column", tm)
            win = _window(w, cols)
            _need(win[0] == tm, "trend: the window must be on the time column")
        cl = rec.get("cluster")
        if cl is not None:
            _column(cl, cols, "trend.cluster", numeric=False)
        spec.update(kind="trend", time=tm, y=y, shape=shape, window=win, cluster=cl)
    elif t == "equivalence":
        term, _ = _exposure_any(rec.get("exposure"), cols, "exposure")
        o = rec.get("outcome")
        _need(isinstance(o, dict) and "column" in o, "outcome: needs {\"column\": ...}")
        if "level" in o:
            y, _f = _outcome(o, "A2", cols)      # level-versus outcome (direction not needed for equivalence)
        else:
            c = _column(o["column"], cols, "outcome", numeric=False)
            _need(c not in CATEGORICAL, f"outcome: '{c}' is categorical; give \"level\" (and optionally \"versus\")")
            y = dict(y=c, y_mode="binary" if c in BINARY else "numeric")
        adj = rec.get("adjust") or []
        _need(isinstance(adj, list), "equivalence: 'adjust' must be a list")
        for a in adj:
            _column(a, cols, "adjust", numeric=False)
        _need(not (set(adj) & ({term[1]} | {y["y"]})), "adjust: must not contain the exposure or the outcome")
        logit = y["y_mode"] in ("binary", "level_vs")
        spec.update(kind="equivalence", x=[term], adjust=sorted(set(adj)), **y,
                    margin=EQ_MARGIN_LOGOR if logit else EQ_MARGIN_SD)
    elif t == "ranking":
        over = rec.get("over")
        _need(over in ("exposures", "groups", "columns"), "ranking: 'over' must be exposures, groups or columns")
        if over == "exposures":
            foc = rec.get("focal")
            foc = [foc] if isinstance(foc, dict) else foc
            comp = rec.get("competitors")
            _need(isinstance(foc, list) and foc and isinstance(comp, list) and comp,
                  "ranking over exposures: 'focal' (exposure or list) and 'competitors' (non-empty list) are required")
            y, factor = _outcome(rec.get("outcome"), arm, cols)
            _need(y["y_mode"] != "level_vs", "ranking over exposures: the outcome must be a column with a direction")
            ft = [_term(e, arm, cols, factor, f"focal[{i}]") for i, e in enumerate(foc)]
            ct = [_exposure_any(e, cols, f"competitors[{i}]")[0] for i, e in enumerate(comp)]
            allt = [x[0] for x in ft] + ct
            _need(all(x[0] == "col" for x in allt), "ranking over exposures: every exposure must be a numeric column")
            _need(len(set(allt)) == len(allt), "ranking over exposures: focal and competitor columns must all differ")
            adj = rec.get("adjust") or []
            for a in adj:
                _column(a, cols, "adjust", numeric=False)
            spec.update(kind="rank_exposures", **y, focal=[x[0] for x in ft], s=[x[1] for x in ft], competitors=ct,
                        adjust=sorted(set(adj)))
        elif over == "groups":
            by = rec.get("group_by")
            by = [by] if isinstance(by, str) else by
            _need(isinstance(by, list) and 1 <= len(by) <= 2, "ranking over groups: 'group_by' must list 1 or 2 categorical columns")
            foc = rec.get("focal")
            foc = [foc] if isinstance(foc, str) else foc
            _need(isinstance(foc, list) and len(foc) == len(by), "ranking over groups: 'focal' gives one level per group_by column")
            for b, lv in zip(by, foc):
                _need(b in CATEGORICAL or b in BINARY, f"ranking over groups: '{b}' must be categorical or binary")
                _need(b not in CATEGORICAL or str(lv) in CATEGORICAL[b], f"ranking over groups: level '{lv}' not in {CATEGORICAL.get(b)}")
            q = rec.get("quantity")
            _need(q in ("mean", "median", "proportion", "count"), "ranking over groups: 'quantity' must be mean, median, proportion or count")
            y = None
            if q != "count":
                y = _outcome_col(rec.get("outcome"), cols)
                _need(q != "proportion" or y in BINARY or (der and y in {s["name"] for s in der}),
                      "ranking over groups: 'proportion' needs a binary 0/1 outcome")
            ext = _sign_word(rec.get("extreme"), "ranking.extreme", {"highest": 1, "lowest": -1})
            spec.update(kind="rank_groups", by=list(by), focal=[str(x) for x in foc], quantity=q, y=y, side=ext)
        else:
            foc = rec.get("focal")
            foc = [foc] if isinstance(foc, str) else foc
            comp = rec.get("competitors")
            _need(isinstance(foc, list) and foc and isinstance(comp, list) and comp,
                  "ranking over columns: 'focal' and 'competitors' list numeric columns")
            for c in foc + comp:
                _ncol(c, cols, "ranking over columns")
            _need(len(set(foc + comp)) == len(foc + comp), "ranking over columns: columns must all differ")
            ext = _sign_word(rec.get("extreme"), "ranking.extreme", {"highest": 1, "lowest": -1})
            win = _window(rec["window"], cols) if rec.get("window") else None
            spec.update(kind="rank_columns", focal=list(foc), competitors=list(comp), side=ext, window=win)
    return spec


def spec_key(spec: dict) -> str:
    if spec.get("kind") in BASE_KINDS and not spec.get("derive"):
        return _spec_key_base(spec)                     # identical keys to the original grammar
    keep = dict(spec)
    if keep.get("kind") in ("rank_exposures", "rank_groups", "rank_columns"):
        for k in ("competitors",):
            if isinstance(keep.get(k), list):
                keep[k] = sorted(keep[k], key=str)
    return json.dumps(keep, sort_keys=True, default=list)


def compare_to_gold(spec: dict, gold: dict) -> str:
    return "exact" if spec_key(spec) == spec_key(gold) else "wrong"


# ----------------------------------------------------------------------------------------------- XG execution
def apply_derive(df: pd.DataFrame, steps) -> pd.DataFrame:
    d = df.copy()
    f = lambda c: pd.to_numeric(d[c], errors="coerce")  # noqa: E731
    for s in steps:
        op = s["op"]
        if op == "ratio":
            b = f(s["args"][1])
            d[s["name"]] = f(s["args"][0]) / b.where(b != 0)
        elif op == "difference":
            d[s["name"]] = f(s["args"][0]) - f(s["args"][1])
        elif op == "sum":
            d[s["name"]] = pd.concat([f(a) for a in s["args"]], axis=1).sum(axis=1, min_count=len(s["args"]))
        elif op == "mean":
            m = pd.concat([f(a) for a in s["args"]], axis=1)
            d[s["name"]] = m.mean(axis=1).where(m.notna().all(axis=1))
        elif op == "log":
            a = f(s["args"][0])
            d[s["name"]] = np.log(a.where(a > 0))
        else:
            g = d.dropna(subset=s["by"]).groupby(s["by"], sort=True)
            if op == "group_mean":
                r = g[s["column"]].apply(lambda x: pd.to_numeric(x, errors="coerce").mean())
            elif op == "group_count":
                r = g.size()
            else:
                r = g.apply(lambda x: _cond_ind(x, s["condition"]).mean())
            d = r.rename(s["name"]).reset_index()
    return d


def _cond_ind(d, cond):
    kind, col, v = cond
    x = d[col]
    if kind == "level":
        if isinstance(v, float):
            xx = pd.to_numeric(x.map(lambda z: {True: 1.0, False: 0.0}.get(z, z)), errors="coerce")
            return pd.Series(np.where(xx.notna(), (xx == v).astype(float), np.nan), index=d.index)
        return pd.Series(np.where(x.notna(), x.astype(str).eq(v).astype(float), np.nan), index=d.index)
    xx = pd.to_numeric(x, errors="coerce")
    return pd.Series(np.where(xx.notna(), ((xx > v) if kind == "above" else (xx < v)).astype(float), np.nan), index=d.index)


def _subset(d, spec):
    if spec.get("population"):
        base, v, pos = spec["population"]
        d = d[indicator(d, base, v).eq(1.0 if pos else 0.0)]
    w = spec.get("window")
    if w:
        tcol = pd.to_numeric(d[w[0]], errors="coerce")
        keep = tcol.notna()
        if w[1] is not None:
            keep &= tcol >= w[1]
        if w[2] is not None:
            keep &= tcol <= w[2]
        d = d[keep]
    return d


def _fl(s):
    return pd.to_numeric(s.map(lambda z: {True: 1.0, False: 0.0}.get(z, z)) if s.dtype == object else s, errors="coerce").astype(float)


def _nw_lags(n):
    return max(1, int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0))))


def _ewc_fit(y, X):
    """OLS with an equal-weighted cosine (EWC) long-run variance (Lazarus, Lewis, Stock & Watson 2018, JBES): rows in time
    order; nu = max(2, floor(0.4 T^(2/3))) cosine terms; t reference with nu df. -> (beta, se, nu)"""
    y, X = np.asarray(y, float), np.asarray(X, float)
    T = len(y)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    S = X * (y - X @ beta)[:, None]
    nu = max(2, int(math.floor(0.4 * T ** (2.0 / 3.0))))
    tt = (np.arange(1, T + 1) - 0.5) / T
    Lam = np.array([math.sqrt(2.0 / T) * (np.cos(math.pi * j * tt) @ S) for j in range(1, nu + 1)])
    Om = Lam.T @ Lam / nu
    Qi = np.linalg.inv(X.T @ X / T)
    se = np.sqrt(np.clip(np.diag(Qi @ Om @ Qi / T), 0, None))
    return beta, se, nu


def _mean_test(x, side, hac=False):
    """one-sided test of mean(x) * side > 0 ; returns (p, stat)"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < (MIN_TIME_N if hac else 3) or np.nanstd(x) == 0:
        raise NotEstimable(f"too few values or no variation (n {len(x)})")
    if hac:     # time-ordered rows: EWC long-run variance, t with nu df
        b, se, nu = _ewc_fit(x, np.ones((len(x), 1)))
        if not se[0] > 0:
            raise NotEstimable("zero long-run variance")
        z = float(b[0] / se[0]) * side
        return float(stats.t.sf(z, nu)), z
    t = float(np.mean(x) / (np.std(x, ddof=1) / math.sqrt(len(x)))) * side
    return float(stats.t.sf(t, len(x) - 1)), t


def _iut(ps):
    ps = [p for p in ps]
    if not ps:
        raise NotEstimable("no competitor to compare with")
    return max(ps)


def execute(spec: dict, df: pd.DataFrame) -> dict:
    d = apply_derive(df, spec["derive"]) if spec.get("derive") else df
    k = spec["kind"]
    if k in BASE_KINDS:
        return _execute_base(spec, d)
    d = _subset(d, spec)
    if k == "level":
        if spec["quantity"] == "proportion":
            ind = _cond_ind(d, spec["condition"]).dropna()
            n, x = int(len(ind)), int(ind.sum())
            if n < 3:
                raise NotEstimable(f"n {n}")
            alt = "greater" if spec["side"] > 0 else "less"
            p = float(stats.binomtest(x, n, spec["reference"], alternative=alt).pvalue)
            return dict(p=p, stat=x / n - spec["reference"], n=n)
        y = _fl(d[spec["y"]]).dropna()
        if spec["quantity"] == "mean":
            hac = bool(spec.get("window"))
            if hac:
                y = _fl(d.sort_values(spec["window"][0])[spec["y"]]).dropna()
            p, st = _mean_test(y - spec["reference"], spec["side"], hac=hac)
            return dict(p=p, stat=st, n=int(len(y)))
        diff = y - spec["reference"]
        up, dn = int((diff > 0).sum()), int((diff < 0).sum())
        if up + dn < 3:
            raise NotEstimable("fewer than 3 values differ from the reference")
        p = float(stats.binomtest(up, up + dn, 0.5, alternative="greater" if spec["side"] > 0 else "less").pvalue)
        return dict(p=p, stat=up / (up + dn) - 0.5, n=up + dn)
    if k == "trend":
        t = pd.DataFrame({"t": _fl(d[spec["time"]]), "y": _fl(d[spec["y"]])})
        if spec.get("cluster"):
            t["g"] = d[spec["cluster"]]
        t = t.dropna().sort_values("t")
        if len(t) < MIN_TIME_N or t["t"].nunique() < 3 or t["y"].nunique() < 2:
            raise NotEstimable(f"n {len(t)}")
        tc = (t["t"] - t["t"].mean()) / t["t"].std()
        X = pd.DataFrame({"t1": tc})
        quad = spec["shape"] in ("U", "inverted_U")
        if quad:
            X["t2"] = tc ** 2 - (tc ** 2).mean()
        X = sm.add_constant(X, has_constant="add")
        sgn = {"increasing": 1, "decreasing": -1, "U": 1, "inverted_U": -1}[spec["shape"]]
        col = "t2" if quad else "t1"
        if spec.get("cluster"):
            fit = sm.OLS(t["y"], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(t["g"])[0]}, use_t=True)
            df_ = getattr(fit, "df_resid_inference", None) or fit.df_resid
            z = float(fit.tvalues[col]) * sgn
        else:   # time-ordered rows: EWC long-run variance, t with nu df
            b, se, df_ = _ewc_fit(t["y"].to_numpy(), X.to_numpy())
            j = list(X.columns).index(col)
            if not se[j] > 0:
                raise NotEstimable("zero long-run variance")
            z = float(b[j] / se[j]) * sgn
        return dict(p=float(stats.t.sf(z, df_)), stat=z, n=int(len(t)))
    if k == "equivalence":
        t = pd.DataFrame(index=d.index)
        if spec["y_mode"] == "level_vs":
            keep = d[spec["y"]].isin([spec["level"]] + spec["versus"])
            d = d[keep]
            t = t.loc[keep]
            t["y"] = d[spec["y"]].eq(spec["level"]).astype(float)
        else:
            t["y"] = _fl(d[spec["y"]])
        t["x"] = _x(d, spec["x"][0]) if spec["x"][0][0] == "grp" else _fl(d[spec["x"][0][1]])
        adj = []
        for a in spec["adjust"]:
            if a in CATEGORICAL:
                dm = pd.get_dummies(d[a], prefix=f"adj_{a}", drop_first=True, dtype=float)
                dm.loc[d[a].isna()] = np.nan
                for c in dm:
                    t[c] = dm[c]
                    adj.append(c)
            else:
                t[f"adj_{a}"] = _fl(d[a])
                adj.append(f"adj_{a}")
        t = t.dropna()
        if len(t) < 10 or t["x"].nunique() < 2 or t["y"].nunique() < 2:
            raise NotEstimable(f"n {len(t)}")
        adj = [c for c in adj if t[c].nunique() >= 2]
        logit = spec["y_mode"] in ("binary", "level_vs")
        X = pd.DataFrame({"x": _z(t["x"])})
        for c in adj:
            X[c] = t[c] if c.startswith(tuple(f"adj_{a}_" for a in CATEGORICAL)) else _z(t[c])
        X = sm.add_constant(X, has_constant="add")
        if logit:
            fit = sm.Logit(t["y"], X).fit(disp=0, maxiter=200)
            sf = lambda s: float(stats.norm.sf(s))  # noqa: E731
        else:
            fit = sm.OLS(_z(t["y"]), X).fit()
            sf = lambda s: float(stats.t.sf(s, fit.df_resid))  # noqa: E731
        b, se, m = float(fit.params["x"]), float(fit.bse["x"]), spec["margin"]
        p = max(sf((b + m) / se), sf((m - b) / se))
        return dict(p=p if math.isfinite(p) else 1.0, stat=b, n=int(len(t)))
    if k == "rank_exposures":
        t = pd.DataFrame(index=d.index)
        if spec["y_mode"] == "ordered":
            raise NotEstimable("ordered outcome")
        t["y"] = _fl(d[spec["y"]])
        names = []
        for i, term in enumerate(spec["focal"] + spec["competitors"]):
            t[f"x{i}"] = _fl(d[term[1]])
            names.append(f"x{i}")
        for a in spec["adjust"]:
            t[f"adj_{a}"] = _fl(d[a]) if a not in CATEGORICAL else d[a]
        t = t.dropna()
        for c in names + ["y"]:
            if len(t) < 10 or t[c].nunique() < 2:
                raise NotEstimable(f"{c} constant or n {len(t)}")
        X = pd.DataFrame({c: _z(t[c]) for c in names})
        for a in spec["adjust"]:
            if a in CATEGORICAL:
                X = X.join(pd.get_dummies(t[f"adj_{a}"], prefix=f"adj_{a}", drop_first=True, dtype=float))
            elif t[f"adj_{a}"].nunique() >= 2:
                X[f"adj_{a}"] = _z(t[f"adj_{a}"])
        X = sm.add_constant(X, has_constant="add")
        logit = spec["y_mode"] == "binary"
        fit = sm.Logit(t["y"], X).fit(disp=0, maxiter=200) if logit else sm.OLS(t["y"], X).fit()
        sf = (lambda s: float(stats.norm.sf(s))) if logit else (lambda s: float(stats.t.sf(s, fit.df_resid)))
        idx = list(fit.params.index)
        nf = len(spec["focal"])
        ps = []
        for i in range(nf):
            for j in range(nf, len(names)):
                for sj in (1, -1):
                    L = np.zeros(len(idx))
                    L[idx.index(f"x{i}")] = spec["s"][i]
                    L[idx.index(f"x{j}")] = -sj
                    ps.append(sf(float(np.squeeze(fit.t_test(L).tvalue))))
        return dict(p=_iut(ps), stat=None, n=int(len(t)))
    if k == "rank_groups":
        t = d.dropna(subset=spec["by"]).copy()
        for b in spec["by"]:                     # binary group_by columns: labels "1" / "0"
            if b in BINARY:
                t[b] = _fl(t[b]).map({1.0: "1", 0.0: "0"})
        t = t.dropna(subset=spec["by"])
        key = t[spec["by"]].astype(str).agg("|".join, axis=1) if len(spec["by"]) > 1 else t[spec["by"][0]].astype(str)
        focal = "|".join("1" if (b in BINARY and f in _TRUE) else "0" if (b in BINARY and f in _FALSE) else f
                         for b, f in zip(spec["by"], spec["focal"]))
        if spec["quantity"] != "count":
            t["_y"] = _fl(t[spec["y"]])
            ok = t["_y"].notna()
            t, key = t[ok], key[ok]
        sizes = key.value_counts()
        if focal not in sizes.index or sizes[focal] < MIN_GROUP_N:
            raise NotEstimable("focal group missing or fewer than 5 rows")
        comps = [g for g in sizes.index if g != focal and sizes[g] >= MIN_GROUP_N]
        side, ps = spec["side"], []
        for g in comps:
            if spec["quantity"] == "count":
                nf, ng = int(sizes[focal]), int(sizes[g])
                ps.append(float(stats.binomtest(nf, nf + ng, 0.5, alternative="greater" if side > 0 else "less").pvalue))
                continue
            a, b = t.loc[key == focal, "_y"].to_numpy(), t.loc[key == g, "_y"].to_numpy()
            if spec["quantity"] == "mean":
                r = stats.ttest_ind(a, b, equal_var=False, alternative="greater" if side > 0 else "less")
                ps.append(float(r.pvalue) if math.isfinite(r.pvalue) else 1.0)
            elif spec["quantity"] == "median":
                r = stats.mannwhitneyu(a, b, alternative="greater" if side > 0 else "less")
                ps.append(float(r.pvalue))
            else:
                pa, pb = a.mean(), b.mean()
                se = math.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
                z = ((pa - pb) / se * side) if se > 0 else (math.inf if (pa - pb) * side > 0 else -math.inf)
                ps.append(float(stats.norm.sf(z)))
        return dict(p=_iut(ps), stat=None, n=int(len(t)), n_competitors=len(comps))
    if k == "rank_columns":
        t = d.sort_values(spec["window"][0]) if spec.get("window") else d
        hac = bool(spec.get("window"))
        ps, ns = [], []
        for f_ in spec["focal"]:
            for c in spec["competitors"]:
                diff = (_fl(t[f_]) - _fl(t[c])).dropna()
                ps.append(_mean_test(diff, spec["side"], hac=hac)[0])
                ns.append(len(diff))
        return dict(p=_iut(ps), stat=None, n=int(min(ns)))
    raise ValueError(k)
