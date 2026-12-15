#!/usr/bin/env python3
"""P4 execution layer (WP5, 2026-11-20). Design: main/grammar/P4_records.md.

Wraps the engine snapshot in main/engine/ (exec_core: per-tracer amyloid cut-offs, chunk(); typed_core conventions:
OLS / logistic, z-scored predictors on the analysis sample, one-sided p; evalues: mixture-LR chunk e-values, e-BH).
Nothing in the snapshot is edited. Adds:
  compile_claim(ann, columns)  guideline-v1 annotation -> P4 record (deterministic; no model step)
  readings R2 (interaction), R1 (within named group), ME (paired main effect on the R2 sample), EQ (equivalence of
  the interaction, M-null), each with column options x scale options; continuous and multi-level modifiers;
  group-valued exposures.
  chunk / sample / execute per spec; evaluate() per claim (product over chunks, min over options, pooled standardised
  effects); ebh_flags(); verdicts() (D5 / D6 three-way verdicts).
Design decisions (main/provenance/decisions_design_20261121.txt): D1 HC3 is the default variance of OLS readings
(CONFIG['cov']; 'nonrobust' = sensitivity; logistic always model-based). D2 scale reading on R2 and ME. D3 no adjustment
(CONFIG['adjust'] = ADJUST_SENS for the sensitivity analysis). D4 multi-level modifiers as in P4_records.md. D5 / D6
bounds +-0.15 SD (binary log 1.5), 90% CI, discovery takes precedence.
No data are printed anywhere in this module.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.dont_write_bytecode = True
ENGINE = Path(__file__).resolve().parent
MAIN = ENGINE.parent
sys.path.insert(0, str(ENGINE / "fig3/scripts/harmonise"))
sys.path.insert(0, str(ENGINE / "fig3/scripts/stats"))
import exec_core as ec  # noqa: E402  (snapshot; patches typed_core.indicator with per-tracer cut-offs)
import evalues as ev  # noqa: E402

tc = ec.tc
for _m in (ec, ev, tc):                       # P4 must run only the snapshot copy
    assert str(Path(_m.__file__).resolve()).startswith(str(ENGINE)), _m.__file__

GRAMMAR = MAIN / "grammar"
POL = json.load(open(GRAMMAR / "polarity_P4.json"))["outcomes"]
GRAMMAR_FILE = None


def load_grammar(path=None):
    """Load the concept map (default: grammar/concept_columns_P4.json, the PRIMARY strict grammar). D25c: the proxy
    sensitivity list uses grammar/concept_columns_P4_proxy.json. Sets the module-level tables used by compile_claim."""
    global CC, CONCEPTS, ROI_RX, LEVEL_RX, DEFAULT_DIR, POS_SUFFIX, POS_COLS, EXCLUDE, INSTR_COL, GRAMMAR_FILE
    GRAMMAR_FILE = Path(path) if path else GRAMMAR / "concept_columns_P4.json"
    CC = json.load(open(GRAMMAR_FILE))
    CONCEPTS, ROI_RX, LEVEL_RX = CC["concepts"], CC["roi_regex"], CC["level_regex"]
    DEFAULT_DIR = CC["default_direction"]
    POS_SUFFIX, POS_COLS = tuple(CC["positive_by_definition"]["suffixes"]), set(CC["positive_by_definition"]["columns"])
    EXCLUDE = {k: set(v) for k, v in CC.get("cohort_column_exclusions", {}).items() if not k.startswith("_")}   # D14
    INSTR_COL = {k: v for k, v in CC.get("instrument_equivalent_columns", {}).items() if not k.startswith("_")}  # D13


load_grammar()

# ---- decisions exposed as parameters (P4_records.md [decide] items); defaults = WP5 proposal
# D1: cov 'HC3' primary for OLS readings ('nonrobust' = sensitivity). D3: adjust () primary; ADJUST_SENS = sensitivity set.
ADJUST_SENS = ("age", "sex", "education_years")
CONFIG = dict(cov="HC3", scale_R2=True, scale_ME=True, scale_R1=True, adjust=(), eq_margin_sd=0.15, eq_margin_logor=math.log(1.5),
              eq_alpha=0.05)
N_MIN, CLASS_MIN = ec.N_MIN, ec.CLASS_MIN          # 30, 10 (snapshot eligibility)
BINARY_Y = set(tc.BINARY)
ORDERED = tc.POLARITY["diagnosis"]["ordered_levels"]  # CN, MCI, Dementia


class Untestable(Exception):
    pass


class NotEstimable(Exception):
    pass


# ================================================================================================ text parsing
def _rx(p, s):
    return re.search(p, s or "", flags=re.I) is not None


def parse_levels(text, kind):
    """Levels named in a text (ordered rules; matched spans are consumed so 'unimpaired' is not 'impaired')."""
    s, out = text or "", []
    for rule in LEVEL_RX[kind]:
        pat, lv = rule[0], rule[1]
        if len(rule) > 2 and rule[2] == "only_if_none" and out:
            continue                               # D24d: "MCI patients" = MCI only
        if re.search(pat, s, flags=re.I):
            out += [x for x in lv if x not in out]
            s = re.sub(pat, " ", s, flags=re.I)
    return out


FEMALE_RX, MALE_RX = r"\bwom[ae]n\b|\bfemales?\b|\bgirls?\b", r"\bm[ae]n\b|\bmales?\b|\bboys?\b"
NONCARRIER_RX = (r"non[- ]?carrier|non[- ]?(apoe[- ]?)?(ε|e|epsilon)4|(ε|e|epsilon)4[-−](?![a-z])|apoe4[-−](?![a-z])|"
                 r"without (the )?(apoe )?(ε|e|epsilon)4|(ε|e|epsilon)4[- ]negative")
CARRIER_RX = r"carrier|homozyg|heterozyg|(ε|e|epsilon)4|apoe4"
AMYNEG_RX = r"negativ|\bA[-−](?![a-zβ])|Aβ[-−](?![a-z])|amyloid ?[-−](?![a-z])|non[- ]?elevated|normal amyloid"
AMYPOS_RX = r"positiv|\bA\+|Aβ\+|amyloid[- ]?\+|elevated|abnormal"
OTHER_DEMENTIA_RX = (r"lewy|\bDLB\b|frontotemporal|\bb?v?FTD\b|\bFTLD\b|vascular dementia|\bVaD\b|parkinson|\bPDD?\b|"
                     r"non[- ]?AD\b|non[- ]?alzheimer|corticobasal|\bPSP\b|semantic dementia|progressive aphasia|\bPPA\b")
APOE_E2_RX = r"(\u03b5|\be|epsilon|apoe)\s?2(?!\d)"
APOE_E3_RX = r"(\u03b5|\be|epsilon|apoe)\s?3(?!\d)"
APOE_E4_RX = r"(\u03b5|\be|epsilon|apoe)\s?4(?!\d)|carrier"
AGE_OLD_RX = r"oldest|elderly|advanced age|late[- ]?life|older"
AGE_YOUNG_RX = r"mid[- ]?life|middle[- ]aged|middle age|younger"
AMY_BURDEN_HIGH_RX = r"(high|higher|greater|more|increas)\w*\s+(amyloid|A\u03b2|burden|load|level|deposition)|(amyloid|A\u03b2)\s+(burden|load|level|deposition)\s+(was|is)?\s*(high|higher|greater)|^\s*(high|higher|greater)\b"
AMY_BURDEN_LOW_RX = r"(low|lower|less|reduced|decreas)\w*\s+(amyloid|A\u03b2|burden|load|level|deposition)|^\s*(low|lower|less)\b"
HIGH_RX = r"higher|\bhigh\b|greater|\bmore\b|older|increas|elevated|advanced|\blonger\b"
LOW_RX = r"lower|\blow\b|\bless\b|fewer|younger|decreas|\bshorter\b"


def _side_binary(text, pos_rx, neg_rx):
    """+1 inside (positive group) / -1 complement; negative patterns are checked first (they contain the positive)."""
    if _rx(neg_rx, text):
        return -1
    if _rx(pos_rx, text):
        return 1
    return None


def _side_cont(text):
    t = (text or "").strip().lower()
    if t in ("higher m", "high m"):
        return 1
    if t in ("lower m", "low m"):
        return -1
    hi, lo = _rx(HIGH_RX, t), _rx(LOW_RX, t)
    if hi and not lo:
        return 1
    if lo and not hi:
        return -1
    return None


def _side_age(text):
    """D24d: age phrasing -> +1 older / -1 younger (mid-life = younger, late-life / elderly / oldest = older)."""
    old, young = _rx(AGE_OLD_RX, text), _rx(AGE_YOUNG_RX, text)
    if old and not young:
        return 1
    if young and not old:
        return -1
    return _side_cont(text)


def _age_cut(*texts):
    for t in texts:
        m = re.search(r"(\d{2})(\.\d)?\s*(years|yrs|y\b)?", t or "")
        if m and 40 <= int(m.group(1)) <= 95:
            return float(m.group(1))
    return None


# ================================================================================================ compilation
def _concept_columns(code, text, columns):
    c = CONCEPTS.get(code)
    if c is None:
        raise Untestable(f"unknown_concept:{code}")
    if c.get("group"):
        return [("grp", c["group"], None)]
    cols = list(c.get("columns", []))
    fam = c.get("roi_family")
    if fam:
        roi = [f"{fam}_suvr_{r}" for r, p in ROI_RX.items() if _rx(p, text) and f"{fam}_suvr_{r}" in columns]
        if roi:
            cols = roi
    hits, matched = [], False
    for rule in c.get("text_rules", []):
        pat, cc = rule[0], rule[1]
        if _rx(pat, text):
            if len(rule) > 2 and rule[2] == "veto":       # D24e: named instrument / construct with no exact column
                raise Untestable(f"no_column:{code}")
            if len(rule) > 2 and rule[2] == "veto_subregion":   # D25b: named sub-region, no slope for it
                raise Untestable(f"subregion_no_column:{code}")
            matched = True
            hits += [x for x in cc if x not in hits]
    if matched:
        cols = hits
    cols = [x for x in cols if x in columns]
    if not cols:
        raise Untestable(f"no_column:{code}")
    return [("col", x, None) for x in cols]


def _ymode(col):
    if col == "diagnosis":
        return "ordered"
    return "binary" if col in BINARY_Y else "numeric"


def _ypol(col):
    p = POL.get(col)
    if not p:
        return None
    return 1 if p["worse"] == "higher" else -1


def _modifier(ann, columns):
    fam, mtype = ann.get("modifier"), ann.get("modifier_type")
    st, mt = ann.get("stronger_in") or "", ann.get("modifier_text") or ""
    form = ann.get("form")
    need_side = form in ("M-sub", "M-cont", "S-only")
    if need_side and not st.strip():
        raise Untestable("stronger_in_missing")                   # D24d
    if fam == "sex":
        side = _side_binary(st, FEMALE_RX, MALE_RX) if need_side else 1
        mod = dict(kind="binary", base="female", value=None)
    elif fam == "apoe4":
        if _rx(APOE_E2_RX, st) or (_rx(APOE_E3_RX, st) and not _rx(APOE_E4_RX, st)):
            raise Untestable("apoe_non_e4_contrast")              # D24d: no epsilon-2 / epsilon-3 column
        side = _side_binary(st, CARRIER_RX, NONCARRIER_RX) if need_side else 1
        mod = dict(kind="binary", base="apoe4_carrier", value=None)
    elif fam == "amyloid":
        if mtype == "continuous":
            mod, side = dict(kind="continuous", column="amyloid_cortical_composite_suvr"), (_side_cont(st) if need_side else 1)
        elif not need_side:
            side, mod = 1, dict(kind="binary", base="amyloid_positive", value=None)
            if not _rx(AMYPOS_RX + "|" + AMYNEG_RX, mt) and _rx(AMY_BURDEN_HIGH_RX + "|" + AMY_BURDEN_LOW_RX + r"|burden|load", mt):
                mod = dict(kind="median_split", column="amyloid_cortical_composite_suvr")
        else:
            side = _side_binary(st, AMYPOS_RX, AMYNEG_RX)
            mod = dict(kind="binary", base="amyloid_positive", value=None)
            if side is None:
                # D24d: "high / low burden" subgroups = within-chunk median split; a stated numeric cut-off cannot be
                # applied (SUVR, not Centiloid, in the bundle)
                if re.search(r"\d", st):
                    raise Untestable("amyloid_cutoff_not_applicable")
                if _rx(AMY_BURDEN_HIGH_RX, st):
                    side, mod = 1, dict(kind="median_split", column="amyloid_cortical_composite_suvr")
                elif _rx(AMY_BURDEN_LOW_RX, st):
                    side, mod = -1, dict(kind="median_split", column="amyloid_cortical_composite_suvr")
    elif fam == "age":
        cut = _age_cut(mt, st) if mtype != "continuous" else None
        if cut is not None:
            mod = dict(kind="binary", base="age_at_least", value=cut)
        else:
            mod = dict(kind="continuous", column="age")
        side = _side_age(st) if need_side else 1
        if side is None and cut is not None:       # stronger_in given only as a bound, e.g. ">= 75" / "< 75" / "75+"
            side = (1 if re.search(r"[≥>]|at least|over|above|\d\s*\+|and older|or older|and above|and over", st)
                    else (-1 if re.search(r"[≤<]|under|below|less than", st) else None))
    elif fam == "education_reserve":
        mod, side = dict(kind="continuous", column="education_years"), (_side_cont(st) if need_side else 1)
    elif fam in ("clinical_stage", "race_ethnicity"):
        if fam == "clinical_stage" and _rx(OTHER_DEMENTIA_RX, st + " " + mt):
            raise Untestable("other_dementia_contrast")           # D24d: no DLB / FTD / VaD / PD levels in the data
        col = "diagnosis" if fam == "clinical_stage" else "race_ethnicity"
        if col not in columns:
            raise Untestable(f"no_column:{col}")
        if need_side:
            inside = parse_levels(st, col)
            if not inside:
                raise Untestable("modifier_unparsed")
            versus = [x for x in parse_levels(mt, col) if x not in inside] or None
        else:                                   # M-null: the two (or more) groups named in modifier_text
            named = parse_levels(mt + " " + st, col)
            if len(named) < 2:
                inside, versus = (named or [None])[:1], None
                if inside == [None]:
                    raise Untestable("modifier_unparsed")
            else:
                inside, versus = named[:1], named[1:]
        mod, side = dict(kind="levels", column=col, inside=sorted(inside), versus=sorted(versus) if versus else None), 1
    else:
        raise Untestable(f"modifier_family:{fam}")
    if side is None:
        raise Untestable("modifier_unparsed")
    for c in (mod.get("column"),):
        if c and c not in columns:
            raise Untestable(f"no_column:{c}")
    return mod, side


def _x_terms(ann, columns):
    code, text = ann.get("exposure"), ann.get("exposure_text") or ""
    c = CONCEPTS.get(code, {})
    if c.get("levels"):
        col = c["levels"]
        if col not in columns:
            raise Untestable(f"no_column:{col}")
        return "levels", col
    if code == "amyloid_pet" and _rx(c.get("positivity", "$^"), text):
        return "terms", [("grp", "amyloid_positive", None)]
    return "terms", _concept_columns(code, text, columns)


RAW_UP_RX = r"\bhigher\b|\bgreater\b|\bincreas|\bmore\b|\blonger\b|\belevated\b"
RAW_DOWN_RX = r"\blower\b|\breduc|\bdecreas|\bless\b|\bshorter\b|\bfewer\b"


def _raw_direction(ann, ycol, xterm):
    """D16: outcome without a polarity entry (bmi, sleep_hours). Compiled only when outcome_text states the raw
    direction in words ('higher BMI', 'shorter sleep'): with a numeric X, 'more X goes with higher / lower Y'; with a
    group X, 'higher / lower Y in the group named in xy_direction' (e.g. 'worse in women' read as 'in women')."""
    t = ann.get("outcome_text") or ""
    up, down = _rx(RAW_UP_RX, t), _rx(RAW_DOWN_RX, t)
    if up == down:
        raise Untestable(f"no_polarity:{ycol}")
    raw = 1 if up else -1
    if xterm[0] == "col":
        return raw, "raw_words"
    d = (ann.get("xy_direction") or "").strip()
    grp = d[len("worse in"):].strip() if d.lower().startswith("worse in") else d
    if xterm[0] == "lev":
        return raw, "raw_words"
    s = {"female": _side_binary(grp, FEMALE_RX, MALE_RX), "apoe4_carrier": _side_binary(grp, CARRIER_RX, NONCARRIER_RX),
         "amyloid_positive": _side_binary(grp, AMYPOS_RX, AMYNEG_RX)}.get(xterm[1])
    if s is None:
        raise Untestable(f"no_polarity:{ycol}")
    return raw * s, "raw_words"


def _direction(ann, xcode, ycol, xterm):
    """-> (coefficient sign of z(X) on Y-as-coded, source)."""
    yp = _ypol(ycol)
    if yp is None:
        return _raw_direction(ann, ycol, xterm)
    d = (ann.get("xy_direction") or "unclear").strip()
    dl = d.lower()
    if dl.startswith("worse in"):
        grp = d[len("worse in"):].strip()
        if xterm[0] == "lev":
            return yp, "annotated"                  # the level term is built with inside = the worse group
        base = xterm[1]
        if base == "female":
            s = _side_binary(grp, FEMALE_RX, MALE_RX)
        elif base == "apoe4_carrier":
            s = _side_binary(grp, CARRIER_RX, NONCARRIER_RX)
        elif base == "amyloid_positive":
            s = _side_binary(grp, AMYPOS_RX, AMYNEG_RX)
        else:
            s = None
        if s is None:
            raise Untestable("direction_group_unparsed")
        return yp * s, "annotated"
    if dl in ("harmful", "protective"):
        if xterm[0] == "grp" and xterm[1] == "female":
            raise Untestable("direction_sex_not_group")
        return (yp if dl == "harmful" else -yp), "annotated"
    if xcode in DEFAULT_DIR["harmful"]:
        return yp, "system_default"
    if xcode in DEFAULT_DIR["protective"]:
        return -yp, "system_default"
    raise Untestable("no_direction")


def _level_x(ann, col):
    """Group-valued X with levels (diagnosis / race): inside = the worse group of xy_direction."""
    d = ann.get("xy_direction") or ""
    if not d.lower().startswith("worse in"):
        raise Untestable("direction_levels_need_worse_in")
    inside = parse_levels(d[len("worse in"):], col)
    if not inside:
        raise Untestable("direction_group_unparsed")
    versus = [x for x in parse_levels(ann.get("exposure_text") or "", col) if x not in inside] or None
    return ("lev", col, tuple(sorted(inside)), tuple(sorted(versus)) if versus else None)


def positive_by_definition(col):
    return col.endswith(POS_SUFFIX) or col in POS_COLS


def compile_claim(ann: dict, columns) -> dict:
    """Guideline-v1 claim -> P4 record. Untestable claims come back with status 'untestable' and a reason."""
    columns = set(columns)
    rec = dict(form=ann.get("form"), modifier_family=ann.get("modifier"), status="ok", why=None, readings={},
               direction_source=None)
    try:
        form = ann.get("form")
        if form not in ("M-sub", "M-cont", "M-null", "S-only"):
            raise Untestable(f"form:{form}")
        mod, side = _modifier(ann, columns)
        if form == "M-cont" and mod["kind"] != "continuous":
            pass                                   # stated as continuous but the family is binary: tested as groups
        kind, xs = _x_terms(ann, columns)
        ycode, ytext = ann.get("outcome"), ann.get("outcome_text") or ""
        if CONCEPTS.get(ycode, {}).get("group") or ycode in ("age", "education_reserve", "sex", "apoe4", "race_ethnicity"):
            raise Untestable(f"outcome_not_measure:{ycode}")
        ys = [t[1] for t in _concept_columns(ycode, ytext, columns)]
        if kind == "levels":
            try:
                xs = [_level_x(ann, xs)]
            except Untestable:
                if form != "M-null":
                    raise
                named = parse_levels(ann.get("exposure_text") or "", xs)   # equivalence needs no direction
                if not named:
                    raise
                xs = [("lev", xs, tuple(named[:1]), tuple(sorted(named[1:])) if len(named) > 1 else None)]
        # X must differ from M and Y
        mcol = mod.get("column") or mod.get("base")
        # Amendment 8: a modifier defined by the outcome (identical column, or amyloid positivity / median split of the
        # composite with the composite as Y) cannot be tested: drop those outcome options; none left -> untestable
        def _m_from_y(y):
            if mod.get("column") == y:
                return True
            # D26.9 (Amendment 9): amyloid STATUS (positivity, or median split of the composite) with any
            # cross-sectional amyloid-PET outcome; tau status with any cross-sectional tau-PET outcome (guard)
            amy_status = mod.get("base") == "amyloid_positive" or (mod["kind"] == "median_split"
                                                                   and str(mod.get("column", "")).startswith("amyloid_"))
            tau_status = mod.get("base") == "tau_positive" or (mod["kind"] == "median_split"
                                                               and str(mod.get("column", "")).startswith("tau_"))
            cross = not y.endswith("_slope_per_year")
            return cross and ((amy_status and y.startswith("amyloid_")) or (tau_status and y.startswith("tau_")))
        if any(_m_from_y(y) for y in ys):
            ys = [y for y in ys if not _m_from_y(y)]
            if not ys:
                raise Untestable("modifier_from_outcome")
        xs = [x for x in xs if x[1] not in (mcol,) and x[1] not in ys]
        if not xs:
            raise Untestable("x_equals_m_or_y")
        adjust = list(CONFIG["adjust"])
        R2, R1, ME, EQ, R2pm = [], [], [], [], []
        src = None
        for x in xs:
            for y in ys:
                ym = _ymode(y)
                if ym == "ordered" and mod.get("column") == "diagnosis":
                    raise Untestable("y_equals_m")
                adj = _adjust_set(adjust, x, y, mod)
                if form == "M-null":
                    s = 1
                    try:
                        s, src = _direction(ann, ann.get("exposure"), y, x)
                    except Untestable:
                        pass                       # equivalence does not need a direction; ME does
                    else:
                        for sc in _scales(y, CONFIG["scale_ME"]):
                            ME.append(_spec("slope", y, ym, sc, x, s, None, None, None, mod, adj))
                    for sc in _scales(y, CONFIG["scale_R2"]):
                        EQ.append(_spec("eq_interaction", y, ym, sc, x, 1, mod, 1, None, None, adj))
                        for sd_ in (1, -1):        # D5: "modification found" = R2 discovered in either direction
                            R2pm.append(_spec("interaction", y, ym, sc, x, 1, mod, sd_, None, None, adj))
                    continue
                s, src = _direction(ann, ann.get("exposure"), y, x)
                if form in ("M-sub", "M-cont"):
                    for sc in _scales(y, CONFIG["scale_R2"]):
                        R2.append(_spec("interaction", y, ym, sc, x, s, mod, side, None, None, adj))
                    for sc in _scales(y, CONFIG["scale_ME"]):
                        ME.append(_spec("slope", y, ym, sc, x, s, None, None, None, mod, adj))
                if form in ("M-sub", "S-only") and mod["kind"] != "continuous":
                    for sc in _scales(y, CONFIG["scale_R1"]):
                        R1.append(_spec("slope", y, ym, sc, x, s, None, None, [mod, "inside" if side == 1 else "outside"], None, adj))
                    if form == "S-only":
                        for sc in _scales(y, CONFIG["scale_ME"]):
                            ME.append(_spec("slope", y, ym, sc, x, s, None, None, None, mod, adj))
        rec["direction_source"] = src
        rec["readings"] = {k: _dedup(v) for k, v in dict(R2=R2, R1=R1, ME=ME, EQ=EQ, R2pm=R2pm).items() if v}
        if not rec["readings"]:
            raise Untestable("no_reading")
    except Untestable as e:
        rec.update(status="untestable", why=str(e), readings={})
    return rec


def _adjust_set(adjust, x, y, mod):
    """D3 sensitivity set minus any term that is X, Y or M (or a recoding of them)."""
    drop = {x[1], y, mod.get("column"), mod.get("base")}
    if "female" in drop:
        drop.add("sex")
    if mod.get("base") == "age_at_least":
        drop.add("age")
    return [a for a in adjust if a not in drop]


def _scales(y, on):
    return ("raw", "log") if on and positive_by_definition(y) else ("raw",)


def _spec(kind, y, ym, scale, x, s, mod, side, pop, frame, adjust):
    sp = dict(kind=kind, y=y, y_mode=ym, scale=scale, x=list(x), s=int(s), mod=mod, side=side,
              h1=(int(s) * int(side)) if (kind == "interaction") else None, pop=pop, frame=frame, adjust=sorted(adjust))
    return sp


def spec_key(sp):
    return json.dumps(sp, sort_keys=True, default=list)


def _dedup(v):
    seen, out = set(), []
    for sp in v:
        k = spec_key(sp)
        if k not in seen:
            seen.add(k)
            out.append(sp)
    return out


# ================================================================================================ execution
def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _mod_values(mod, d):
    """-> (m Series float with NaN, keep mask) ; keep = rows inside the level restriction."""
    if mod["kind"] == "binary":
        return ec.indicator(d, mod["base"], mod.get("value")), pd.Series(True, index=d.index)
    if mod["kind"] == "continuous":
        return _num(d[mod["column"]]), pd.Series(True, index=d.index)
    if mod["kind"] == "median_split":              # D24d: >= median of the column over these rows (the chunk)
        v = _num(d[mod["column"]])
        med = v.median()
        return pd.Series(np.where(v.notna(), (v >= med).astype(float), np.nan), index=d.index), pd.Series(True, index=d.index)
    col = d[mod["column"]]
    ins = set(mod["inside"])
    keep = col.isin(ins | set(mod["versus"])) if mod.get("versus") else col.notna()
    m = pd.Series(np.where(col.notna(), col.isin(ins).astype(float), np.nan), index=d.index)
    return m, keep


def _x_values(x, d):
    if x[0] == "col":
        return _num(d[x[1]])
    if x[0] == "grp":
        return ec.indicator(d, x[1], x[2])
    col, ins, vs = d[x[1]], set(x[2]), x[3]
    ok = col.isin(ins | set(vs)) if vs else col.notna()
    return pd.Series(np.where(ok, col.isin(ins).astype(float), np.nan), index=d.index)


def table(sp, df):
    """Analysis table of one spec on rows df (complete cases, restrictions applied). No fitting."""
    d = df
    if sp.get("pop"):
        mod, which = sp["pop"]
        m, keep = _mod_values(mod, d)
        d = d[keep & m.eq(1.0 if which == "inside" else 0.0)]
    t = pd.DataFrame(index=d.index)
    if sp["y_mode"] == "ordered":
        t["y"] = d[sp["y"]].map({k: i for i, k in enumerate(ORDERED)})
    else:
        t["y"] = _num(d[sp["y"]])
    if sp["scale"] == "log":
        t["y"] = np.log(t["y"].where(t["y"] > 0))
    t["x0"] = _x_values(sp["x"], d)
    mod = sp.get("mod") or sp.get("frame")
    if mod is not None:
        m, keep = _mod_values(mod, d)
        t["m"] = m.where(keep)
    for a in sp["adjust"]:
        t[f"adj_{a}"] = d[a] if a in tc.CATEGORICAL else _num(d[a])
    t = t.dropna()
    if sp.get("frame") is not None:
        t = t.drop(columns="m")                    # ME: M defines the sample only
    return t


def eligibility(sp, t):
    n = int(len(t))
    if n < N_MIN:
        return False, f"n<{N_MIN}"
    cols = ["x0", "y"] + (["m"] if "m" in t else [])
    for c in cols:
        if t[c].nunique() < 2:
            return False, f"{c} constant"
    if sp["y_mode"] == "binary" and t["y"].value_counts().min() < CLASS_MIN:
        return False, f"outcome class <{CLASS_MIN}"
    mod = sp.get("mod") or sp.get("frame")
    if mod is not None and mod["kind"] != "continuous":
        mm = t["m"] if "m" in t else None
        if mm is None:                             # frame spec: rebuild the group sizes on the same rows
            return True, None
        if mm.value_counts().min() < CLASS_MIN:
            return False, f"modifier group <{CLASS_MIN}"
    return True, None


def sample(sp, df):
    t = table(sp, df)
    ok, why = eligibility(sp, t)
    if ok and sp.get("frame") is not None and sp["frame"]["kind"] != "continuous":
        # ME is eligible exactly where its paired R2 would be: same rows, same group-size rule
        m, keep = _mod_values(sp["frame"], df.loc[t.index])
        if m.value_counts().min() < CLASS_MIN or m.nunique() < 2:
            ok, why = False, f"modifier group <{CLASS_MIN}"
    return dict(n=int(len(t)), eligible=ok, why=why)


def _z(x):
    return (x - x.mean()) / x.std()


def design(sp, t):
    """-> (y, X, logit, test column, orientation)."""
    logit = sp["y_mode"] == "binary"
    X = pd.DataFrame(index=t.index)
    X["x0"] = _z(t["x0"])
    if "m" in t:
        if sp["mod"]["kind"] == "continuous":
            X["m"] = _z(t["m"])
            X["x0_m"] = X["x0"] * X["m"]
        else:
            X["m"] = t["m"]
            X["x0_m"] = X["x0"] * t["m"]
    for a in sp["adjust"]:
        c = f"adj_{a}"
        if a in tc.CATEGORICAL:
            dm = pd.get_dummies(t[c], prefix=c, drop_first=True, dtype=float)
            for k in dm:
                if dm[k].nunique() >= 2:
                    X[k] = dm[k]
        elif t[c].nunique() >= 2:
            X[c] = _z(t[c])
    X = sm.add_constant(X, has_constant="add")
    y = t["y"].astype(float)
    if sp["kind"] in ("eq_interaction", "eq_slope") and not logit:
        y = _z(y)                                  # standardised effect: SD of Y per SD of X (per unit / SD of M)
    if sp["kind"] == "interaction":
        return y, X, logit, "x0_m", sp["h1"]
    if sp["kind"] == "eq_interaction":
        return y, X, logit, "x0_m", 1
    if sp["kind"] == "eq_slope":
        return y, X, logit, "x0", 1
    return y, X, logit, "x0", sp["s"]


def full_rank(X):
    """Amendment 7: a design whose rank is below its number of columns is not estimable (the interaction / slope is not
    identified)."""
    X = np.asarray(X, float)
    return np.linalg.matrix_rank(X) == X.shape[1]


def fast_ols(X, y, col, orient=1, cov=None):
    """numpy OLS on a fixed design (arrays): one-sided p of column `col` in direction `orient`, b, se.
    Mirrors statsmodels OLS exactly (Amendment 7): parameters and covariances through the pseudo-inverse of X,
    leverage h = diag(X pinv(X) pinv(X)' X'); cov 'HC3' -> pinv(X) diag(r^2 / (1 - h)^2) pinv(X)', normal reference
    (statsmodels default for robust covariances); 'nonrobust' -> s^2 pinv(X) pinv(X)', t(n - rank) reference.
    Raises NotEstimable for a rank-deficient design; a non-positive variance gives p = 1."""
    cov = cov or CONFIG["cov"]
    X = np.asarray(X, float)
    if not full_rank(X):
        raise NotEstimable("rank-deficient design")
    P = np.linalg.pinv(X, rcond=1e-15)
    b = P @ y
    r = y - X @ b
    if cov == "HC3":
        NC = P @ P.T
        h = np.einsum("ij,jk,ik->i", X, NC, X)
        V = P @ ((r ** 2 / (1 - h) ** 2)[:, None] * P.T)
        v = V[col, col]
        if not (v > 0 and math.isfinite(v)):
            return 1.0, float(b[col]), float("nan")
        se = math.sqrt(v)
        p = float(stats.norm.sf(b[col] / se * orient))
    else:
        dfr = X.shape[0] - X.shape[1]
        v = (r @ r / dfr) * (P @ P.T)[col, col]
        if not (v > 0 and math.isfinite(v)):
            return 1.0, float(b[col]), float("nan")
        se = math.sqrt(v)
        p = float(stats.t.sf(b[col] / se * orient, dfr))
    return (p if math.isfinite(p) else 1.0), float(b[col]), se


def execute(sp, df, cov=None):
    """One spec on one chunk's rows -> dict(p one-sided in the claimed direction, stat, n, b, se).
    D1 (decisions_design_20261121): OLS readings use HC3 by default (CONFIG['cov']); cov='nonrobust' is the
    sensitivity analysis. Logistic readings always use the model-based MLE variance."""
    cov = cov or CONFIG["cov"]
    t = table(sp, df)
    for c in ["x0", "y"] + (["m"] if "m" in t else []):
        if t[c].nunique() < 2:
            raise NotEstimable(f"{c} constant (n {len(t)})")
    y, X, logit, col, orient = design(sp, t)
    if not full_rank(X.to_numpy(float)):
        raise NotEstimable(f"rank-deficient design (n {len(t)})")      # Amendment 7
    if logit:
        fit = sm.Logit(y, X).fit(disp=0, maxiter=200)
    else:
        fit = sm.OLS(y, X).fit(cov_type="HC3") if cov == "HC3" else sm.OLS(y, X).fit()
    robust = logit or cov == "HC3"
    b, se = float(fit.params[col]), float(fit.bse[col])
    stat = float(fit.tvalues[col]) * orient
    p = float(stats.norm.sf(stat)) if robust else float(stats.t.sf(stat, fit.df_resid))
    if not math.isfinite(p):
        p = 1.0
    conv = bool(fit.mle_retvals.get("converged", True)) if logit else True
    return dict(p=p, stat=stat, n=int(len(t)), b=b, se=se, logit=bool(logit), converged=conv)


def std_spec(sp):
    """Standardised companion of a reading (same rows): interaction -> coefficient of z(X) x M on z(Y);
    slope -> coefficient of z(X) on z(Y). Binary Y: log-OR. Used for pooled CIs (D5 / D6) and planted sizes (D7)."""
    if sp["kind"] in ("eq_interaction", "eq_slope"):
        return sp
    return dict(sp, kind="eq_interaction" if sp["kind"] == "interaction" else "eq_slope")


def chunk(sp, df):
    """Chunk labels (snapshot exec_core.chunk) for this spec; modifier / frame / population columns count."""
    extra = []
    shadow_mod = None
    for mod in (sp.get("mod"), sp.get("frame"), (sp.get("pop") or [None])[0]):
        if mod is None:
            continue
        if mod["kind"] == "binary":
            shadow_mod = (mod["base"], mod.get("value"))
        else:
            extra.append(mod["column"])
    x = sp["x"]
    xt = [("col", x[1], None)] if x[0] == "col" else ([("grp", x[1], x[2])] if x[0] == "grp" else [])
    if x[0] == "lev":
        extra.append(x[1])
    shadow = dict(y=sp["y"], x=xt, adjust=list(sp["adjust"]) + extra, population=None, modifier=shadow_mod)
    lab = ec.chunk(shadow, df)
    used = {sp["y"], x[1]} | set(sp["adjust"]) | set(extra)
    bad = set().union(*[EXCLUDE[c] for c in used if c in EXCLUDE]) if any(c in EXCLUDE for c in used) else set()
    if bad:                                        # D14: column does not measure the concept in these cohorts
        lab = lab.where(~df["cohort"].isin(bad))
    return lab


def _used_tokens(sp):
    toks = {sp["y"]}
    x = sp["x"]
    toks.add(x[1])
    for mod in (sp.get("mod"), sp.get("frame"), (sp.get("pop") or [None])[0]):
        if mod:
            toks.add(mod.get("column") or mod.get("base"))
    return toks


def claim_instrument_equivalent(rec):
    """D13: True when every column / group used by the claim's readings is instrument-equivalent across cohorts.
    Column-level tags (instrument_equivalent_columns) override the concept tag of the concept that maps to them."""
    if rec.get("status") != "ok":
        return None
    col_tag = {}
    for code, c in CONCEPTS.items():
        cols = list(c.get("columns", [])) + [x for rule in c.get("text_rules", []) for x in rule[1]]
        if c.get("group"):
            cols.append(c["group"])
        if c.get("roi_family"):
            cols += [f"{c['roi_family']}_suvr_{r}" for r in ROI_RX]
        for x in cols:
            col_tag.setdefault(x, bool(c.get("instrument_equivalent", False)))
    col_tag.update(INSTR_COL)
    toks = set().union(*[_used_tokens(sp) for v in rec["readings"].values() for sp in v])
    return all(col_tag.get(t, False) for t in toks)


# ================================================================================================ claim level
def margin(sp):
    """D5 / D6 bound: +-0.15 SD of Y (numeric / ordered); binary: log 1.5 (odds-ratio ratio within [1/1.5, 1.5])."""
    return CONFIG["eq_margin_logor"] if sp["y_mode"] == "binary" else CONFIG["eq_margin_sd"]


LOGIT_SE_MAX = 2.0       # D19


def pool(rows, weights="n"):
    """Pooling of standardised chunk estimates across chunks, with a 90% CI (TOST-equivalent).
    D18 (default, weights='n'): sample-size weights w_i = n_i, HC3 (or the run's) per-chunk variances v_i = se_i^2
      propagated as var = sum(w_i^2 v_i) / (sum w_i)^2. Used for the D5 / D6 equivalence and "bounded small" verdicts.
      The weights cannot correlate with the estimates (the inverse-HC3-variance weights did, in small unbalanced
      chunks: run 34087024, G5).
    weights='iv': the previous fixed-effect inverse-variance pooling (kept for D7's own-ME reference size and for
      comparison). No e-value or e-BH result uses this function."""
    excluded = []
    if weights == "n":
        # D19: a logistic chunk fit that did not converge, or whose log-OR SE is > LOGIT_SE_MAX (or not finite), is left
        # out of the D5 / D6 pooling and counted. Not applied to weights='iv' (D7 reference size unchanged).
        bad = [r for r in rows if r.get("logit") and (not r.get("converged", True) or not r.get("se")
                                                      or not math.isfinite(r["se"]) or r["se"] > LOGIT_SE_MAX)]
        excluded = [r.get("chunk") for r in bad]
        rows = [r for r in rows if not any(r is x for x in bad)]
    rows = [r for r in rows if r.get("se") and math.isfinite(r["se"]) and r["se"] > 0 and math.isfinite(r["b"])]
    if not rows:
        return dict(b=None, se=None, lo90=None, hi90=None, n=0, k=0, n_excluded=len(excluded), excluded=excluded)
    b, se = np.array([r["b"] for r in rows]), np.array([r["se"] for r in rows])
    if weights == "iv":
        w = 1 / se ** 2
        bh, sh = float((w * b).sum() / w.sum()), float(1 / math.sqrt(w.sum()))
    elif weights == "n":
        w = np.array([float(r["n"]) for r in rows])
        bh, sh = float((w * b).sum() / w.sum()), float(math.sqrt((w ** 2 * se ** 2).sum()) / w.sum())
    else:
        raise ValueError(weights)
    z = stats.norm.isf(CONFIG["eq_alpha"])
    return dict(b=bh, se=sh, lo90=bh - z * sh, hi90=bh + z * sh, n=int(sum(r["n"] for r in rows)), k=len(rows),
                weights=weights, n_excluded=len(excluded), excluded=excluded)


def evaluate(rec, df, exclude_cohorts=(), families=("R2", "R1", "ME"), cov=None):
    """Evaluate one compiled claim on rows df, never in its source cohorts.
    Per family and option (column options x scale): chunk-level p / n (eligible chunks only; a chunk whose fit fails is
    dropped and counted), reading e-value = product of mixture-LR chunk e-values, and the pooled standardised effect
    (std_spec companion, same rows, same variance). Claim e-value = minimum over options with >= 1 eligible chunk.
    R2pm (M-null): e_plus / e_minus = min over options per direction; e = (e_plus + e_minus) / 2 (an e-value).
    EQ (M-null): pooled standardised interaction per option (TOST bounds applied in verdicts())."""
    out = {}
    d = df[~df["cohort"].isin(set(exclude_cohorts))]
    fams = tuple(families) + tuple(f for f in ("EQ", "R2pm") if f in rec["readings"] and f not in families)
    for fam in fams:
        specs = rec["readings"].get(fam)
        if not specs:
            continue
        opts = []
        for sp in specs:
            lab = chunk(sp, d)
            rows = []
            for ch, g in d.groupby(lab):
                if not sample(sp, g)["eligible"]:
                    continue
                try:
                    r = execute(sp, g, cov=cov)
                    st = execute(std_spec(sp), g, cov=cov) if sp["kind"] not in ("eq_interaction", "eq_slope") else r
                except Exception:  # noqa: BLE001  (not estimable / no convergence: chunk dropped, counted)
                    rows.append(dict(chunk=ch, failed=True))
                    continue
                rows.append(dict(chunk=ch, failed=False, **r, b_std=st["b"], se_std=st["se"], logit_std=st["logit"],
                                 conv_std=st["converged"]))
            ok = [r for r in rows if not r["failed"]]
            e = float(np.prod([ev.e_mixlr(r["p"], r["n"]) for r in ok])) if ok else None
            std = pool([dict(b=r["b_std"], se=r["se_std"], n=r["n"], logit=r["logit_std"], converged=r["conv_std"],
                             chunk=r["chunk"]) for r in ok])
            opts.append(dict(spec=sp, chunks=rows, e=e, std=std, n_failed=len(rows) - len(ok)))
        if fam == "R2pm":
            ep = [o["e"] for o in opts if o["spec"]["h1"] == 1 and o["e"] is not None]
            em = [o["e"] for o in opts if o["spec"]["h1"] == -1 and o["e"] is not None]
            e_plus, e_minus = (min(ep) if ep else None), (min(em) if em else None)
            e = None if e_plus is None or e_minus is None else (e_plus + e_minus) / 2
            out[fam] = dict(options=opts, e_plus=e_plus, e_minus=e_minus, e=e)
        else:
            es = [o["e"] for o in opts if o["e"] is not None]
            out[fam] = dict(options=opts, e=(min(es) if es else None))
    return out


def ebh_flags(claim_evals, fam, q=0.10):
    """e-BH at level q over the claims that are testable in family `fam` (claim e-value not None).
    claim_evals: list of evaluate() outputs. Returns a list of True / False / None (None = not testable)."""
    idx = [i for i, c in enumerate(claim_evals) if c.get(fam) and c[fam]["e"] is not None]
    flags = [None] * len(claim_evals)
    if idx:
        rej = ev.ebh([claim_evals[i][fam]["e"] for i in idx], q)
        for i, r in zip(idx, rej):
            flags[i] = bool(r)
    return flags


def _bounded(fam_out):
    """True if every testable option's pooled 90% CI lies within +-margin; None if no option has an estimate."""
    opts = [o for o in fam_out["options"] if o["e"] is not None]          # testable options
    if not opts or all(o["std"]["b"] is None for o in opts):
        return None
    if any(o["std"]["b"] is None for o in opts):   # D10: every option must be bounded; an option whose chunks were all
        return False                               # left out of the pooling (D19) cannot be
    return all(-margin(o["spec"]) < o["std"]["lo90"] and o["std"]["hi90"] < margin(o["spec"]) for o in opts)


def verdicts(ev_claim, discovered):
    """D5 / D6 three-way verdicts for one claim.
    ev_claim   : evaluate() output; discovered: {"R2": bool|None, "ME": bool|None, "R2pm": bool|None} from ebh_flags.
    R2 and ME (M-sub / M-cont / S-only where present):
      'replicated'    e-BH discovery at q = 0.10 (discovery takes precedence, even when the CI is also within bounds)
      'bounded_small' not discovered and the pooled 90% CI of the standardised effect lies within +-0.15 SD (binary:
                      log 1.5) under every testable option
      'inconclusive'  otherwise;  'untestable' when the family has no eligible chunk.
    M-null ('M-null' key), D9: 'no_modification_supported' if every EQ option's pooled 90% CI is within the bounds
      (equivalence wins; flag 'M-null_trivial_difference_detected' when R2pm is also discovered); else
      'modification_found' if R2pm is discovered (either direction); else 'inconclusive'.
    'also_bounded' records an R2 / ME discovery whose CI is also within the bounds ("replicated, small", D9).
    D19: '<family>_excluded_chunks' / '_excluded_fits' count logistic chunk fits left out of the pooling."""
    out = {}
    for fam in ("R2", "ME", "EQ"):                 # D19: chunks left out of the pooling, per family
        if ev_claim.get(fam):
            ex = [c for o in ev_claim[fam]["options"] for c in o["std"].get("excluded", [])]
            out[f"{fam if fam != 'EQ' else 'M-null'}_excluded_chunks"] = len(set(ex))
            out[f"{fam if fam != 'EQ' else 'M-null'}_excluded_fits"] = len(ex)
    for fam in ("R2", "ME"):
        f = ev_claim.get(fam)
        if not f or f["e"] is None:
            if f is not None:
                out[fam] = "untestable"
            continue
        bd = _bounded(f)
        if discovered.get(fam):
            out[fam] = "replicated"
            out[f"{fam}_also_bounded"] = bool(bd)
        elif bd:
            out[fam] = "bounded_small"
        else:
            out[fam] = "inconclusive"
    if "EQ" in ev_claim:
        bd = _bounded(ev_claim["EQ"])
        if bd is None and not (ev_claim.get("R2pm") and ev_claim["R2pm"]["e"] is not None):
            out["M-null"] = "untestable"
        elif bd:                                   # D9: for M-null, equivalence wins over discovery
            out["M-null"] = "no_modification_supported"
            out["M-null_trivial_difference_detected"] = bool(discovered.get("R2pm"))
        elif discovered.get("R2pm"):
            out["M-null"] = "modification_found"
        else:
            out["M-null"] = "inconclusive"
    return out


def pooled_equivalence(rows, sp):
    """Kept for the gate simulation (G5): fixed-effect pooled standardised interaction, TOST at the margin."""
    pr = pool(rows)
    if pr["b"] is None:
        return dict(b=None, se=None, p_eq=None, verdict="untestable", e_eq=None)
    bh, sh, delta = pr["b"], pr["se"], margin(sp)
    p_eq = max(float(stats.norm.sf((bh + delta) / sh)), float(stats.norm.sf((delta - bh) / sh)))
    return dict(b=bh, se=sh, p_eq=p_eq, verdict="no_modification" if p_eq < CONFIG["eq_alpha"] else "not_bounded",
                e_eq=float(ev.e_mixlr(p_eq, pr["n"])), n=pr["n"])


def ebh(evals, q=0.10):
    return ev.ebh(evals, q)
