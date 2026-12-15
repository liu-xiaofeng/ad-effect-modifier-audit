#!/usr/bin/env python3
"""Mapping-fidelity audit, kit v1.1 (2026-12-02; v1.1: test cohorts = cohorts actually fitted): two human annotators check, blind to every result, whether the test that
was run for each of the 281 paired claims (primary annotation, ensemble_v1) matches the claim in its abstract.

Writes
  forms/mapping_audit_v1/            the kit that is sent (no result of any kind, no claim id, no PMID)
  forms/mapping_audit_v1_internal/   key (audit id -> claim id, PMID), plan draft; kept by the analyst, never sent
The claim set is taken from the sealed family files (membership only: claim in both the F-R2 and the F-ME family);
no verdict, e-value, estimate or count of discoveries is read into the kit. A guard at the end scans every kit file
for result vocabulary and for claim ids / PMIDs.
usage: PYTHONPATH=scratch/pylib_openpyxl build_mapping_audit_kit.py"""
import hashlib
import json
import re
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import analyze_main_A1 as A  # noqa: E402

KIT = MAIN / "forms/mapping_audit_v1"
KEYD = MAIN / "forms/mapping_audit_v1_internal"
SEED = 20261202
N_BATCH = 6

# ------------------------------------------------------------------------------------------------ claim set
D = A.load("confirm_ensemble_v1")
fR2, fME = D["fam"]["F-R2"]["discovered"], D["fam"]["F-ME"]["discovered"]
IDS = sorted(c for c in fR2 if c in fME)
# v1.1 (review 2026-12-02): the cohorts whose chunks were actually fitted in at least one R2 option (cohort names only;
# no p-value, estimate or verdict is kept)
ACT = {c: {ch["chunk"].split("|")[0] for o in D["claims"][c]["ev"]["R2"]["options"] for ch in o["chunks"] if not ch["failed"]}
       for c in IDS}
del D, fR2, fME                                           # nothing else from the sealed files is used below
assert len(IDS) == 281, len(IDS)
CL = {c["claim_id"]: c for c in map(json.loads, open(MAIN / "claims/ensemble_v1/claims.jsonl"))}
CORPUS = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")}
POL = json.load(open(MAIN / "grammar/polarity_P4.json"))["outcomes"]

# ------------------------------------------------------------------------------------------------ plain-language names
COL = {
    "amyloid_cortical_composite_suvr": "amyloid PET SUVR, cortical composite (frontal, cingulate, lateral parietal, lateral temporal)",
    "amyloid_composite_suvr_slope_per_year": "annual change in amyloid PET SUVR, cortical composite",
    "tau_temporal_metaroi_suvr": "tau PET SUVR, temporal meta-ROI (entorhinal, amygdala, parahippocampal, fusiform, inferior and middle temporal)",
    "tau_metaroi_suvr_slope_per_year": "annual change in tau PET SUVR, temporal meta-ROI",
    "tau_suvr_hippocampus": "tau PET SUVR, hippocampus", "tau_suvr_entorhinal": "tau PET SUVR, entorhinal cortex",
    "tau_suvr_inferiortemporal": "tau PET SUVR, inferior temporal cortex", "tau_suvr_precuneus": "tau PET SUVR, precuneus",
    "tau_suvr_amygdala": "tau PET SUVR, amygdala",
    "fdg_metaroi_suvr": "FDG PET SUVR, AD meta-ROI (inferior parietal, posterior and isthmus cingulate, inferior temporal)",
    "fdg_metaroi_suvr_slope_per_year": "annual change in FDG PET SUVR, AD meta-ROI",
    "fdg_suvr_posteriorcingulate": "FDG PET SUVR, posterior cingulate", "fdg_suvr_precuneus": "FDG PET SUVR, precuneus",
    "hippocampus_icv_ratio": "hippocampal volume, as a ratio to intracranial volume",
    "hippocampus_volume_mm3": "hippocampal volume (mm³)",
    "hippocampus_icv_ratio_slope_per_year": "annual change in hippocampal volume (ratio to intracranial volume)",
    "entorhinal_volume_mm3": "entorhinal cortex volume (mm³)", "amygdala_volume_mm3": "amygdala volume (mm³)",
    "cortical_gm_icv_ratio": "cortical grey-matter volume, as a ratio to intracranial volume",
    "thickness_ad_signature_mm": "cortical thickness in AD-signature regions (mm)",
    "wmh_tcv_pct": "white-matter hyperintensity volume, % of total cranial volume",
    "wmh_volume_cm3": "white-matter hyperintensity volume (cm³)",
    "age": "age (years)", "education_years": "years of education", "bmi": "body-mass index",
    "hypertension": "history of hypertension (yes / no)", "diabetes": "history of diabetes (yes / no)",
    "smoking_ever": "ever smoked (yes / no)", "physical_activity": "physical activity (cohort-specific scale)",
    "sleep_hours": "self-reported sleep duration (hours)", "depression_score": "depressive symptoms (GDS or BDI-II)",
    "npiq_total": "neuropsychiatric symptoms (NPI-Q severity)",
    "memory_score": "episodic memory score (cohort-specific test, Appendix A)",
    "memory_score_slope_per_year": "annual change in episodic memory score",
    "executive_score": "executive function score (cohort-specific test, Appendix A)",
    "executive_score_slope_per_year": "annual change in executive function score",
    "mmse": "MMSE", "mmse_slope_per_year": "annual change in MMSE", "cdr_sb": "CDR sum of boxes",
    "cdr_sb_slope_per_year": "annual change in CDR sum of boxes", "adas_cog13": "ADAS-Cog 13",
    "adas_cog13_slope_per_year": "annual change in ADAS-Cog 13",
    "progressed_to_worse_diagnosis": "progression to a worse clinical diagnosis at follow-up (yes / no)",
    "diagnosis": "clinical diagnosis (CN < MCI < dementia)",
}
SHORT = {  # used inside direction and modification sentences (the X / Y / M lines carry the full definition)
    "amyloid_cortical_composite_suvr": "amyloid PET SUVR", "amyloid_composite_suvr_slope_per_year": "amyloid PET SUVR",
    "tau_temporal_metaroi_suvr": "tau PET SUVR (temporal meta-ROI)", "tau_metaroi_suvr_slope_per_year": "tau PET SUVR",
    "tau_suvr_hippocampus": "hippocampal tau PET SUVR", "tau_suvr_entorhinal": "entorhinal tau PET SUVR",
    "tau_suvr_inferiortemporal": "inferior temporal tau PET SUVR", "tau_suvr_precuneus": "precuneus tau PET SUVR",
    "tau_suvr_amygdala": "amygdala tau PET SUVR", "fdg_metaroi_suvr": "FDG PET SUVR (AD meta-ROI)",
    "fdg_metaroi_suvr_slope_per_year": "FDG PET SUVR", "fdg_suvr_posteriorcingulate": "posterior cingulate FDG PET SUVR",
    "fdg_suvr_precuneus": "precuneus FDG PET SUVR", "hippocampus_icv_ratio": "hippocampal volume",
    "hippocampus_volume_mm3": "hippocampal volume", "hippocampus_icv_ratio_slope_per_year": "hippocampal volume",
    "entorhinal_volume_mm3": "entorhinal volume", "amygdala_volume_mm3": "amygdala volume",
    "cortical_gm_icv_ratio": "cortical grey-matter volume", "thickness_ad_signature_mm": "AD-signature cortical thickness",
    "wmh_tcv_pct": "white-matter hyperintensity volume", "wmh_volume_cm3": "white-matter hyperintensity volume",
    "age": "age", "education_years": "education", "bmi": "body-mass index", "hypertension": "hypertension",
    "diabetes": "diabetes", "smoking_ever": "smoking", "physical_activity": "physical activity",
    "sleep_hours": "sleep duration", "depression_score": "depressive symptom score", "npiq_total": "neuropsychiatric symptom score",
    "memory_score": "episodic memory score", "memory_score_slope_per_year": "episodic memory score",
    "executive_score": "executive function score", "executive_score_slope_per_year": "executive function score",
    "mmse": "MMSE", "mmse_slope_per_year": "MMSE", "cdr_sb": "CDR sum of boxes", "cdr_sb_slope_per_year": "CDR sum of boxes",
    "adas_cog13": "ADAS-Cog 13", "adas_cog13_slope_per_year": "ADAS-Cog 13",
}
BINARY_X = {"hypertension": "hypertension", "diabetes": "diabetes", "smoking_ever": "a history of smoking"}
LEV = {"CN": "cognitively normal", "MCI": "MCI", "Dementia": "dementia", "NH_White": "non-Hispanic White",
       "NH_Black": "non-Hispanic Black", "Hispanic": "Hispanic", "Asian": "Asian", "Other": "other race or ethnicity"}
GRP = {"apoe4_carrier": ("APOE ε4 carriers", "non-carriers"), "female": ("women", "men"),
       "amyloid_positive": ("amyloid-positive participants", "amyloid-negative participants")}
COH = OrderedDict([("ADNI", "ADNI"), ("ADNI_DOD", "ADNI-DoD"), ("A4LEARN", "A4/LEARN"), ("AIBL", "AIBL"),
                   ("HABS", "HABS"), ("HABS_HD", "HABS-HD"), ("MCSA", "MCSA"), ("OASIS", "OASIS-3"),
                   ("POINTER", "U.S. POINTER"), ("SCAN", "SCAN")])


LEV_ORDER = ["CN", "MCI", "Dementia", "NH_White", "NH_Black", "Hispanic", "Asian", "Other"]


def levs(xs, col):
    xs = sorted(xs, key=LEV_ORDER.index)
    w = [LEV.get(x, x) for x in xs]
    return w[0] if len(w) == 1 else ", ".join(w[:-1]) + " or " + w[-1]


def other_levels(col):
    return "all other diagnoses" if col == "diagnosis" else "all other race and ethnicity groups"


def x_name(x):
    if x[0] == "col":
        return COL[x[1]]
    if x[0] == "grp":
        a, b = GRP[x[1]]
        return f"{a} vs {b}"
    _, col, ins, vs = x
    return f"{levs(ins, col)} vs {levs(vs, col) if vs else other_levels(col)}"


def y_phrase(y, s):
    """the outcome side of the X->Y direction, for coefficient sign s on Y as coded."""
    w = (POL.get(y) or {}).get("worse")
    tag = "" if w is None else (" (worse)" if (s > 0) == (w == "higher") else " (better)")
    if y == "progressed_to_worse_diagnosis":
        return ("more frequent" if s > 0 else "less frequent") + " progression to a worse diagnosis" + tag
    if y == "diagnosis":
        return ("a more advanced" if s > 0 else "a less advanced") + " clinical diagnosis" + tag
    if y.endswith("_slope_per_year"):
        if w == "lower":
            return ("less decline in " if s > 0 else "faster decline in ") + SHORT[y] + tag
        return ("faster increase in " if s > 0 else "less increase in ") + SHORT[y] + tag
    return ("higher " if s > 0 else "lower ") + SHORT[y] + tag


def x_short(x):
    if x[1] in BINARY_X:
        return BINARY_X[x[1]]
    if x[1].endswith("_slope_per_year"):
        return "a higher annual change in " + SHORT[x[1]]
    return "higher " + SHORT[x[1]]


def xy_sentence(x, y, s):
    if x[0] == "col":
        return f"{x_short(x)} goes with {y_phrase(y, s)}"
    if x[0] == "grp":
        a, b = GRP[x[1]]
        return f"{a} have {y_phrase(y, s)} than {b}"
    _, col, ins, vs = x
    return f"{levs(ins, col)} participants have {y_phrase(y, s)} than {levs(vs, col) + ' participants' if vs else other_levels(col)}"


def m_groups(mod):
    """(inside, outside) wording for group modifiers."""
    k = mod["kind"]
    if k == "binary":
        if mod["base"] == "age_at_least":
            v = f"{mod['value']:g}"
            return f"participants aged {v} or older", f"participants younger than {v}"
        return GRP[mod["base"]]
    if k == "median_split":
        return ("participants with amyloid PET SUVR at or above the cohort median", "those below the median")
    col = mod["column"]
    return (f"{levs(mod['inside'], col)} participants",
            f"{levs(mod['versus'], col)} participants" if mod.get("versus") else other_levels(col))


def m_name(mod):
    k = mod["kind"]
    if k == "continuous":
        return f"{COL[mod['column']]}, continuous"
    if k == "median_split":
        return "amyloid PET SUVR (cortical composite), split at the cohort median"
    if k == "binary" and mod["base"] == "age_at_least":
        return f"age, {mod['value']:g} years or older vs younger"
    a, b = m_groups(mod)
    return f"{a} vs {b}"


def stronger(mod, side):
    if mod["kind"] == "continuous":
        return f"the {'higher' if side > 0 else 'lower'} the {SHORT[mod['column']]}, the more pronounced the association"
    a, b = m_groups(mod)
    return f"the association is more pronounced in {a if side > 0 else b} than in {b if side > 0 else a}"


def population(o):
    r = []
    specs = [o["mod"]] + ([dict(kind="levels", column=o["x"][1], inside=o["x"][2], versus=o["x"][3])] if o["x"][0] == "lev" else [])
    for spec in specs:
        if spec.get("kind") == "levels" and spec.get("versus"):
            allv = set(spec["inside"]) | set(spec["versus"])
            if spec["column"] == "diagnosis" and allv == {"CN", "MCI", "Dementia"}:
                continue
            r.append(f"{levs(allv, spec['column'])} participants only")
    any_dx = all(sp.get("column") != "diagnosis" for sp in specs)
    if not r:
        return "every participant with X, Y and M, whatever the diagnosis (cognitively normal, MCI and dementia together)"
    return "; ".join(r) + (", whatever the diagnosis" if any_dx else "")


def own_cohort(c):
    rule, src = c["source_rule"], [COH[s] for s in c["sources"]]
    if rule == "assumed_ADNI":
        return "ADNI (the abstract names no cohort; ADNI was assumed, the most common source)"
    if rule == "named_outside_bundle":
        return "none (the abstract names only cohorts outside the ten)"
    return ", ".join(src) + " (named in the abstract)"


def uniq(seq):
    return list(OrderedDict.fromkeys(seq))


def render(c):
    R2 = c["record"]["readings"]["R2"]
    xs = uniq(x_name(o["x"]) for o in R2)
    ys = uniq(COL[o["y"]] for o in R2)
    ms = uniq(m_name(o["mod"]) for o in R2)
    logs = sorted({o["y"] for o in R2 if o["scale"] == "log"})
    sentences = uniq(xy_sentence(o["x"], o["y"], o["s"]) for o in R2)
    strong = uniq(stronger(o["mod"], o["side"]) for o in R2)
    pops = uniq(population(o) for o in R2)
    nver = len(uniq(json.dumps([o["x"], o["y"], o["mod"], o["scale"]]) for o in R2))
    out = dict(
        X=" | ".join(xs), Y=" | ".join(ys) + (" [also on the log scale]" if logs else ""), M=" | ".join(ms),
        tested="; ".join(strong), direction=" | ".join(sentences), population=" | ".join(pops),
        cohorts=", ".join(COH[k] for k in COH if k in ACT[c["claim_id"]]), own=own_cohort(c), versions=nver,
        ref=(c["annotation"].get("ref") or "").replace(";", ",")
    )
    return out


# ------------------------------------------------------------------------------------------------ order and ids
papers = sorted({CL[c]["pmid"] for c in IDS})
rng = np.random.default_rng(SEED)
order = [papers[i] for i in rng.permutation(len(papers))]
KEY, ROWS, BLOCKS = {}, [], []
done = 0
for i, pm in enumerate(order, 1):
    aid = f"F{i:03d}"
    cs = sorted(c for c in IDS if CL[c]["pmid"] == pm)
    batch = 1 + done * N_BATCH // len(IDS)
    done += len(cs)
    doc = CORPUS[str(pm)]
    head, body = doc["block"].split("\n", 1)
    yr = re.search(r"\(published (\d{4})\)", head)
    block = f"### {aid}   (published {yr.group(1) if yr else '?'})   batch {batch}\n{body.rstrip()}"
    tests = []
    for j, c in enumerate(cs):
        cid = f"{aid}{'abcdefghij'[j]}"
        KEY[cid] = dict(claim_id=c, pmid=str(pm), abstract=aid, batch=batch)
        r = render(CL[c])
        ROWS.append(dict(claim=cid, abstract=aid, batch=batch, **r))
        tests.append(
            f"{cid}   record taken from sentence(s): {r['ref'] or 'not given'}\n"
            f"   Exposure (X):     {r['X']}\n"
            f"   Outcome (Y):      {r['Y']}\n"
            f"   Modifier (M):     {r['M']}\n"
            f"   Direction of X-Y: {r['direction']}\n"
            f"   Modification:     {r['tested']}\n"
            f"   Population:       {r['population']}\n"
            f"   Test cohorts:     {r['cohorts']}\n"
            f"   Left out as the abstract's own cohort: {r['own']}\n"
            + (f"   Versions:         {r['versions']} (every version must support the claim)\n" if r["versions"] > 1 else ""))
    BLOCKS.append(block + f"\n\n----- {len(cs)} test{'s' if len(cs) > 1 else ''} to check for {aid} -----\n" + "\n".join(tests))

# ------------------------------------------------------------------------------------------------ write kit
KIT.mkdir(parents=True, exist_ok=True)
KEYD.mkdir(parents=True, exist_ok=True)
hdr = ("P4 mapping-fidelity audit v1: abstracts and the tests to check\n"
       f"{len(order)} abstracts (F001-F{len(order):03d}), {len(ROWS)} tests, in {N_BATCH} batches. Read GUIDE_mapping_audit_v1.md first.\n"
       "Rate each test in rating_sheet_mapping_audit.xlsx (one row per test).\n")
(KIT / "abstracts_F.txt").write_text(hdr + "\n\n" + "\n\n\n".join(BLOCKS) + "\n", encoding="utf-8")

from openpyxl import Workbook  # noqa: E402
from openpyxl.comments import Comment  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

INFO = [("claim", 9), ("abstract", 8), ("batch", 6), ("record from", 10), ("exposure X", 34), ("outcome Y", 34),
        ("modifier M", 26), ("direction of X-Y", 34), ("modification tested", 34), ("population", 26),
        ("test cohorts", 22), ("own cohort left out", 22)]
ITEMS = [  # (header, width, allowed values or None, comment)
    ("Q1 claim", 9, ["yes", "no"], "Does the abstract claim that the X-Y association differs by M?"),
    ("Q2 exposure", 11, ["same", "close", "different"], "Does X measure the abstract's exposure?"),
    ("Q3 outcome", 11, ["same", "close", "different"], "Does Y measure the abstract's outcome?"),
    ("Q4 modifier", 11, ["same", "close", "different"], "Does M (and its groups or coding) match the abstract's modifier?"),
    ("Q5 X-Y direction", 11, ["agrees", "reversed", "not_stated"], "Does the X-Y direction tested agree with the abstract?"),
    ("Q6 stronger in", 11, ["agrees", "reversed", "not_stated"], "Is the group (or end of M) in which the test expects the stronger association the one the abstract names?"),
    ("Q7 population", 12, ["no_limit", "respected", "broader", "different"], "Does the abstract limit its claim to a population that the test does not respect?"),
    ("Q8 own cohort in test", 12, ["no", "yes", "cannot_tell"], "Does the abstract show that its participants come from one of the TEST cohorts?"),
    ("Q8 which cohort", 12, None, "If Q8 = yes: the test cohort the abstract's participants come from"),
    ("Q9 OVERALL", 12, ["strict", "related", "not_a_test"], "Overall: is this test a test of the abstract's claim? (Q8 does not enter Q9)"),
    ("Q10 reasons", 16, None, "Required when Q9 is related or not_a_test. Codes separated by ';': region; measure; construct; time; coding; population; direction; no_claim; other"),
    ("note", 40, None, "Free text. Required for 'other', for 'cannot_tell' and whenever you are unsure."),
]
wb = Workbook()
ws = wb.active
ws.title = "ratings"
heads = [h for h, _ in INFO] + [h for h, *_ in ITEMS]
ws.append(heads)
fill_i, fill_r = PatternFill("solid", fgColor="E5EFFA"), PatternFill("solid", fgColor="FBE7E4")
for j, h in enumerate(heads, 1):
    cell = ws.cell(1, j)
    cell.font = Font(bold=True)
    cell.alignment = Alignment(wrap_text=True, vertical="top")
    cell.fill = fill_i if j <= len(INFO) else fill_r
for j, (_, w) in enumerate(INFO, 1):
    ws.column_dimensions[ws.cell(1, j).column_letter].width = w
for k, (h, w, vals, com) in enumerate(ITEMS):
    j = len(INFO) + 1 + k
    ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    ws.cell(1, j).comment = Comment(com, "audit")
for r in ROWS:
    ws.append([r["claim"], r["abstract"], r["batch"], r["ref"], r["X"], r["Y"], r["M"], r["direction"], r["tested"],
               r["population"], r["cohorts"], r["own"]] + [None] * len(ITEMS))
n = len(ROWS) + 1
for row in ws.iter_rows(min_row=2, max_row=n, max_col=len(INFO)):
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
for k, (h, w, vals, com) in enumerate(ITEMS):
    if vals:
        col = ws.cell(1, len(INFO) + 1 + k).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Code", error="Use one of: " + ", ".join(vals))
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
ws.freeze_panes = "C2"
cs = wb.create_sheet("codes")
cs.append(["item", "allowed values", "question"])
for h, w, vals, com in ITEMS:
    cs.append([h, ", ".join(vals) if vals else "free text", com])
cs.column_dimensions["A"].width, cs.column_dimensions["B"].width, cs.column_dimensions["C"].width = 22, 40, 100
wb.save(KIT / "rating_sheet_mapping_audit.xlsx")

json.dump(dict(seed=SEED, n_abstracts=len(order), n_claims=len(ROWS), claims=KEY), open(KEYD / "mapping_audit_v1_key.json", "w"), indent=1)

# ------------------------------------------------------------------------------------------------ guard and zip
bad_words = re.compile(r"\b(replicat\w*|discover\w*|detected|e-?values?|verdicts?|bounded|inconclusive)\b", re.I)
bad_stats = re.compile(r"\bP\s*[=<]|\bCI\b|\bestimate", re.I)   # test blocks and sheet only (the guide's invented abstracts quote a P)
leaks = []
ids_re = re.compile("|".join(sorted({re.escape(k["claim_id"]) for k in KEY.values()} | {rf"\b{k['pmid']}\b" for k in KEY.values()})))
for f in sorted(KIT.glob("*")):
    if f.suffix in (".txt", ".md"):
        t = f.read_text(encoding="utf-8")
        if ids_re.search(t):
            leaks.append((f.name, "id", ids_re.search(t).group(0)))
        # result words may occur in abstract text (the authors' own words), never in the test blocks or the kit texts
        parts = re.findall(r"----- \d+ tests? to check.*?(?=\n### |\Z)", t, re.S) if f.name == "abstracts_F.txt" else [t]
        for blk in parts:
            if bad_words.search(blk):
                leaks.append((f.name, "word", bad_words.search(blk).group(0)))
            if f.name == "abstracts_F.txt" and bad_stats.search(blk):
                leaks.append((f.name, "stat", bad_stats.search(blk).group(0)))
from openpyxl import load_workbook  # noqa: E402
wbc = load_workbook(KIT / "rating_sheet_mapping_audit.xlsx")
for row in wbc["ratings"].iter_rows(values_only=True):
    t = " ".join(str(v) for v in row if v is not None)
    if ids_re.search(t) or bad_words.search(t) or bad_stats.search(t):
        leaks.append(("xlsx", t[:60]))
assert not leaks, leaks
z = KIT.parent / "mapping_audit_v1.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(KIT.glob("*")):
        zf.write(f, f"mapping_audit_v1/{f.name}")
log = [f"built {__import__('datetime').datetime.now().isoformat(timespec='seconds')}; seed {SEED}; abstracts {len(order)}; claims {len(ROWS)}; "
       f"claims per batch {[sum(r['batch'] == b for r in ROWS) for b in range(1, N_BATCH + 1)]}"]
for f in sorted(KIT.glob("*")) + [z]:
    log.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
(KEYD / "build_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
