#!/usr/bin/env python3
"""Source check, kit v1 (2026-12-02): for each of the 195 papers of the mapping-fidelity audit, a rater reads the full
text (Methods, supplementary methods, data availability) and records which of the ten confirmation cohorts supplied
participants to the paper's analyses. The rater is blind to every test result and to the cohorts the tests ran in.

Steps (re-runnable; network only for papers not yet cached):
  1. PMID -> PMCID with the PMC ID converter (tool=generic_client, no e-mail or other personal detail), then efetch
     db=pmc XML; at most 3 requests per second; XML cached in forms/source_check_v1_internal/fulltext/.
  2. Deterministic regex pre-screen for cohort names over the full text (no model): section and sentence of every hit.
  3. Kit forms/source_check_v1/ (+ zip): README, guide, rating sheet (xlsx, seed 20261203, S001...),
     signed statement. Internal forms/source_check_v1_internal/: key, build log with sha256, pre-screen counts.
usage: PYTHONPATH=scratch/pylib_openpyxl build_source_check_kit.py"""
import hashlib
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
KIT = MAIN / "forms/source_check_v1"
INT = MAIN / "forms/source_check_v1_internal"
FT = INT / "fulltext"
SEED = 20261203
UA = {"User-Agent": "generic_client/1.0"}

KEY = json.load(open(MAIN / "forms/mapping_audit_v1_internal/mapping_audit_v1_key.json"))["claims"]
PM2F = {}
for v in KEY.values():
    PM2F.setdefault(v["pmid"], v["abstract"])
PMIDS = sorted(PM2F)
assert len(PMIDS) == 195, len(PMIDS)
CORPUS = {str(json.loads(l)["pmid"]): json.loads(l) for l in open(MAIN / "lit/corpus_S1P.jsonl")}


# ------------------------------------------------------------------------------------------------ 1. fetch
def get(url):
    time.sleep(0.4)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


FT.mkdir(parents=True, exist_ok=True)
idmap_f = INT / "pmid_pmcid.json"
idmap = json.load(open(idmap_f)) if idmap_f.exists() else {}
todo = [p for p in PMIDS if p not in idmap]
for i in range(0, len(todo), 100):
    b = todo[i:i + 100]
    js = json.loads(get("https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?ids=" + ",".join(b)
                        + "&format=json&tool=generic_client"))
    for rec in js.get("records", []):
        idmap[str(rec.get("requested-id") or rec.get("pmid"))] = rec.get("pmcid")
    for p in b:
        idmap.setdefault(p, None)
json.dump(idmap, open(idmap_f, "w"), indent=1, sort_keys=True)
for p in PMIDS:
    pmc = idmap.get(p)
    f = FT / f"{pmc}.xml"
    if pmc and not f.exists():
        f.write_bytes(get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmc}&retmode=xml&tool=generic_client"))


# ------------------------------------------------------------------------------------------------ 2. pre-screen
# (code, label, pattern, case-insensitive?) ; DoD and HD spans are masked before ADNI and HABS are searched
PATS = [
    ("ADNI_DOD", r"\bADNI[- ]?DoD\b|\bDoD[- ]ADNI\b|Department of Defense (?:Alzheimer'?s Disease Neuroimaging Initiative|ADNI)", True),
    ("HABS_HD", r"\bHABS[- ]HD\b|Health (?:and|&) Aging Brain Study|\bHABLE\b", True),
    ("ADNI", r"Alzheimer'?s Disease Neuroimaging Initiative|\bADNI", False),
    ("A4LEARN", r"\bA4\b|Anti-Amyloid Treatment in Asymptomatic Alzheimer|\bLEARN (?:study|Study|cohort)\b|Longitudinal Evaluation of Amyloid Risk", False),
    ("AIBL", r"\bAIBL\b|Australian Imaging,? Biomarkers?,? (?:and|&) Lifestyle", False),
    ("HABS", r"Harvard Aging Brain Study|\bHABS\b", False),
    ("MCSA", r"Mayo Clinic Study of Aging|\bMCSA\b|Olmsted County", False),
    ("OASIS", r"\bOASIS\b|Open Access Series of Imaging Studies", False),
    ("POINTER", r"\bPOINTER\b|Protect Brain Health Through Lifestyle Intervention", False),
    ("SCAN", r"\bSCAN\b|Standardi[sz]ed Centrali[sz]ed Alzheimer|National Alzheimer'?s Coordinating Center|\bNACC\b", False),
]
RX = [(c, re.compile(p, re.I if ci else 0)) for c, p, ci in PATS]
CODES = ["ADNI", "ADNI_DOD", "A4LEARN", "AIBL", "HABS", "HABS_HD", "MCSA", "OASIS", "POINTER", "SCAN"]
NAME = {"ADNI": "ADNI", "ADNI_DOD": "ADNI-DoD", "A4LEARN": "A4/LEARN", "AIBL": "AIBL", "HABS": "HABS", "HABS_HD": "HABS-HD",
        "MCSA": "MCSA", "OASIS": "OASIS", "POINTER": "U.S. POINTER", "SCAN": "SCAN/NACC"}
BOILER = re.compile(r"data collection and sharing|W81XWH|Department of Defense award", re.I)
TEXT_TAGS = {"p", "td", "th", "caption", "fn", "title", "label", "list-item", "disp-quote"}


def units(xml):
    """-> (has_body, [(section path, text)]) for the front abstract, body and back matter."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return False, []
    art = root.find(".//article")
    if art is None:
        return False, []
    body = art.find("body")
    has_body = body is not None and len("".join(body.itertext()).strip()) > 500
    out = []

    def walk(el, path):
        t = el.tag
        if t == "sec" or t in ("ack", "app", "ref-list", "notes", "table-wrap", "fig", "supplementary-material"):
            ti = el.find("title")
            name = ("".join(ti.itertext()).strip() if ti is not None else "") or {"ack": "Acknowledgements", "table-wrap": "Table",
                                                                                     "fig": "Figure", "ref-list": "References",
                                                                                     "app": "Appendix", "notes": "Notes",
                                                                                     "supplementary-material": "Supplementary"}.get(t, "")
            path = path + [name] if name else path
        if t == "ref-list":
            return
        if t in TEXT_TAGS and t != "title":
            out.append((" > ".join(path) or "(untitled)", " ".join("".join(el.itertext()).split())))
            return
        for ch in el:
            walk(ch, path)

    front = art.find("front")
    if front is not None:
        for ab in front.iter("abstract"):
            walk(ab, ["Abstract"])
    if body is not None:
        walk(body, [])
    back = art.find("back")
    if back is not None:
        walk(back, ["Back matter"])
    return has_body, out


def sentences(t):
    return re.split(r"(?<=[.;])\s+(?=[A-Z(\[])", t)


def screen(xml):
    has_body, us = units(xml)
    hits = {c: [] for c in CODES}
    for path, t in us:
        for s in sentences(t):
            masked = s
            for c, rx in RX:
                found = list(rx.finditer(masked))
                if not found:
                    continue
                if c in ("ADNI_DOD", "HABS_HD"):
                    masked = rx.sub(lambda m: "#" * len(m.group(0)), masked)
                if c == "ADNI_DOD" and BOILER.search(s):
                    continue                     # the standard ADNI funding sentence names DoD ADNI; not a lead
                q = s if len(s) <= 300 else s[:297] + "..."
                if (path, q) not in hits[c]:
                    hits[c].append((path, q))
    return has_body, hits


def is_methods(path):
    return bool(re.search(r"method|material|participant|subject|cohort|data|sample|population|study design|patients", path, re.I))


SCR = {}
for p in PMIDS:
    pmc = idmap.get(p)
    f = FT / f"{pmc}.xml" if pmc else None
    if not pmc or not f.exists():
        SCR[p] = dict(open="no", hits={})
        continue
    has_body, hits = screen(f.read_bytes())
    SCR[p] = dict(open="yes" if has_body else "pmc_page_only", hits={c: h for c, h in hits.items() if h})


def hit_text(h):
    if not h:
        return ""
    parts = []
    for c in CODES:
        if c not in h:
            continue
        hs = sorted(h[c], key=lambda x: (not is_methods(x[0]), x[0].startswith("Abstract")))[:3]
        more = f" (+{len(h[c]) - 3} more)" if len(h[c]) > 3 else ""
        parts.append(f"{NAME[c]} ({len(h[c])}): " + " || ".join(f"[{pa}] {q}" for pa, q in hs) + more)
    return "\n".join(parts)


# ------------------------------------------------------------------------------------------------ 3. kit
KIT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)
order = [PMIDS[i] for i in rng.permutation(len(PMIDS))]
SKEY = OrderedDict()
ROWS = []
for i, p in enumerate(order, 1):
    sid = f"S{i:03d}"
    doc = CORPUS[p]
    yr = re.search(r"\(published (\d{4})\)", doc["block"].split("\n", 1)[0])
    pmc = idmap.get(p)
    s = SCR[p]
    pre = hit_text(s["hits"]) if s["open"] == "yes" else ("" if s["open"] == "no" else "")
    if s["open"] == "yes" and not pre:
        pre = "no cohort name found in the open full text"
    if s["open"] != "yes":
        pre = "no pre-screen (full text not open as XML)"
    SKEY[sid] = dict(pmid=p, mapping_audit_abstract=PM2F[p], pmcid=pmc, full_text_open=s["open"])
    ROWS.append([sid, p, doc["title"], int(yr.group(1)) if yr else None, f"https://pubmed.ncbi.nlm.nih.gov/{p}/",
                 f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/" if pmc else "", s["open"], pre])

from openpyxl import Workbook, load_workbook  # noqa: E402
from openpyxl.comments import Comment  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

INFO = [("id", 6), ("PMID", 10), ("title", 40), ("year", 6), ("PubMed", 18), ("PMC", 18), ("full text open", 10),
        ("pre-screen hits (leads, not answers)", 70)]
ITEMS = [
    ("cohorts_used", 18, None, "Codes of the ten cohorts that supplied participants to this paper's analyses, separated by ';' "
                                "(ADNI; ADNI_DOD; A4LEARN; AIBL; HABS; HABS_HD; MCSA; OASIS; POINTER; SCAN), or none"),
    ("evidence", 40, None, "Section and a short quote (or page) for every cohort in cohorts_used; for none, where the "
                           "participants came from"),
    ("possible_overlap", 16, None, "Codes of cohorts NOT named but possibly sharing participants through the recruiting centre "
                                   "(guide section 3), or blank"),
    ("full_text", 12, ["pmc_oa", "institutional", "unavailable"], "Which full text you read"),
    ("status", 10, ["complete", "partial", "unclear"], "complete: answer certain; partial: part of the paper not available; "
                                                       "unclear: could not decide"),
    ("note", 40, None, "Free text. Required for partial, unclear and possible_overlap"),
]
wb = Workbook()
ws = wb.active
ws.title = "papers"
heads = [h for h, _ in INFO] + [h for h, *_ in ITEMS]
ws.append(heads)
for j, h in enumerate(heads, 1):
    c = ws.cell(1, j)
    c.font = Font(bold=True)
    c.alignment = Alignment(wrap_text=True, vertical="top")
    c.fill = PatternFill("solid", fgColor="E5EFFA" if j <= len(INFO) else "FBE7E4")
    ws.column_dimensions[c.column_letter].width = (INFO + [(x[0], x[1]) for x in ITEMS])[j - 1][1]
for k, (h, w, vals, com) in enumerate(ITEMS):
    ws.cell(1, len(INFO) + 1 + k).comment = Comment(com, "source check")
for r in ROWS:
    ws.append(r + [None] * len(ITEMS))
n = len(ROWS) + 1
for row in ws.iter_rows(min_row=2, max_row=n, max_col=len(INFO)):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
for row in ws.iter_rows(min_row=2, max_row=n, min_col=5, max_col=6):
    for c in row:
        if c.value:
            c.hyperlink = c.value
            c.font = Font(color="1F5C9E", underline="single")
for k, (h, w, vals, com) in enumerate(ITEMS):
    if vals:
        col = ws.cell(1, len(INFO) + 1 + k).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Code", error="Use one of: " + ", ".join(vals))
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
ws.freeze_panes = "C2"
cs = wb.create_sheet("codes")
cs.append(["code", "cohort", "count as"])
for row in [("ADNI", "Alzheimer's Disease Neuroimaging Initiative", "any phase (ADNI-1, GO, 2, 3, 4)"),
            ("ADNI_DOD", "ADNI Department of Defense study", "the veterans study; not ADNI"),
            ("A4LEARN", "A4 study and LEARN study", "screening, trial or LEARN data"),
            ("AIBL", "Australian Imaging, Biomarker and Lifestyle study", ""),
            ("HABS", "Harvard Aging Brain Study", "not HABS-HD"),
            ("HABS_HD", "Health and Aging Brain Study-Health Disparities", "includes its predecessor HABLE"),
            ("MCSA", "Mayo Clinic Study of Aging", "not the Mayo Clinic ADRC alone (guide section 3)"),
            ("OASIS", "Open Access Series of Imaging Studies", "any release; name the release in the note"),
            ("POINTER", "U.S. POINTER trial", "not FINGER or other lifestyle trials"),
            ("SCAN", "SCAN, the imaging initiative of NACC", "only if images came from SCAN; NACC clinical (UDS) data alone is not SCAN"),
            ("none", "none of the ten", "")]:
    cs.append(list(row))
cs.column_dimensions["A"].width, cs.column_dimensions["B"].width, cs.column_dimensions["C"].width = 12, 52, 60
wb.save(KIT / "source_check_sheet.xlsx")

# ------------------------------------------------------------------------------------------------ 4. internal files, guard, zip
INT.mkdir(parents=True, exist_ok=True)
json.dump(dict(seed=SEED, n_papers=len(SKEY), papers=SKEY), open(INT / "source_check_v1_key.json", "w"), indent=1)
cnt = Counter(SCR[p]["open"] for p in PMIDS)
per = Counter(c for p in PMIDS for c in SCR[p]["hits"])
per_m = Counter(c for p in PMIDS for c, h in SCR[p]["hits"].items() if any(is_methods(pa) and not pa.startswith("Abstract") for pa, _ in h))
summ = [f"papers {len(PMIDS)}; PMCID found {sum(1 for p in PMIDS if idmap.get(p))}; full text open as XML {cnt['yes']}; "
        f"PMC page only (publisher blocks XML) {cnt['pmc_page_only']}; no PMC record {cnt['no']}",
        f"papers with any open-text hit: {sum(1 for p in PMIDS if SCR[p]['hits'])}",
        "papers with >= 1 hit, by cohort (any section / in a methods-like section):"]
summ += [f"  {NAME[c]:13s} {per[c]:3d} / {per_m[c]:3d}" for c in CODES]
(INT / "prescreen_summary.txt").write_text("\n".join(summ) + "\n")

WORDS = re.compile(r"\b(replicat\w*|discover\w*|detected|e-?values?|verdicts?|bounded|inconclusive)\b", re.I)
CLAIM = re.compile(r"\ba\d{5}_c\d+\b|\bF\d{3}[a-j]?\b")
leaks = []
for f in sorted(KIT.glob("*")):
    if f.suffix in (".md", ".txt"):
        t = f.read_text(encoding="utf-8")
        for rx, k in ((WORDS, "word"), (CLAIM, "id")):
            if rx.search(t):
                leaks.append((f.name, k, rx.search(t).group(0)))
wbc = load_workbook(KIT / "source_check_sheet.xlsx")
for row in wbc["papers"].iter_rows(values_only=True):
    t = " ".join(str(v) for v in row if v is not None)
    if CLAIM.search(t):
        leaks.append(("xlsx", "id", CLAIM.search(t).group(0)))
    # result words are checked in every column except the pre-screen quotes (the authors' own text)
    t2 = " ".join(str(v) for j, v in enumerate(row) if v is not None and j != 7)
    if WORDS.search(t2):
        leaks.append(("xlsx", "word", WORDS.search(t2).group(0)))
assert not leaks, leaks
z = KIT.parent / "source_check_v1.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(KIT.glob("*")):
        zf.write(f, f"source_check_v1/{f.name}")
log = [f"built {time.strftime('%Y-%m-%dT%H:%M:%S')}; seed {SEED}; papers {len(SKEY)}"] + summ
for f in sorted(KIT.glob("*")) + [z]:
    log.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
(INT / "build_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
