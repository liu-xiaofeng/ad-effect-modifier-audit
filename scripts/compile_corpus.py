#!/usr/bin/env python3
"""P4 corpus compiler (WP5, 2026-11-21): one annotator's run folder -> the P4 claim list. Deterministic, annotator-
agnostic, no model step, no person-level data (column NAMES of the D tables and the aggregate availability file only).

Input
  main/runs/<run>/a<index>.json   annotator output (annotate_local.py / annotate_claude_relay.py format): 'final' =
                                   {'lines', 'errors', 'valid', 'retried'}
  main/lit/corpus_S1P.jsonl       the corpus (a, pmid, year, title, sentences): abstract text for source rule (b)
Per abstract
  - final.valid False or file missing -> excluded, counted with its reason ('invalid: <first error kind>', 'missing').
  - no_claim line -> abstract with no claim (reason counted, e.g. non-human).
Source cohorts (abstract level; engine rule)
  (a) the annotator's 'cohorts' fields (union over the abstract's claim lines) mapped through the pilot alias table
      (pilot/scripts/analyze_pilot.py sources(), imported read-only);
  (b) the same alias matching applied to the abstract text (title + sentences), with the generic aliases 'scan', 'learn',
      'a4', 'pointer' matched case-sensitively as SCAN / LEARN / A4 / POINTER (D24a);
  final = (a) U (b); if NOTHING is named by either rule -> {ADNI} ('assumed_ADNI'); cohorts named only outside the
  bundle -> no bundle source ('named_outside_bundle'). (a) vs (b) disagreement is reported, with the aliases behind (b).
Per claim (modifier family in the six + clinical_stage; forms M-sub / M-cont / M-null; S-only compiled for Fig 1 only)
  record (p4_core.compile_claim), per-cohort availability (grammar/availability_P4_main.json: D counts >= min_n, or 'h'
  = E header level), eligible NON-source cohorts, testable flag + reason, readings, paired-ME specs,
  instrument_equivalent (D13), paper id (pmid; abstract index if absent).
Outputs main/claims/<run>/: claims.jsonl (one line per claim line of every valid abstract), abstracts.jsonl,
  summary.json, fig1_tables.txt (aggregates, Clopper-Pearson 95% CIs). Prints aggregates only.
usage: compile_corpus.py <run> [--runs-dir DIR] [--corpus FILE] [--out DIR] [--columns-from DIR] [--proxy]
--proxy (D25c): compile with grammar/concept_columns_P4_proxy.json (pre-D24e mappings) into claims/<run>_proxy/.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
P4 = MAIN.parent
sys.path.insert(0, str(MAIN / "engine"))
import p4_core as pc  # noqa: E402

sys.path.insert(0, str(P4 / "pilot/scripts"))
import analyze_pilot as AP  # noqa: E402  (read-only import: sources() and its alias table; cp())

FAM7 = ["sex", "apoe4", "race_ethnicity", "age", "education_reserve", "amyloid", "clinical_stage"]
MOD_FORMS = ["M-sub", "M-cont", "M-null"]
CLAIMED_MOD = ["M-sub", "M-cont", "U-nodirection"]           # a modification is asserted (direction stated or not)
ALL_FORMS = MOD_FORMS + ["S-only", "U-nodirection", "U-form", "U-vague"]
EVIDENCE = ["interaction_reported", "interaction_methods_only", "subgroup_contrast", "comparative_unspecified",
            "null_test", "null_similar", "stratum_only"]
AVAIL = json.load(open(MAIN / "grammar/availability_P4_main.json"))
COHORTS = AVAIL["cohorts"]
E_COHORTS = {"OASIS", "AIBL"}
MIN_N, MIN_SUB = AVAIL["min_n"], AVAIL["min_subgroup_n"]
RACE = AVAIL["race_groups_D"]["eligible"]
GROUP_CONCEPT = {"female": "sex", "apoe4_carrier": "apoe4", "amyloid_positive": "amyloid_pet", "age_at_least": "age"}
GENERIC_ALIASES = {"scan", "learn", "a4", "pointer", "washington university", "adrc", "alzheimer's disease research center"}


# ------------------------------------------------------------------------------------------------ sources
def text_of(rec):
    return " ".join([rec.get("title") or ""] + [s if isinstance(s, str) else s.get("text", "") for s in rec.get("sentences", [])])


GENERIC_CS = {"scan": "SCAN", "learn": "LEARN", "a4": "A4", "pointer": "POINTER"}   # D24a: matched case-sensitively


def alias_hits(text):
    """(cohort, alias) pairs matched in the abstract TEXT by rule (b): the pilot alias table and matching rules
    (sources()), except that the generic aliases 'scan', 'learn', 'a4', 'pointer' match only as SCAN, LEARN, A4,
    POINTER (case-sensitive, D24a: "PET scan" made SCAN a source in 82 abstracts of full_q38_v1.1)."""
    s = " " + str(text).lower() + " "
    orig = " " + str(text) + " "
    hits = []
    for coh in ("HABS_HD", "ADNI_DOD"):
        for al in AP.AV["source_alias"][coh]:
            if al in s:
                hits.append((coh, al))
                s = s.replace(al, " ")
    for coh, als in AP.AV["source_alias"].items():
        if coh in ("HABS_HD", "ADNI_DOD"):
            continue
        for al in als:
            if al in GENERIC_CS:
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(GENERIC_CS[al])}(?![A-Za-z0-9])", orig):
                    hits.append((coh, GENERIC_CS[al]))
            elif re.search(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", s):
                hits.append((coh, al))
    return hits


def sources_for(lines, rec):
    named = []
    for o in lines:
        c = o.get("cohorts") or []
        named += [str(x) for x in c] if isinstance(c, list) else []
    sa, st_a = AP.sources(named) if named else (set(), "none_named")
    hits = alias_hits(text_of(rec))
    sb = {c for c, _ in hits}
    final = set(sa) | sb
    if final:
        rule = "named_bundle"
    elif named:
        rule = "named_outside_bundle"
    else:
        rule = "assumed_ADNI"
        final = {"ADNI"}
    outside = [x for x in named if not AP.sources([x])[0]]
    return dict(a=sorted(sa), b=sorted(sb), final=sorted(final), rule=rule, named=named, outside_bundle_names=outside,
                b_aliases=sorted({f"{c}:{al}" for c, al in hits}))


# ------------------------------------------------------------------------------------------------ availability
def _n(concept, cohort, columns=None):
    """D count (int) or 'h' (E header) of a concept in a cohort, over the given columns (best column); None if absent."""
    v = AVAIL["concepts"].get(concept, {}).get(cohort)
    if v is None:
        return None
    if not isinstance(v, dict):
        return v
    if v.get("n") == "h":
        return "h"
    allc = v.get("all", {})
    if columns:
        cs = [c for c in columns if c in allc and cohort not in pc.EXCLUDE.get(c, set())]
        if cs:
            return max(allc[c] for c in cs)
        if any(c in allc for c in columns):        # only excluded columns (D14)
            return 0
    return v.get("n")


def _ok(n):
    return n == "h" or (isinstance(n, (int, float)) and n >= MIN_N)


def term_concept(term, code):
    if term[0] == "grp":
        return GROUP_CONCEPT.get(term[1], code)
    if term[0] == "lev":
        return "diagnosis" if term[1] == "diagnosis" else "race_ethnicity"
    return code


def availability(ann, rec):
    """per cohort: n of X, Y, M (best column of the record's options), ok flag, level D / E_header."""
    specs = [s for v in rec["readings"].values() for s in v]
    xs = {json.dumps(s["x"], default=list): s["x"] for s in specs}
    ycols = sorted({s["y"] for s in specs})
    xcols = sorted({x[1] for x in xs.values() if x[0] == "col"})
    xconcepts = {term_concept(x, ann.get("exposure")) for x in xs.values()}
    mod = next((s.get("mod") or s.get("frame") for s in specs if s.get("mod") or s.get("frame")), None)
    mconcept = AVAIL["modifier_to_concept"].get(ann.get("modifier"))
    ycode = ann.get("outcome")
    out = {}
    for c in COHORTS:
        nx = max((_n(k, c, xcols or None) for k in xconcepts), key=lambda v: (v == "h", v or 0), default=None)
        ny = _n(ycode, c, ycols)
        nm = _n(mconcept, c, [mod["column"]] if mod and mod.get("column") else None)
        ok = _ok(nx) and _ok(ny) and _ok(nm)
        note = None
        if ok and mod and mod.get("kind") == "levels" and mod["column"] == "race_ethnicity":
            groups = list(mod["inside"]) + list(mod.get("versus") or [])
            if c in E_COHORTS:
                note = "E_header_race_groups_unverified"
            elif c not in RACE:
                ok, note = False, "race_groups_below_rule"
            elif mod.get("versus") is None:
                ok = all(RACE[c].get(g, 0) >= MIN_SUB for g in groups) and sum(1 for v in RACE[c].values() if v >= MIN_SUB) >= 2
            else:
                ok = all(RACE[c].get(g, 0) >= MIN_SUB for g in groups)
            if not ok and note is None:
                note = "named_race_group_below_rule"
        out[c] = dict(X=nx, Y=ny, M=nm, ok=bool(ok), level=("E_header" if c in E_COHORTS and "h" in (nx, ny, nm) else
                                                            ("E" if c in E_COHORTS else "D")), note=note)
    return out


# ------------------------------------------------------------------------------------------------ claims
def compile_claim_line(o, rec_abs, src, columns):
    fam, form = o.get("modifier"), o.get("form")
    base = dict(form=form, family=fam, evidence=o.get("evidence"), xy_direction=o.get("xy_direction"))
    if form not in MOD_FORMS + ["S-only"]:
        return dict(base, testable=False, untestable_reason=f"form:{form}", record=None)
    if fam not in FAM7:
        return dict(base, testable=False, untestable_reason=f"modifier_family:{fam}", record=None)
    rec = pc.compile_claim(o, columns)
    out = dict(base, record=dict(status=rec["status"], why=rec["why"], direction_source=rec.get("direction_source"),
                                 readings=rec["readings"]))
    if rec["status"] != "ok":
        reason = rec["why"]
        return dict(out, testable=False, untestable_reason=_reason_class(reason), untestable_detail=reason)
    av = availability(o, rec)
    elig = [c for c in COHORTS if av[c]["ok"] and c not in src["final"]]
    any_ok = [c for c in COHORTS if av[c]["ok"]]
    opts = {k: len({json.dumps([s["x"], s["y"]], default=list) for s in v}) for k, v in rec["readings"].items()}
    out.update(availability=av, eligible_nonsource=elig, eligible_any=any_ok,
               readings_present=sorted(rec["readings"]), n_xy_options=opts,
               multi_column=any(n > 1 for n in opts.values()),
               paired_me=rec["readings"].get("ME"), instrument_equivalent=pc.claim_instrument_equivalent(rec))
    if form == "S-only":
        return dict(out, testable=False, untestable_reason="form:S-only (Fig 1 only)")
    if not any_ok:
        return dict(out, testable=False, untestable_reason="no_cohort_with_all_variables")
    if not elig:
        return dict(out, testable=False, untestable_reason="no_nonsource_cohort")
    if form in ("M-sub", "M-cont") and "R2" not in rec["readings"]:
        return dict(out, testable=False, untestable_reason="no_R2_reading")
    return dict(out, testable=True, untestable_reason=None)


def _reason_class(why):
    """compile reason -> reporting class (detail kept separately)."""
    w = why or ""
    for pre, cls in (("subregion_no_column", "subregion_no_column"), ("no_column", "no_column"), ("no_polarity", "no_polarity"), ("no_direction", "direction_unclear"),
                     ("direction_", "direction_unparsed"), ("modifier_unparsed", "modifier_group_unparsed"),
                     ("modifier_family", "modifier_family"), ("outcome_not_measure", "outcome_not_a_measure"),
                     ("x_equals_m_or_y", "x_equals_m_or_y"), ("y_equals_m", "y_equals_m"), ("unknown_concept", "unknown_concept"),
                     ("form", "form"), ("no_reading", "no_reading"), ("other_dementia_contrast", "other_dementia_contrast"),
                     ("stronger_in_missing", "stronger_in_missing"), ("apoe_non_e4_contrast", "apoe_non_e4_contrast"),
                     ("amyloid_cutoff_not_applicable", "amyloid_cutoff_not_applicable"),
                     ("modifier_from_outcome", "modifier_from_outcome")):
        if w.startswith(pre):
            return cls
    return "other:" + w


# ------------------------------------------------------------------------------------------------ main
def table_columns(d_dir):
    cols = set()
    for f in sorted(Path(d_dir).glob("*.csv")):
        if f.name.endswith("_key.csv"):
            continue
        with open(f) as fh:
            cols |= set(fh.readline().strip().split(","))
    return sorted(cols)


def cp(k, n):
    lo, hi = AP.cp(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else f"{k}/0"


def compile_run(run, runs_dir, corpus, out_dir, columns):
    corpus_recs = [json.loads(x) for x in open(corpus)]
    by_a = {r["a"]: r for r in corpus_recs}
    rdir = Path(runs_dir) / run
    meta = json.load(open(rdir / "_run_meta.json")) if (rdir / "_run_meta.json").exists() else {}
    abstracts, claims = [], []
    for a in sorted(by_a):
        f = rdir / f"a{a:05d}.json"
        rec_abs = by_a[a]
        if not f.exists():
            abstracts.append(dict(a=a, pmid=rec_abs.get("pmid"), status="missing"))
            continue
        d = json.load(open(f))
        fin = d.get("final") or {}
        if not fin.get("valid"):
            err = (fin.get("errors") or ["unknown"])[0]
            abstracts.append(dict(a=a, pmid=rec_abs.get("pmid"), status="invalid",
                                  reason=re.sub(r"line \d+: ", "", str(err)).split(" '")[0][:60]))
            continue
        lines = [o for o in fin.get("lines", []) if isinstance(o, dict)]
        cl = [o for o in lines if "no_claim" not in o]
        if not cl:
            nc = next((o.get("no_claim") for o in lines if "no_claim" in o), "")
            abstracts.append(dict(a=a, pmid=rec_abs.get("pmid"), status="no_claim",
                                  reason="non-human" if "non-human" in str(nc).lower() else "no claim"))
            continue
        src = sources_for(cl, rec_abs)
        paper = str(rec_abs.get("pmid") or f"a{a}")
        nmod = 0
        for k, o in enumerate(cl, start=1):
            c = compile_claim_line(o, rec_abs, src, columns)
            c.update(claim_id=f"a{a:05d}_c{k}", a=a, pmid=rec_abs.get("pmid"), paper_id=paper,
                     sources=src["final"], source_rule=src["rule"], annotation=o)
            claims.append(c)
            nmod += o.get("form") in MOD_FORMS
        abstracts.append(dict(a=a, pmid=rec_abs.get("pmid"), status="claims", n_claims=len(cl), n_modification=nmod,
                              sources=src))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "claims.jsonl", "w") as fh:
        for c in claims:
            fh.write(json.dumps(c, sort_keys=True, default=list) + "\n")
    with open(out_dir / "abstracts.jsonl", "w") as fh:
        for x in abstracts:
            fh.write(json.dumps(x, sort_keys=True, default=list) + "\n")
    summ = summarise(run, meta, abstracts, claims)
    json.dump(summ, open(out_dir / "summary.json", "w"), indent=1, sort_keys=True, default=list)
    (out_dir / "fig1_tables.txt").write_text(fig1(run, abstracts, claims, summ))
    return summ


def summarise(run, meta, abstracts, claims):
    st = Counter(x["status"] for x in abstracts)
    srcs = [x["sources"] for x in abstracts if x["status"] == "claims"]
    agree = Counter()
    for s in srcs:
        a, b = set(s["a"]), set(s["b"])
        agree["both_empty" if not a and not b else "equal" if a == b else "only_a_names_bundle" if not b else
              "only_b_names_bundle" if not a else "a_subset_b" if a < b else "b_subset_a" if b < a else "differ"] += 1
    b_only_generic = Counter()
    for s in srcs:
        extra = set(s["b"]) - set(s["a"])
        for coh in extra:
            als = [x.split(":", 1)[1] for x in s["b_aliases"] if x.startswith(coh + ":")]
            if als and all(al in GENERIC_ALIASES for al in als):
                b_only_generic[f"{coh} via {'/'.join(sorted(set(als)))}"] += 1
    rel = [c for c in claims if c["family"] in FAM7 and c["form"] in MOD_FORMS]
    return dict(
        run=run, annotator=meta.get("model"), guideline_sha256=meta.get("guideline_sha256"),
        abstracts=dict(st), invalid_reasons=dict(Counter(x.get("reason") for x in abstracts if x["status"] == "invalid")),
        no_claim_reasons=dict(Counter(x.get("reason") for x in abstracts if x["status"] == "no_claim")),
        claim_lines=len(claims),
        family_by_form={f: dict(Counter(c["form"] for c in claims if (c["family"] if c["family"] in FAM7 else "other") == f))
                        for f in FAM7 + ["other"]},
        modification_claims_7fam=len(rel), testable=sum(c["testable"] for c in rel),
        testable_by_family={f: [sum(c["testable"] for c in rel if c["family"] == f), sum(c["family"] == f for c in rel)] for f in FAM7},
        testable_by_form={f: [sum(c["testable"] for c in rel if c["form"] == f), sum(c["form"] == f for c in rel)] for f in MOD_FORMS},
        untestable_reasons=dict(Counter(c["untestable_reason"] for c in rel if not c["testable"])),
        untestable_details_top=dict(Counter(c.get("untestable_detail") for c in rel if not c["testable"] and c.get("untestable_detail")).most_common(15)),
        source_rule=dict(Counter(x["sources"]["rule"] for x in abstracts if x["status"] == "claims")),
        source_a_vs_b=dict(agree), source_b_extra_from_generic_alias_only=dict(b_only_generic.most_common()),
        abstracts_multiple_bundle_sources=sum(len(s["final"]) > 1 for s in srcs),
        outside_bundle_names_top=dict(Counter(n.strip().lower() for s in srcs for n in s["outside_bundle_names"]).most_common(15)),
        abstracts_naming_outside_bundle_only=sum(1 for s in srcs if s["rule"] == "named_outside_bundle"),
        testable_multi_column=sum(c["testable"] and c.get("multi_column", False) for c in rel),
        testable_instrument_equivalent=sum(c["testable"] and bool(c.get("instrument_equivalent")) for c in rel),
        testable_papers=len({c["paper_id"] for c in rel if c["testable"]}),
        eligible_nonsource_cohorts_median=(sorted(len(c["eligible_nonsource"]) for c in rel if c["testable"])
                                           [sum(c["testable"] for c in rel) // 2] if any(c["testable"] for c in rel) else None),
        claims_sha256=None)


def fig1(run, abstracts, claims, summ):
    L = [f"P4 Fig 1 descriptive tables - run {run} (annotator {summ.get('annotator')}). Aggregates only; Clopper-Pearson 95% CIs.",
         "MODEL annotation unless the run is the human round.", ""]
    valid = [x for x in abstracts if x["status"] in ("claims", "no_claim")]
    L.append(f"Abstracts: {len(abstracts)} in the corpus; valid {len(valid)}; invalid {summ['abstracts'].get('invalid', 0)}; "
             f"missing {summ['abstracts'].get('missing', 0)}.")
    with_mod = sum(1 for x in abstracts if x["status"] == "claims" and x.get("n_modification", 0) > 0)
    L.append(f"T1  Abstracts with >= 1 modification claim (M-sub / M-cont / M-null, any modifier): {cp(with_mod, len(valid))}")
    asserted = [c for c in claims if c["form"] in CLAIMED_MOD]
    nod = sum(c["form"] == "U-nodirection" for c in asserted)
    L.append(f"T2  Claimed modifications (M-sub / M-cont / U-nodirection) that do not say which group is stronger: {cp(nod, len(asserted))}")
    L.append("T3  Evidence type of claimed modifications (M-sub / M-cont / U-nodirection):")
    for e in EVIDENCE[:4]:
        L.append(f"      {e:26s} {cp(sum(c['evidence'] == e for c in asserted), len(asserted))}")
    nulls = [c for c in claims if c["form"] == "M-null"]
    L.append("    Evidence of M-null claims:")
    for e in ("null_test", "null_similar"):
        L.append(f"      {e:26s} {cp(sum(c['evidence'] == e for c in nulls), len(nulls))}")
    rel = [c for c in claims if c["family"] in FAM7 and c["form"] in MOD_FORMS]
    L.append("T4  Testable share by modifier family (M-sub / M-cont / M-null; eligible non-source cohort with X, Y, M):")
    for f in FAM7:
        k, n = summ["testable_by_family"][f]
        L.append(f"      {f:18s} {cp(k, n)}")
    L.append(f"      {'all 7 families':18s} {cp(summ['testable'], len(rel))}")
    L.append("T5  Untestable reasons (7-family modification claims):")
    nunt = len(rel) - summ["testable"]
    for r, k in sorted(summ["untestable_reasons"].items(), key=lambda x: -x[1]):
        L.append(f"      {r:32s} {cp(k, nunt)}")
    L.append("T6  Claim lines by modifier family x form:")
    L.append("      " + " ".join(f"{f:>13s}" for f in ALL_FORMS))
    for f, d in summ["family_by_form"].items():
        L.append(f"      {f:18s}" + " ".join(f"{d.get(x, 0):>13d}" for x in ALL_FORMS))
    L.append("Sources: rule (a) annotator cohorts vs (b) alias matching on the abstract text, abstracts with claims: "
             + ", ".join(f"{k} {v}" for k, v in sorted(summ["source_a_vs_b"].items())))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--runs-dir", default=str(MAIN / "runs"))
    ap.add_argument("--corpus", default=str(MAIN / "lit/corpus_S1P.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--columns-from", default=str(MAIN / "engine/fig3/data/D"))
    ap.add_argument("--proxy", action="store_true", help="D25c sensitivity: pre-D24e concept mappings -> claims/<run>_proxy/")
    a = ap.parse_args()
    if a.proxy:
        pc.load_grammar(MAIN / "grammar/concept_columns_P4_proxy.json")
    out = Path(a.out) if a.out else MAIN / "claims" / (a.run + ("_proxy" if a.proxy else ""))
    columns = table_columns(a.columns_from)
    s = compile_run(a.run, a.runs_dir, a.corpus, out, columns)
    h = hashlib.sha256(open(out / "claims.jsonl", "rb").read()).hexdigest()
    s["claims_sha256"] = h
    s["grammar_file"] = str(pc.GRAMMAR_FILE.name)
    json.dump(s, open(out / "summary.json", "w"), indent=1, sort_keys=True, default=list)
    keys = ("abstracts", "invalid_reasons", "no_claim_reasons", "claim_lines", "modification_claims_7fam", "testable",
            "testable_by_family", "testable_by_form", "untestable_reasons", "source_rule", "source_a_vs_b",
            "source_b_extra_from_generic_alias_only", "abstracts_multiple_bundle_sources", "abstracts_naming_outside_bundle_only",
            "testable_multi_column", "testable_instrument_equivalent", "testable_papers", "eligible_nonsource_cohorts_median",
            "claims_sha256")
    for k in keys:
        print(f"{k}: {s[k]}")


if __name__ == "__main__":
    main()
