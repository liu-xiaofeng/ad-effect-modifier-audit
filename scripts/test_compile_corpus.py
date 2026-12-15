#!/usr/bin/env python3
"""Tests for compile_corpus.py on SYNTHETIC corpus and annotation files only (written to main/scratch/test_compile/,
removed afterwards). usage: python -B test_compile_corpus.py"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compile_corpus as cc  # noqa: E402

RES = []
TMP = HERE.parent / "scratch/test_compile"


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {info}")


def claim(a, **k):
    base = dict(a=a, ref="s2", claim="synthetic", modifier="sex", modifier_text="women vs men", modifier_type="subgroups",
                symmetric=False, exposure="amyloid_pet", exposure_text="global amyloid", outcome="tau_pet",
                outcome_text="temporal tau", form="M-sub", u_reason=None, stronger_in="women", xy_direction="harmful",
                evidence="interaction_reported", main_effect="present", main_effect_ref="s1", effect_reported="p_only",
                n_total=300, cohorts=[], population="CU", note="")
    base.update(k)
    return base


def build():
    if TMP.exists():
        shutil.rmtree(TMP)
    run = TMP / "runs/synthrun"
    run.mkdir(parents=True)
    texts = {1: "Amyloid PET in ADNI participants was related to tau.",
             2: "We studied BioFINDER-2 participants with tau PET.",
             3: "A cohort study.",
             4: "Each participant underwent a PET scan and an MRI.",
             5: "Data from the Mayo Clinic Study of Aging and ADNI.",
             6: "Mice only.",
             7: "Invalid output.",
             8: "Plain text with no cohort."}
    corpus = TMP / "corpus.jsonl"
    with open(corpus, "w") as f:
        for a, t in texts.items():
            f.write(json.dumps(dict(a=a, pmid=str(1000 + a), year=2020, title="T",
                                    sentences=[dict(id="s1", section="R", text=t), dict(id="s2", section="R", text="x")])) + "\n")
        f.write(json.dumps(dict(a=9, pmid="1009", year=2020, title="T", sentences=[dict(id="s1", section="R", text="y")])) + "\n")
    files = {
        1: [claim(1, cohorts=["ADNI"])],                                            # testable outside ADNI
        2: [claim(2, cohorts=["BioFINDER-2"]), claim(2, form="U-nodirection", stronger_in=None, xy_direction="unclear",
                                                     evidence="interaction_reported")],
        3: [claim(3, modifier="other", modifier_text="tau status"), claim(3, form="S-only", evidence="stratum_only"),
            claim(3, form="M-null", stronger_in=None, evidence="null_test", xy_direction="unclear")],
        4: [claim(4, outcome="cog_domain_change", outcome_text="processing speed decline")],   # untestable: no column
        5: [claim(5, cohorts=["MCSA"], modifier="race_ethnicity", modifier_text="non-Hispanic Black vs non-Hispanic White",
                  stronger_in="non-Hispanic Black")],
        6: [dict(a=6, no_claim="non-human")],
        8: [claim(8, xy_direction="unclear", exposure="sex", exposure_text="sex", modifier="amyloid", stronger_in="A+")],
    }
    for a, lines in files.items():
        json.dump(dict(a=a, pmid=str(1000 + a), model="synthetic", attempts=[],
                       final=dict(lines=lines, errors=[], valid=True, retried=False)), open(run / f"a{a:05d}.json", "w"))
    json.dump(dict(a=7, pmid="1007", model="synthetic", attempts=[],
                   final=dict(lines=[], errors=["line 1: form 'X' is not one of the codes"], valid=False, retried=True)),
              open(run / "a00007.json", "w"))
    json.dump(dict(model="synthetic", guideline_sha256="g"), open(run / "_run_meta.json", "w"))
    return corpus


def main():
    corpus = build()
    cols = cc.table_columns(cc.MAIN / "engine/fig3/data/D")
    out = TMP / "claims"
    s = cc.compile_run("synthrun", TMP / "runs", corpus, out, cols)
    C = [json.loads(x) for x in open(out / "claims.jsonl")]
    A = {x["a"]: x for x in (json.loads(y) for y in open(out / "abstracts.jsonl"))}
    by = {c["claim_id"]: c for c in C}
    check("abstract statuses", s["abstracts"] == {"claims": 6, "no_claim": 1, "invalid": 1, "missing": 1}, str(s["abstracts"]))
    check("invalid reason recorded", list(s["invalid_reasons"].values()) == [1], str(s["invalid_reasons"]))
    check("non-human no_claim counted", s["no_claim_reasons"] == {"non-human": 1})
    c1 = by["a00001_c1"]
    check("ADNI named -> source ADNI, testable outside it", c1["sources"] == ["ADNI"] and c1["testable"]
          and "ADNI" not in c1["eligible_nonsource"] and "HABS_HD" in c1["eligible_nonsource"], str(c1["eligible_nonsource"]))
    check("paired ME and readings present", c1["paired_me"] and set(c1["readings_present"]) >= {"R2", "ME", "R1"})
    check("instrument_equivalent (amyloid -> tau, sex) True", c1["instrument_equivalent"] is True)
    check("paper id = pmid", c1["paper_id"] == "1001")
    c2 = by["a00002_c1"]
    check("outside-bundle cohort only -> no bundle source, all cohorts eligible", c2["source_rule"] == "named_outside_bundle"
          and c2["sources"] == [] and "ADNI" in c2["eligible_nonsource"], str(c2["sources"]))
    check("U-nodirection untestable by form", by["a00002_c2"]["untestable_reason"] == "form:U-nodirection")
    check("modifier 'other' untestable by family", by["a00003_c1"]["untestable_reason"] == "modifier_family:other")
    check("S-only compiled, Fig 1 only", by["a00003_c2"]["untestable_reason"] == "form:S-only (Fig 1 only)"
          and by["a00003_c2"]["record"]["status"] == "ok")
    c33 = by["a00003_c3"]
    check("M-null compiles to EQ + R2pm (+ ME via default direction) and is testable", c33["testable"] and
          {"EQ", "R2pm"} <= set(c33["readings_present"]), str(c33["readings_present"]))
    check("nothing named -> ADNI assumed", A[3]["sources"]["rule"] == "assumed_ADNI" and c33["sources"] == ["ADNI"])
    check("no column -> untestable 'no_column'", by["a00004_c1"]["untestable_reason"] == "no_column")
    check("D24a: rule (b) does NOT match 'PET scan' (generic alias case-sensitive)", A[4]["sources"]["b"] == [], str(A[4]["sources"]["b"]))
    check("D24a: upper-case SCAN still matches", cc.alias_hits("Participants from SCAN and NACC") and
          {c for c, _ in cc.alias_hits("data from the SCAN initiative")} == {"SCAN"})
    check("D24a: 'learning' / 'a4 paper' / 'pointer' lower-case do not match",
          not {c for c, _ in cc.alias_hits("learn a4 pointer scan")})
    c5 = by["a00005_c1"]
    check("union of (a) and (b): MCSA named, ADNI in text", c5["sources"] == ["ADNI", "MCSA"], str(c5["sources"]))
    check("race modifier: eligible only where both named groups >= 45 (HABS_HD, SCAN, ADNI)",
          set(c5["eligible_any"]) - {"OASIS", "AIBL"} <= {"ADNI", "HABS_HD", "SCAN"} and "HABS_HD" in c5["eligible_nonsource"],
          str(c5["eligible_any"]))
    check("multiple bundle sources counted", s["abstracts_multiple_bundle_sources"] >= 1)
    check("direction unclear for sex X -> untestable 'direction_unclear'",
          by["a00008_c1"]["untestable_reason"] == "direction_unclear", str(by["a00008_c1"]["untestable_reason"]))
    check("(a) vs (b) disagreement table present", sum(s["source_a_vs_b"].values()) == 6, str(s["source_a_vs_b"]))
    f1 = (out / "fig1_tables.txt").read_text()
    check("Fig 1 tables written with CIs", "T1" in f1 and "T5" in f1 and "[" in f1)
    h1 = hashlib.sha256((out / "claims.jsonl").read_bytes()).hexdigest()
    cc.compile_run("synthrun", TMP / "runs", corpus, TMP / "claims2", cols)
    h2 = hashlib.sha256((TMP / "claims2/claims.jsonl").read_bytes()).hexdigest()
    check("deterministic: identical output on a re-run", h1 == h2)
    shutil.rmtree(TMP)
    bad = [n for n, ok in RES if not ok]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
