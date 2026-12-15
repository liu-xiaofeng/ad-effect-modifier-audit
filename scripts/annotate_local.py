#!/usr/bin/env python3
"""P4 main, WP2: annotation client. One LOCAL model (vLLM, OpenAI-compatible port) codes the effect-modifier claims of
one abstract per request, following the guideline given by --guideline (default lit/GUIDELINE_P4_v1.md; v1.1 for F1).

  system  = the full guideline text + a short output instruction (OUTPUT_NOTE below)
  user    = the abstract block exactly as rendered by build_corpus.py: index a, year, title, section labels and numbered
            sentences (no PMID, journal, stratum or prescreen result)
Sampling as the earlier local typing clients (xg_annotate.py): temperature 0, max_tokens 16384, server-side
chat template (thinking setting of the serving profile). Validation is against the guideline's code lists and format
only; on any error the errors are sent back ONCE and the retry is accepted as final (still-invalid lines are kept as
given and flagged). The client never edits annotation content. Every retry is logged in runs/<run>/_repairs.log.
Restartable: one result file per abstract (runs/<run>/a<index>.json); existing files are skipped.
Prints progress counts only.
usage: annotate_local.py --input pilot300|corpus_S1P|corpus_S1N --run NAME --port P --model NAME [--guideline FILE] [--workers 32]
                         [--limit 8] [--only 1,2]
Change log: 2026-11-21 (addendum_WP2_annotator.txt, F1): --guideline argument; evidence null accepted for U-form /
U-vague (guideline v1.1 section 3.4). Nothing else changed."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
from openai import OpenAI  # noqa: E402

MAIN = Path(__file__).resolve().parents[1]
GUIDE = MAIN / "lit/GUIDELINE_P4_v1.md"
INPUTS = {"pilot300": MAIN / "lit/pilot300.jsonl", "corpus_S1P": MAIN / "lit/corpus_S1P.jsonl",
          "corpus_S1N": MAIN / "lit/corpus_S1N.jsonl"}   # plan SN (2026-12-12): the prescreen-negative abstracts
MAX_TOKENS = 16384
OUTPUT_NOTE = """

---

## OUTPUT INSTRUCTION FOR THIS SESSION

You will be given ONE abstract. Code it following the guideline above. Reply with the JSON lines for this abstract
only, in the format of section 4: one JSON object per claim, one object per line, with "a" equal to the index shown in
the abstract header (`### a=...`). If the abstract has no effect-modifier claim, reply with the single no_claim line.
Put the lines inside one ```json fenced block and write nothing after the block."""

MOD = ["sex", "apoe4", "race_ethnicity", "age", "education_reserve", "amyloid", "clinical_stage", "other"]
XY = ["amyloid_pet", "amyloid_pet_change", "tau_pet", "tau_pet_change", "fdg_pet", "mri_hippocampus",
      "mri_structure_other", "mri_change", "mri_wmh", "imaging_other", "plasma_ptau", "plasma_abeta", "plasma_nfl_gfap",
      "csf_abeta", "csf_tau", "fluid_other", "cog_global", "cog_domain", "cog_global_change", "cog_domain_change",
      "diagnosis", "progression", "sex", "apoe4", "race_ethnicity", "age", "education_reserve", "vascular_metabolic",
      "lifestyle_psychosocial", "neuropsychiatric_sleep", "treatment", "genetic_other", "neuropathology", "other"]
FORM = ["M-sub", "M-cont", "M-null", "S-only", "U-nodirection", "U-form", "U-vague"]
UREASON = ["three_way", "compound_group", "prediction", "threshold", "mediation", "trajectory", "other"]
EVID = ["interaction_reported", "interaction_methods_only", "subgroup_contrast", "comparative_unspecified",
        "null_test", "null_similar", "stratum_only"]
MAINE = ["present", "null", "not_stated"]
EFF = ["effect", "p_only", "none"]
MTYPE = ["subgroups", "continuous"]
CODED = dict(modifier=MOD, modifier_type=MTYPE, exposure=XY, outcome=XY, form=FORM, evidence=EVID,
             main_effect=MAINE, effect_reported=EFF)
REF = re.compile(r"^\s*(title|s\d+)(\s*[+,]\s*(title|s\d+))*\s*$", re.I)
_LOCK = threading.Lock()


def parse(text):
    """All top-level JSON objects in the last ```json block (or in the whole reply); a top-level list is flattened."""
    m = re.findall(r"```(?:json)?\s*(.*?)```", text or "", flags=re.S)
    cand = m[-1] if m else (text or "")
    dec, objs, i = json.JSONDecoder(), [], 0
    while i < len(cand):
        j = min([p for p in (cand.find("{", i), cand.find("[", i)) if p >= 0], default=-1)
        if j < 0:
            break
        try:
            o, end = dec.raw_decode(cand, j)
        except json.JSONDecodeError:
            i = j + 1
            continue
        objs += [x for x in o] if isinstance(o, list) else [o]
        i = end
    return objs


def validate(rec, objs):
    a, nsent = rec["a"], len(rec["sentences"])
    errs = []
    if not objs:
        return ["no JSON object found; reply with the JSON lines of section 4 inside one ```json block"]
    claims = [o for o in objs if isinstance(o, dict) and "no_claim" not in o]
    nocl = [o for o in objs if isinstance(o, dict) and "no_claim" in o]
    if any(not isinstance(o, dict) for o in objs):
        errs.append("every line must be a JSON object")
    if nocl and claims:
        errs.append("a no_claim line must not be combined with claim lines")
    if len(claims) > 5:
        errs.append(f"{len(claims)} claim lines; at most 5 per abstract (conclusions first, then results in order)")
    for k, o in enumerate(x for x in objs if isinstance(x, dict)):
        tag = f"line {k + 1}"
        if o.get("a") != a:
            errs.append(f"{tag}: \"a\" must be {a} (the index of this abstract)")
        if "no_claim" in o:
            continue
        for f, codes in CODED.items():
            if f == "evidence" and o.get(f) is None and o.get("form") in ("U-form", "U-vague"):
                continue                                  # guideline v1.1 section 3.4: U-form / U-vague take evidence null
            if o.get(f) not in codes:
                errs.append(f"{tag}: {f} '{o.get(f)}' is not one of the codes {codes}")
        if o.get("form") == "U-form" and o.get("u_reason") not in UREASON:
            errs.append(f"{tag}: form U-form needs u_reason, one of {UREASON}")
        d = o.get("xy_direction")
        if not (d in ("harmful", "protective", "unclear") or (isinstance(d, str) and d.startswith("worse in ") and len(d) > 9)):
            errs.append(f"{tag}: xy_direction '{d}' must be \"harmful\", \"protective\", \"unclear\" or \"worse in <group>\"")
        if not isinstance(o.get("claim"), str) or not o.get("claim", "").strip():
            errs.append(f"{tag}: claim text missing")
        ref = o.get("ref")
        if not isinstance(ref, str) or not REF.match(ref):
            errs.append(f"{tag}: ref '{ref}' must be a sentence label such as \"s4\" or \"s4+s5\"")
        else:
            bad = [n for n in re.findall(r"s(\d+)", ref, flags=re.I) if not 1 <= int(n) <= nsent]
            if bad:
                errs.append(f"{tag}: ref '{ref}' names a sentence that does not exist (this abstract has s1-s{nsent})")
        if "symmetric" in o and not isinstance(o["symmetric"], bool):
            errs.append(f"{tag}: symmetric must be true or false")
        n = o.get("n_total")
        if n is not None and not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
            errs.append(f"{tag}: n_total must be a positive integer or null")
        if not isinstance(o.get("cohorts", []), list):
            errs.append(f"{tag}: cohorts must be a list")
    return errs


def process(rec, client, model, outdir, system):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": rec["block"]}]
    out = {"a": rec["a"], "pmid": rec["pmid"], "model": model, "attempts": []}
    for attempt in range(2):
        r = client.chat.completions.create(model=model, messages=msgs, temperature=0.0, max_tokens=MAX_TOKENS)
        msg = r.choices[0].message
        text = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        objs = parse(text)
        errs = validate(rec, objs)
        if r.choices[0].finish_reason == "length":
            errs = ["the reply was cut off (too long); give only the JSON lines"] + errs
        out["attempts"].append({"reply": text, "reasoning": reasoning, "lines": objs, "errors": errs,
                                "finish": r.choices[0].finish_reason,
                                "usage": r.usage.model_dump() if r.usage else None})
        if not errs:
            break
        if attempt == 0:
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Your reply does not follow the output format of the guideline:\n- "
                      + "\n- ".join(errs) + "\nReturn the corrected complete set of JSON lines for this abstract, in one "
                      "```json block. Use only the codes listed in the guideline."}]
    fin = out["attempts"][-1]
    out["final"] = {"lines": fin["lines"], "errors": fin["errors"], "valid": not fin["errors"],
                    "retried": len(out["attempts"]) > 1}
    if len(out["attempts"]) > 1:
        with _LOCK, open(outdir / "_repairs.log", "a") as f:
            f.write(json.dumps({"a": rec["a"], "first_errors": out["attempts"][0]["errors"],
                                "after_retry": fin["errors"], "valid_after_retry": not fin["errors"]}) + "\n")
    tmp = outdir / f"a{rec['a']:05d}.json.tmp"
    json.dump(out, open(tmp, "w"), indent=1, ensure_ascii=False)
    tmp.replace(outdir / f"a{rec['a']:05d}.json")
    return ("ok" if not out["final"]["retried"] else "ok_after_retry") if out["final"]["valid"] else "invalid"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=list(INPUTS), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--guideline", default=str(GUIDE), help="guideline file (default lit/GUIDELINE_P4_v1.md)")
    a = ap.parse_args()
    guide = Path(a.guideline)
    system = guide.read_text() + OUTPUT_NOTE
    R = [json.loads(l) for l in open(INPUTS[a.input])]
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        R = [r for r in R if r["a"] in keep]
    out = MAIN / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "_run_meta.json"
    info = {"input": a.input, "input_sha256": hashlib.sha256(INPUTS[a.input].read_bytes()).hexdigest(),
            "guideline": guide.name, "guideline_sha256": hashlib.sha256(guide.read_bytes()).hexdigest(),
            "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model": a.model, "max_tokens": MAX_TOKENS, "temperature": 0.0}
    if meta.exists():
        old = json.load(open(meta))
        diff = [k for k in info if old.get(k) != info[k]]
        if diff:
            raise SystemExit(f"run {a.run} was started with different {diff}; use a new run name")
    else:
        json.dump(info, open(meta, "w"), indent=1)
    todo = [r for r in R if not (out / f"a{r['a']:05d}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    client = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="EMPTY", timeout=3600, max_retries=1)
    print(f"[{time.strftime('%H:%M:%S')}] {a.run}: input {a.input}, {len(R)} abstracts, {len(todo)} to do", flush=True)
    st, t0 = Counter(), time.time()

    def job(r):
        try:
            return process(r, client, a.model, out, system)
        except Exception as e:  # noqa: BLE001
            print(f"  a={r['a']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return "error"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, s in enumerate(ex.map(job, todo), start=1):
            st[s] += 1
            if k % 25 == 0 or k == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {dict(st)}", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] {a.run} done: {dict(st)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
