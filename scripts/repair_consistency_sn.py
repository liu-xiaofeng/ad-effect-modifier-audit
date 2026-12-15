#!/usr/bin/env python3
"""COPY of scripts/repair_consistency.py (frozen; unchanged) for plan SN, made 2026-12-12: the only difference is that a
run over the prescreen-negative abstracts (input corpus_S1N) reads lit/corpus_S1N.jsonl.
P4 WP2 consistency repair pass (validator v2), main/provenance/addendum_WP2_annotator.txt section 8.
Public abstracts only; no person-level data (D table column NAMES only, as compile_corpus).

Inconsistent line (validator v2): a claim line of a valid abstract whose compiled untestable reason is
'x_equals_m_or_y'. The definition is IMPORTED, not re-implemented: compile_corpus.compile_claim_line (default = strict
grammar, columns from engine/fig3/data/D, sources from compile_corpus.sources_for), exactly as compile_corpus.compile_run.
For every abstract with >= 1 inconsistent line, ONE repair turn is appended to the stored final conversation:
  relay : user  = guideline + annotate_local.OUTPUT_NOTE + "\\n\\n---\\n\\n" + abstract block (no system prompt), then
          assistant = the final reply, then user = REPAIR text; annotate_claude_relay settings (model, effort, max_tokens,
          backoff); relay token cap: no new call once the pass exceeds CAP_FRAC x the full run's total tokens
          (input + output + cache creation + cache read in runs/<run>/_tokens.json).
  local : system = guideline + annotate_local.OUTPUT_NOTE (as the original run), user = abstract block, assistant = the
          final reply, user = REPAIR text; temperature 0, max_tokens 16384 (annotate_local settings), served by the
          same vLLM profile (scripts/repair_worker.sbatch).
  The guideline is the run's own (_run_meta.json name; sha256 checked).
Acceptance: the repaired reply replaces the abstract's lines only if it passes validator v1 (annotate_local.validate;
a cut-off reply fails) AND v2 (no line flagged). Otherwise the original lines are kept. One repair turn, no retries.
Output: runs/<run>_r2/ = all files of runs/<run>/ copied unchanged; repaired abstracts rewritten with 'repair' (the
attempt) and, if accepted, 'final' replaced and the original kept as 'final_r1'. _repair_meta.json, _repair_summary.json
(and _repair_tokens.json for the relay). Restartable (abstracts whose r2 file already has 'repair' are skipped).
Prints counts only.
usage: repair_consistency_sn.py --run RUN --backend relay|local [--port P --model NAME] [--workers 8] [--dry-run]"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402  (validate / parse / OUTPUT_NOTE / sampling)
import compile_corpus as cc  # noqa: E402  (x_equals_m_or_y definition: compile_claim_line, sources_for, table_columns)

CAP_FRAC = 0.15
REPAIR = ("Some lines break the guideline: {lines}. In each claim, the exposure (X), the outcome (Y) and the modifier (M) "
          "must be three different variables (§2, Atomic). A plain difference in the level of one quantity between groups "
          "is NOT a claim unless a third variable conditions it (§2, Do NOT record). Re-read the abstract and return the "
          "corrected complete set of JSON lines for this abstract: fix the variables where the sentence states a real "
          "modification, and drop lines that only state a level difference. If no claim remains, return the no_claim line.")
KEY = ("ref", "modifier", "modifier_type", "exposure", "outcome", "form", "evidence", "xy_direction", "stronger_in")
COLUMNS = cc.table_columns(MAIN / "engine/fig3/data/D")
_LOCK = threading.Lock()
TOK = Counter()


def claim_lines(lines):
    return [o for o in lines if isinstance(o, dict) and "no_claim" not in o]


def flags(lines, rec):
    """1-based numbers (among the reply's JSON objects) of the lines compile_corpus marks x_equals_m_or_y."""
    objs = [o for o in lines if isinstance(o, dict)]
    cl = claim_lines(objs)
    if not cl:
        return []
    src = cc.sources_for(cl, rec)
    return [k for k, o in enumerate(objs, start=1)
            if "no_claim" not in o and cc.compile_claim_line(o, rec, src, COLUMNS)["untestable_reason"] == "x_equals_m_or_y"]


def fmt_lines(nums):
    return f"line {nums[0]}" if len(nums) == 1 else "lines " + ", ".join(str(n) for n in nums)


def account(orig, new, flagged):
    """Descriptive line accounting for an accepted repair (multiset matching).
    Flagged lines: 'unchanged' (identical KEY in the reply), else 'fixed' (a reply line with the same ref remains),
    else 'dropped'. Other original lines: unchanged / changed / dropped likewise. Reply lines left over: 'added'."""
    objs = [o for o in orig if isinstance(o, dict) and "no_claim" not in o]
    pool = [o for o in claim_lines(new)]
    used = [False] * len(pool)
    out = Counter()
    order = sorted(range(len(objs)), key=lambda i: (i + 1) not in flagged)        # flagged lines first
    status = {}
    for i in order:                                                               # identical lines
        k = tuple(objs[i].get(f) for f in KEY)
        j = next((j for j, p in enumerate(pool) if not used[j] and tuple(p.get(f) for f in KEY) == k), None)
        if j is not None:
            used[j], status[i] = True, "unchanged"
    for i in order:                                                               # same sentence
        if i in status:
            continue
        j = next((j for j, p in enumerate(pool) if not used[j] and p.get("ref") == objs[i].get("ref")), None)
        if j is not None:
            used[j] = True
            status[i] = "fixed" if (i + 1) in flagged else "changed"
        else:
            status[i] = "dropped"
    for i, s in status.items():
        out[("flagged_" if (i + 1) in flagged else "other_") + s] += 1
    out["added"] = sum(1 for u in used if not u)
    return out


def guideline_text(meta):
    g = MAIN / "lit" / meta["guideline"]
    assert hashlib.sha256(g.read_bytes()).hexdigest() == meta["guideline_sha256"], "guideline changed since the run"
    return g.read_text()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--backend", choices=["relay", "local"], required=True)
    ap.add_argument("--port", type=int)
    ap.add_argument("--model")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src_dir, r2 = MAIN / "runs" / a.run, MAIN / "runs" / f"{a.run}_r2"
    meta = json.load(open(src_dir / "_run_meta.json"))
    gtext = guideline_text(meta)
    # plan SN (2026-12-12): a run over the prescreen-negative abstracts reads lit/corpus_S1N.jsonl; every other run as before
    cfile = MAIN / "lit" / ("corpus_S1N.jsonl" if meta.get("input") == "corpus_S1N" else "corpus_S1P.jsonl")
    corpus = {json.loads(x)["a"]: json.loads(x) for x in open(cfile)}
    todo = []
    for a_ in sorted(corpus):
        d = json.load(open(src_dir / f"a{a_:05d}.json"))
        if not d["final"].get("valid"):
            continue
        fl = flags(d["final"]["lines"], corpus[a_])
        if fl:
            todo.append((a_, fl))
    n_lines = sum(len(f) for _, f in todo)
    print(f"{a.run}: abstracts with >= 1 inconsistent line {len(todo)}; inconsistent lines {n_lines}", flush=True)
    if a.dry_run:
        print("example repair message (line numbers only): " + REPAIR.format(lines=fmt_lines(todo[0][1]))[:60] + " ...")
        return
    if not r2.exists():
        tmp = MAIN / "runs" / f".{a.run}_r2.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(src_dir, tmp)                                             # originals copied unchanged
        tmp.rename(r2)
    logs = r2 / "_repair_logs"
    logs.mkdir(exist_ok=True)
    rmeta = dict(source_run=a.run, backend=a.backend, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 compile_corpus_sha256=hashlib.sha256((MAIN / "scripts/compile_corpus.py").read_bytes()).hexdigest(),
                 grammar=cc.pc.GRAMMAR_FILE.name, definition="compile_corpus.compile_claim_line untestable_reason == x_equals_m_or_y",
                 repair_text=REPAIR, abstracts_flagged=len(todo), lines_flagged=n_lines, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if a.backend == "relay":
        import anthropic  # noqa: F401
        import annotate_claude_relay as cr
        t = json.load(open(src_dir / "_tokens.json"))
        full = sum(int(t.get(f) or 0) for f in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        cap = int(CAP_FRAC * full)
        rmeta.update(model=cr.MODEL, max_tokens=cr.MAX_TOKENS, effort=cr.EFFORT, full_run_total_tokens=full, token_cap=cap)
        base, tok = cr.load_keys()
        client = cr.anthropic.Anthropic(base_url=base, auth_token=tok, max_retries=0, timeout=900.0)
        del tok
    else:
        from openai import OpenAI
        client = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="EMPTY", timeout=3600, max_retries=1)
        rmeta.update(model=a.model, max_tokens=al.MAX_TOKENS, temperature=0.0)
        cap, base = None, None
    json.dump(rmeta, open(r2 / "_repair_meta.json", "w"), indent=1)
    stop = {"cap": False}

    def one(item):
        a_, fl = item
        f = r2 / f"a{a_:05d}.json"
        d = json.load(open(f))
        if "repair" in d:
            return "already_done"
        rec = corpus[a_]
        final_reply = d["attempts"][-1]["reply"]
        msg = REPAIR.format(lines=fmt_lines(fl))
        if a.backend == "relay":
            if stop["cap"]:
                return "skipped_token_cap"
            msgs = [{"role": "user", "content": gtext + al.OUTPUT_NOTE + "\n\n---\n\n" + rec["block"]},
                    {"role": "assistant", "content": final_reply}, {"role": "user", "content": msg}]
            r = cr.call(client, msgs, logs, a_)
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            reasoning = "".join(getattr(b, "thinking", "") or "" for b in r.content if getattr(b, "type", "") == "thinking")
            finish, u, rmodel = r.stop_reason, (r.usage.model_dump() if r.usage else {}), r.model
            with _LOCK:
                TOK["calls"] += 1
                for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
                    TOK[k] += int(u.get(k) or 0)
                TOK["model:" + str(rmodel)] += 1
                tot = sum(TOK[k] for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
                if tot > cap:
                    stop["cap"] = True
                json.dump(dict(TOK, total=tot, cap=cap), open(r2 / "_repair_tokens.json", "w"), indent=1)
        else:
            msgs = [{"role": "system", "content": gtext + al.OUTPUT_NOTE}, {"role": "user", "content": rec["block"]},
                    {"role": "assistant", "content": final_reply}, {"role": "user", "content": msg}]
            r = client.chat.completions.create(model=a.model, messages=msgs, temperature=0.0, max_tokens=al.MAX_TOKENS)
            m = r.choices[0].message
            text = m.content or ""
            reasoning = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or ""
            finish, u, rmodel = r.choices[0].finish_reason, (r.usage.model_dump() if r.usage else None), a.model
        objs = al.parse(text)
        e1 = al.validate(rec, objs)
        if finish in ("length", "max_tokens"):
            e1 = ["the reply was cut off (too long)"] + e1
        v2 = flags(objs, rec) if not e1 else None
        accepted = not e1 and not v2
        rep = dict(inconsistent_lines=fl, message=msg, reply=text, reasoning=reasoning, lines=objs, errors_v1=e1,
                   v2_flagged_lines=v2, finish=finish, usage=u, resp_model=rmodel, accepted=accepted,
                   time=time.strftime("%Y-%m-%d %H:%M:%S"))
        d["repair"] = rep
        if accepted:
            d["final_r1"] = d["final"]
            d["final"] = dict(lines=objs, errors=[], valid=True, retried=d["final"].get("retried", False), repaired=True)
            rep["accounting"] = dict(account(d["final_r1"]["lines"], objs, set(fl)))
        tmp = f.with_suffix(".json.tmp")
        json.dump(d, open(tmp, "w"), indent=1, ensure_ascii=False)
        tmp.replace(f)
        return "accepted" if accepted else ("rejected_v1" if e1 else "rejected_v2")

    st = Counter()

    def job(item):
        try:
            return one(item)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if base:
                msg = msg.replace(base, "<base>")
            print(f"  a={item[0]}: errored ({type(e).__name__}: {msg[:160]})", flush=True)
            return "errored"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, s in enumerate(ex.map(job, todo), start=1):
            st[s] += 1
            if k % 25 == 0 or k == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {dict(st)}", flush=True)
    # summary over the r2 folder (counts only)
    S = Counter()
    for a_, fl in todo:
        d = json.load(open(r2 / f"a{a_:05d}.json"))
        rep = d.get("repair")
        if not rep:
            S["not_attempted"] += 1
            S["flagged_lines_unchanged_not_attempted"] += len(fl)
            continue
        S["attempted"] += 1
        if rep["accepted"]:
            S["accepted"] += 1
            S["accepted_to_no_claim"] += not claim_lines(rep["lines"])
            for k, v in rep["accounting"].items():
                S[k] += v
        else:
            S["rejected_v1" if rep["errors_v1"] else "rejected_v2"] += 1
            S["flagged_lines_unchanged_rejected"] += len(fl)
    summ = dict(run=f"{a.run}_r2", abstracts_flagged=len(todo), lines_flagged=n_lines, status=dict(st), counts=dict(S),
                tokens=dict(TOK) if a.backend == "relay" else None, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(summ, open(r2 / "_repair_summary.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
