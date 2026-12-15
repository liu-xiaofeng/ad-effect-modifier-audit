#!/usr/bin/env python3
"""P4 plan NF: the consistency repair pass (validator v2) for the annotations made through official APIs.

Everything that defines the pass is IMPORTED from scripts/repair_consistency.py, unchanged: the flagged lines (flags:
compile_corpus x_equals_m_or_y), the REPAIR text, the line numbering (fmt_lines), the guideline check (guideline_text)
and the line accounting (account). The acceptance rule is the same: the repaired reply replaces the abstract's lines
only if it passes annotate_local.validate (a cut-off reply fails) and no line is flagged again; otherwise the original
lines are kept. One repair turn, no retries. Output runs/<run>_r2/ in the same layout (_repair_meta.json,
_repair_summary.json, 'repair' / 'final_r1' fields).
The repair turn uses the run's own backend and settings (scripts/annotate_api_nf.py): system = guideline +
OUTPUT_NOTE, user = abstract block, assistant = the final reply, user = REPAIR text, as the local backend of
repair_consistency.py.
Modes:
  --backend gemini            send the repair turns here (Vertex AI, as the run).
  --export FILE               write the repair requests (system, turns) for a run made elsewhere (OpenAI via Codex).
  --import FILE               read the replies to those requests (JSONL: a, reply, finish, usage, resp_model) and
                              apply the acceptance rule here.
Prints counts only.
usage: nf_repair.py --run RUN (--backend gemini | --export FILE | --import FILE) [--workers 16] [--dry-run]"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402
import repair_consistency as RC  # noqa: E402  (flags, REPAIR, fmt_lines, account, guideline_text, claim_lines)


def todo_list(src_dir, corpus):
    todo = []
    for a_ in sorted(corpus):
        f = src_dir / f"a{a_:05d}.json"
        if not f.exists():
            continue
        d = json.load(open(f))
        if not d["final"].get("valid"):
            continue
        fl = RC.flags(d["final"]["lines"], corpus[a_])
        if fl:
            todo.append((a_, fl))
    return todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--backend", choices=["gemini"])
    g.add_argument("--export")
    g.add_argument("--import", dest="imp")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src_dir, r2 = MAIN / "runs" / a.run, MAIN / "runs" / f"{a.run}_r2"
    meta = json.load(open(src_dir / "_run_meta.json"))
    gtext = RC.guideline_text(meta)
    system = gtext + al.OUTPUT_NOTE
    corpus = {json.loads(x)["a"]: json.loads(x) for x in open(MAIN / "lit/corpus_S1P.jsonl")}
    missing = [x for x in corpus if not (src_dir / f"a{x:05d}.json").exists()]
    assert not missing, f"{len(missing)} abstracts without a result file; finish the run first"
    todo = todo_list(src_dir, corpus)
    n_lines = sum(len(f) for _, f in todo)
    print(f"{a.run}: abstracts with >= 1 inconsistent line {len(todo)}; inconsistent lines {n_lines}", flush=True)
    if a.dry_run:
        return

    def turns_for(a_, fl):
        d = json.load(open(src_dir / f"a{a_:05d}.json"))
        return [("user", corpus[a_]["block"]), ("assistant", d["attempts"][-1]["reply"]),
                ("user", RC.REPAIR.format(lines=RC.fmt_lines(fl)))]

    if a.export:
        with open(a.export, "w") as f:
            for a_, fl in todo:
                f.write(json.dumps({"a": a_, "inconsistent_lines": fl, "turns": turns_for(a_, fl)}, ensure_ascii=False) + "\n")
        print(f"wrote {len(todo)} repair requests to {a.export} (system prompt = the run's guideline + OUTPUT_NOTE)")
        return

    if not r2.exists():
        tmp = MAIN / "runs" / f".{a.run}_r2.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(src_dir, tmp)
        tmp.rename(r2)
    rmeta = dict(source_run=a.run, backend=a.backend or "import", api=meta.get("api"), level=meta.get("level"),
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 repair_consistency_sha256=hashlib.sha256((MAIN / "scripts/repair_consistency.py").read_bytes()).hexdigest(),
                 compile_corpus_sha256=hashlib.sha256((MAIN / "scripts/compile_corpus.py").read_bytes()).hexdigest(),
                 definition="compile_corpus.compile_claim_line untestable_reason == x_equals_m_or_y",
                 repair_text=RC.REPAIR, abstracts_flagged=len(todo), lines_flagged=n_lines,
                 started=time.strftime("%Y-%m-%d %H:%M:%S"))
    replies = {}
    if a.imp:
        for line in open(a.imp):
            x = json.loads(line)
            replies[int(x["a"])] = x
        rmeta["imported_from"] = Path(a.imp).name
        rmeta["imported_sha256"] = hashlib.sha256(Path(a.imp).read_bytes()).hexdigest()
        be = None
    else:
        import annotate_api_nf as NF
        key = NF.load_key("gemini")
        be = NF.Backend("gemini", meta["level"], key)
        del key
        assert be.model == meta["model"], "model differs from the run"
    json.dump(rmeta, open(r2 / "_repair_meta.json", "w"), indent=1)
    TOKS = Counter()

    def one(item):
        a_, fl = item
        f = r2 / f"a{a_:05d}.json"
        d = json.load(open(f))
        if "repair" in d:
            return "already_done"
        rec = corpus[a_]
        turns = turns_for(a_, fl)
        if be is not None:
            text, finish, u, rmodel = NF.call(be, system, turns, r2, a_)
            NF.count_usage(u, rmodel)
        else:
            if a_ not in replies:
                return "not_attempted"
            x = replies[a_]
            text, finish, u, rmodel = x.get("reply") or "", x.get("finish"), x.get("usage"), x.get("resp_model")
        objs = al.parse(text)
        e1 = al.validate(rec, objs)
        if finish in ("length", "max_tokens"):
            e1 = ["the reply was cut off (too long)"] + e1
        v2 = RC.flags(objs, rec) if not e1 else None
        accepted = not e1 and not v2
        rep = dict(inconsistent_lines=fl, message=turns[-1][1], reply=text, reasoning="", lines=objs, errors_v1=e1,
                   v2_flagged_lines=v2, finish=finish, usage=u, resp_model=rmodel, accepted=accepted,
                   time=time.strftime("%Y-%m-%d %H:%M:%S"))
        d["repair"] = rep
        if accepted:
            d["final_r1"] = d["final"]
            d["final"] = dict(lines=objs, errors=[], valid=True, retried=d["final"].get("retried", False), repaired=True)
            rep["accounting"] = dict(RC.account(d["final_r1"]["lines"], objs, set(fl)))
        tmp = f.with_suffix(".json.tmp")
        json.dump(d, open(tmp, "w"), indent=1, ensure_ascii=False)
        tmp.replace(f)
        return "accepted" if accepted else ("rejected_v1" if e1 else "rejected_v2")

    st = Counter()

    def job(item):
        try:
            return one(item)
        except Exception as e:  # noqa: BLE001
            print(f"  a={item[0]}: errored ({type(e).__name__}: {str(e)[:160]})", flush=True)
            return "errored"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, s in enumerate(ex.map(job, todo), start=1):
            st[s] += 1
            if k % 25 == 0 or k == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {dict(st)}", flush=True)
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
            S["accepted_to_no_claim"] += not RC.claim_lines(rep["lines"])
            for k, v in rep["accounting"].items():
                S[k] += v
        else:
            S["rejected_v1" if rep["errors_v1"] else "rejected_v2"] += 1
            S["flagged_lines_unchanged_rejected"] += len(fl)
    if be is not None:
        TOKS.update(NF.TOK)
    summ = dict(run=f"{a.run}_r2", abstracts_flagged=len(todo), lines_flagged=n_lines, status=dict(st), counts=dict(S),
                tokens=dict(TOKS) or None, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(summ, open(r2 / "_repair_summary.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
