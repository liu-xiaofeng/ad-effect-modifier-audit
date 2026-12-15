#!/usr/bin/env python3
"""P4 main, WP2 F2 (main/provenance/addendum_WP2_annotator.txt section 6): annotation with Claude through a commercial
API gateway (relay), one abstract per request. Public PubMed abstracts only; no person-level data.

Protocol (addendum section 6):
  - official anthropic SDK; Anthropic(base_url=RELAY_BASE_URL, auth_token=RELAY_TOKEN), both read from the
    environment (or the key file named by ADAGENT_KEY_FILE). The token is never printed or written anywhere.
  - model claude-opus-5-5, output_config {"effort": "high"}, max_tokens 16000, default sampling (no sampling params).
  - NO system prompt (the relay overrides it). The single user message is
      guideline text + annotate_local.OUTPUT_NOTE + "\\n\\n---\\n\\n" + the rendered abstract block.
  - parse / validate / OUTPUT_NOTE are imported from annotate_local.py, so the format rules are identical; the same
    one-retry rule (errors sent back once, retry accepted as final) and the same per-abstract output file
    (runs/<run>/a<index>.json; fields as annotate_local plus resp_model, stop_reason and the full usage per attempt).
  - Transport errors (429, 5xx, connection, timeout): exponential backoff, at most 5 tries per call; after that the
    abstract is marked errored (no result file, so it stays re-runnable) and logged in _errors.log.
  - Hard stop when more than 20 consecutive calls fail. Running token totals (input, output, cache creation, cache
    read, calls, reply model ids) in runs/<run>/_tokens.json. Restartable.
Prints progress counts only.
usage: annotate_claude_relay.py --input pilot300|corpus_S1P --run NAME [--guideline FILE] [--workers 8] [--limit N] [--only 1,2]"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402  (parse, validate, OUTPUT_NOTE, INPUTS: identical rules)
import anthropic  # noqa: E402

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
EFFORT = "high"
KEYS = Path(os.environ.get("ADAGENT_KEY_FILE", "/path/to/keys.env"))  # key file (lines NAME=value)
TRIES, MAX_CONSEC_FAIL = 5, 20
RETRY_NOTE = ("Your reply does not follow the output format of the guideline:\n- {errs}\nReturn the corrected complete set "
              "of JSON lines for this abstract, in one ```json block. Use only the codes listed in the guideline.")  # = annotate_local
_LOCK = threading.Lock()
STATE = {"consec_fail": 0, "stop": False}
TOK = Counter()
MODELS = Counter()


class HardStop(Exception):
    pass


def load_keys():
    env = {}
    for line in (open(KEYS) if KEYS.exists() else []):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    env.update({k: os.environ[k] for k in ("RELAY_BASE_URL", "RELAY_TOKEN") if os.environ.get(k)})
    base, tok = env.get("RELAY_BASE_URL"), env.get("RELAY_TOKEN")
    if not base or not tok:
        raise SystemExit("RELAY_BASE_URL / RELAY_TOKEN missing (environment or the key file named by ADAGENT_KEY_FILE)")
    return base, tok


def save_tokens(outdir):
    with _LOCK:
        d = dict(TOK)
        d["reply_model_ids"] = dict(MODELS)
        d["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = outdir / "_tokens.json.tmp"
        json.dump(d, open(tmp, "w"), indent=1)
        tmp.replace(outdir / "_tokens.json")


def call(client, msgs, outdir, a):
    """One API call with backoff on transport errors. Returns the response or raises after TRIES failures."""
    last = None
    for k in range(TRIES):
        if STATE["stop"]:
            raise HardStop()
        try:
            r = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, messages=msgs, output_config={"effort": EFFORT})
            with _LOCK:
                STATE["consec_fail"] = 0
            return r
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.APITimeoutError,
                anthropic.InternalServerError, anthropic.APIStatusError) as e:
            status = getattr(e, "status_code", None)
            last = f"{type(e).__name__} status={status}"
            with _LOCK:
                STATE["consec_fail"] += 1
                if STATE["consec_fail"] > MAX_CONSEC_FAIL:
                    STATE["stop"] = True
                with open(outdir / "_errors.log", "a") as f:
                    f.write(json.dumps({"a": a, "try": k + 1, "error": last, "time": time.strftime("%H:%M:%S")}) + "\n")
            if isinstance(e, anthropic.APIStatusError) and status is not None and status < 500 and status != 429:
                break                                             # 4xx other than 429: not transient
            time.sleep(min(120, 5 * 2 ** k) + random.uniform(0, 3))
    raise RuntimeError(f"call failed after retries: {last}")


def process(rec, client, outdir, guide_text):
    msgs = [{"role": "user", "content": guide_text + al.OUTPUT_NOTE + "\n\n---\n\n" + rec["block"]}]
    out = {"a": rec["a"], "pmid": rec["pmid"], "model": MODEL, "attempts": []}
    for attempt in range(2):
        r = call(client, msgs, outdir, rec["a"])
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        reasoning = "".join(getattr(b, "thinking", "") or "" for b in r.content if getattr(b, "type", "") == "thinking")
        objs = al.parse(text)
        errs = al.validate(rec, objs)
        if r.stop_reason == "max_tokens":
            errs = ["the reply was cut off (too long); give only the JSON lines"] + errs
        u = r.usage.model_dump() if r.usage else {}
        out["attempts"].append({"reply": text, "reasoning": reasoning, "lines": objs, "errors": errs,
                                "finish": r.stop_reason, "stop_reason": r.stop_reason, "resp_model": r.model,
                                "usage": u})
        with _LOCK:
            TOK["calls"] += 1
            for f in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
                TOK[f] += int(u.get(f) or 0)
            MODELS[r.model] += 1
        save_tokens(outdir)
        if not errs:
            break
        if attempt == 0:
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": RETRY_NOTE.format(errs="\n- ".join(errs))}]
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
    ap.add_argument("--input", choices=list(al.INPUTS), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--guideline", default=str(MAIN / "lit/GUIDELINE_P4_v1.1.md"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    guide = Path(a.guideline)
    guide_text = guide.read_text()
    R = [json.loads(l) for l in open(al.INPUTS[a.input])]
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        R = [r for r in R if r["a"] in keep]
    out = MAIN / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "_run_meta.json"
    info = {"input": a.input, "input_sha256": hashlib.sha256(al.INPUTS[a.input].read_bytes()).hexdigest(),
            "guideline": guide.name, "guideline_sha256": hashlib.sha256(guide.read_bytes()).hexdigest(),
            "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "annotate_local_sha256": hashlib.sha256((MAIN / "scripts/annotate_local.py").read_bytes()).hexdigest(),
            "model": MODEL, "max_tokens": MAX_TOKENS, "output_config": {"effort": EFFORT}, "sampling": "default",
            "system_prompt": None, "route": "API gateway (RELAY_BASE_URL); token not stored",
            "anthropic_sdk": anthropic.__version__}
    if meta.exists():
        old = json.load(open(meta))
        diff = [k for k in info if old.get(k) != info[k]]
        if diff:
            raise SystemExit(f"run {a.run} was started with different {diff}; use a new run name")
    else:
        json.dump(info, open(meta, "w"), indent=1)
    if (out / "_tokens.json").exists():                       # continue the running totals on restart
        old = json.load(open(out / "_tokens.json"))
        MODELS.update(old.pop("reply_model_ids", {}))
        old.pop("updated", None)
        TOK.update({k: v for k, v in old.items() if isinstance(v, int)})
    todo = [r for r in R if not (out / f"a{r['a']:05d}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    base, tok = load_keys()
    client = anthropic.Anthropic(base_url=base, auth_token=tok, max_retries=0, timeout=900.0)
    del tok
    print(f"[{time.strftime('%H:%M:%S')}] {a.run}: input {a.input}, {len(R)} abstracts, {len(todo)} to do, "
          f"workers {a.workers}, model {MODEL}", flush=True)
    st, t0 = Counter(), time.time()

    def job(r):
        if STATE["stop"]:
            return "skipped_after_hard_stop"
        try:
            return process(r, client, out, guide_text)
        except HardStop:
            return "skipped_after_hard_stop"
        except Exception as e:  # noqa: BLE001
            msg = str(e).replace(base, "<base>")[:200]
            print(f"  a={r['a']}: errored ({type(e).__name__}: {msg})", flush=True)
            return "errored"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, r) for r in todo]
        for k, f in enumerate(cf.as_completed(futs), start=1):
            st[f.result()] += 1
            if k % 25 == 0 or k == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {dict(st)} tokens in {TOK['input_tokens']} "
                      f"out {TOK['output_tokens']} cache_w {TOK['cache_creation_input_tokens']} "
                      f"cache_r {TOK['cache_read_input_tokens']}", flush=True)
    save_tokens(out)
    print(f"[{time.strftime('%H:%M:%S')}] {a.run} done: {dict(st)} in {time.time() - t0:.0f} s; reply model ids "
          f"{dict(MODELS)}", flush=True)
    if STATE["stop"]:
        print(f"HARD STOP: more than {MAX_CONSEC_FAIL} consecutive failed calls", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
