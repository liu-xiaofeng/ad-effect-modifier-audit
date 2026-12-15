#!/usr/bin/env python3
"""P4 plan NF (provenance/posthoc_NF_frontier_models_20261211.txt): annotation with a frontier model through its
developer's official API, one abstract per request. Public PubMed abstracts only; no person-level data.

Protocol = scripts/annotate_local.py (the client of the local models), with the API in place of the local server:
  system  = guideline text + annotate_local.OUTPUT_NOTE          (Gemini: systemInstruction; OpenAI: instructions)
  user    = the abstract block exactly as rendered by build_corpus.py
  parse / validate / OUTPUT_NOTE imported from annotate_local.py (unchanged), so the format rules are identical; the
  errors are sent back ONCE with the same text and the retry is accepted as final; one result file per abstract
  (runs/<run>/a#####.json, fields as annotate_local plus resp_model and usage); restartable.
  A reply cut at the output limit is recorded with finish "length" (as vLLM reports it), so the gate script of plan NM
  (scripts/posthoc/nm_smoke_gate.py) applies unchanged.
Backends (fixed in plan NF):
  gemini  Google Vertex AI generateContent, global endpoint of the author's project (project id from the environment
          variable GOOGLE_CLOUD_PROJECT), API key GEMINI_API_KEY from the environment or from the key file named by
          the environment variable ADAGENT_KEY_FILE; model gemini-4-carbon; thinkingConfig.thinkingLevel (default HIGH);
          maxOutputTokens 32768 (thinking counts against it); no sampling parameters (model defaults).
  openai  official OpenAI Responses API (https://api.openai.com/v1/responses only; any other base URL is refused,
          because relays add hidden instructions); key OPENAI_API_KEY from the environment or the key file; model
          gpt-6.2-sol; reasoning.effort (default high); max_output_tokens 32768; store false; no sampling parameters.
Transport errors (429, 5xx, connection, timeout): exponential backoff, at most 5 tries per call; then the abstract is
marked errored (no result file, so it stays re-runnable) and logged in _errors.log. Hard stop after more than 20
consecutive failed calls. Running token totals in runs/<run>/_tokens.json. Keys are never printed or written.
Prints progress counts only.
usage: annotate_api_nf.py --backend gemini|openai --run NAME [--input corpus_S1P] [--level HIGH|high] [--workers 16]
                          [--limit N] [--only 1,2] [--guideline FILE] [--fixture FILE]"""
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

import httpx

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402  (parse, validate, OUTPUT_NOTE, INPUTS: identical rules)

MODELS = {"gemini": "gemini-4-carbon", "openai": "gpt-6.2-sol"}
LEVEL = {"gemini": "HIGH", "openai": "high"}
MAX_OUT = 32768
VERTEX = ("https://aiplatform.googleapis.com/v1/projects/" + os.environ.get("GOOGLE_CLOUD_PROJECT", "<project>")
          + "/locations/global/publishers/google/models/{model}:generateContent")  # project id: environment
OPENAI_URL = "https://api.openai.com/v1/responses"
KEYS = Path(os.environ.get("ADAGENT_KEY_FILE", "/path/to/keys.env"))  # key file (lines NAME=value)
TRIES, MAX_CONSEC_FAIL = 5, 20
RETRY_NOTE = ("Your reply does not follow the output format of the guideline:\n- {errs}\nReturn the corrected complete set "
              "of JSON lines for this abstract, in one ```json block. Use only the codes listed in the guideline.")  # = annotate_local
_LOCK = threading.Lock()
STATE = {"consec_fail": 0, "stop": False}
TOK = Counter()
RMODELS = Counter()


class HardStop(Exception):
    pass


class Transient(Exception):
    pass


def load_key(backend):
    var = "GEMINI_API_KEY" if backend == "gemini" else "OPENAI_API_KEY"
    if os.environ.get(var):
        return os.environ[var]
    if KEYS.exists():
        for line in open(KEYS):
            line = line.strip()
            if line.startswith(var + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"{var} not found (environment or {KEYS})")


class Backend:
    def __init__(self, name, level, key):
        self.name, self.level, self.model = name, level, MODELS[name]
        self.http = httpx.Client(timeout=httpx.Timeout(1800.0, connect=60.0))
        self._key = key

    def info(self):
        if self.name == "gemini":
            return {"route": "Vertex AI generateContent, global endpoint (API key; not stored)", "model": self.model,
                    "generationConfig": {"maxOutputTokens": MAX_OUT, "thinkingConfig": {"thinkingLevel": self.level}},
                    "sampling": "model defaults (no temperature / top_p sent)"}
        return {"route": OPENAI_URL + " (official; API key not stored)", "model": self.model,
                "reasoning": {"effort": self.level}, "max_output_tokens": MAX_OUT, "store": False,
                "sampling": "model defaults (no temperature / top_p sent)"}

    def request(self, system, turns):
        """turns: list of (role 'user'|'assistant', text). Returns (text, finish, usage, resp_model)."""
        if self.name == "gemini":
            body = {"systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user" if r == "user" else "model", "parts": [{"text": t}]} for r, t in turns],
                    "generationConfig": {"maxOutputTokens": MAX_OUT, "thinkingConfig": {"thinkingLevel": self.level}}}
            r = self.http.post(VERTEX.format(model=self.model), json=body,
                               headers={"x-goog-api-key": self._key, "Content-Type": "application/json"})
            if r.status_code == 429 or r.status_code >= 500:
                raise Transient(f"HTTP {r.status_code}")
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            d = r.json()
            cands = d.get("candidates") or []
            if not cands:
                return "", "blocked:" + str((d.get("promptFeedback") or {}).get("blockReason")), d.get("usageMetadata"), d.get("modelVersion")
            c = cands[0]
            text = "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts", []) if not p.get("thought"))
            fr = c.get("finishReason")
            finish = "length" if fr == "MAX_TOKENS" else ("stop" if fr == "STOP" else str(fr))
            return text, finish, d.get("usageMetadata"), d.get("modelVersion")
        inp = [{"role": r, "content": [{"type": "input_text" if r == "user" else "output_text", "text": t}]} for r, t in turns]
        body = {"model": self.model, "instructions": system, "input": inp, "reasoning": {"effort": self.level},
                "max_output_tokens": MAX_OUT, "store": False}
        r = self.http.post(OPENAI_URL, json=body, headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        if r.status_code == 429 or r.status_code >= 500:
            raise Transient(f"HTTP {r.status_code}")
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        d = r.json()
        text = "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message"
                       for c in o.get("content", []) if c.get("type") == "output_text")
        inc = (d.get("incomplete_details") or {}).get("reason")
        finish = "length" if inc == "max_output_tokens" else ("stop" if d.get("status") == "completed" else f"{d.get('status')}:{inc}")
        return text, finish, d.get("usage"), d.get("model")


def call(be, system, turns, outdir, a):
    last = None
    for k in range(TRIES):
        if STATE["stop"]:
            raise HardStop()
        try:
            res = be.request(system, turns)
            with _LOCK:
                STATE["consec_fail"] = 0
            return res
        except (Transient, httpx.TransportError) as e:
            last = f"{type(e).__name__} {str(e)[:120]}"
        with _LOCK:
            STATE["consec_fail"] += 1
            if STATE["consec_fail"] > MAX_CONSEC_FAIL:
                STATE["stop"] = True
            with open(outdir / "_errors.log", "a") as f:
                f.write(json.dumps({"a": a, "try": k + 1, "error": last, "time": time.strftime("%H:%M:%S")}) + "\n")
        time.sleep(min(120, 5 * 2 ** k) + random.uniform(0, 3))
    raise RuntimeError(f"call failed after retries: {last}")


def count_usage(u, rmodel):
    u = u or {}
    with _LOCK:
        TOK["calls"] += 1
        for f in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "cachedContentTokenCount",
                  "input_tokens", "output_tokens"):
            if isinstance(u.get(f), int):
                TOK[f] += u[f]
        det = u.get("output_tokens_details") or {}
        if isinstance(det.get("reasoning_tokens"), int):
            TOK["reasoning_tokens"] += det["reasoning_tokens"]
        cd = u.get("input_tokens_details") or {}
        if isinstance(cd.get("cached_tokens"), int):
            TOK["cached_tokens"] += cd["cached_tokens"]
        RMODELS[str(rmodel)] += 1


def save_tokens(outdir):
    with _LOCK:
        d = dict(TOK)
        d["reply_model_ids"] = dict(RMODELS)
        d["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = outdir / "_tokens.json.tmp"
        json.dump(d, open(tmp, "w"), indent=1)
        tmp.replace(outdir / "_tokens.json")


def process(rec, be, outdir, system):
    turns = [("user", rec["block"])]
    out = {"a": rec["a"], "pmid": rec["pmid"], "model": be.model, "attempts": []}
    for attempt in range(2):
        text, finish, u, rmodel = call(be, system, turns, outdir, rec["a"])
        objs = al.parse(text)
        errs = al.validate(rec, objs)
        if finish == "length":
            errs = ["the reply was cut off (too long); give only the JSON lines"] + errs
        out["attempts"].append({"reply": text, "reasoning": "", "lines": objs, "errors": errs, "finish": finish,
                                "resp_model": rmodel, "usage": u})
        count_usage(u, rmodel)
        save_tokens(outdir)
        if not errs:
            break
        if attempt == 0:
            turns += [("assistant", text), ("user", RETRY_NOTE.format(errs="\n- ".join(errs)))]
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
    ap.add_argument("--backend", choices=list(MODELS), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--input", choices=list(al.INPUTS), default="corpus_S1P")
    ap.add_argument("--fixture", default="", help="a JSONL file of test abstracts (code test only; not a study input)")
    ap.add_argument("--level", default="")
    ap.add_argument("--guideline", default=str(MAIN / "lit/GUIDELINE_P4_v1.1.md"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    level = a.level or LEVEL[a.backend]
    guide = Path(a.guideline)
    system = guide.read_text() + al.OUTPUT_NOTE
    src = Path(a.fixture) if a.fixture else al.INPUTS[a.input]
    R = [json.loads(l) for l in open(src)]
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        R = [r for r in R if r["a"] in keep]
    out = MAIN / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    key = load_key(a.backend)
    be = Backend(a.backend, level, key)
    del key
    meta = out / "_run_meta.json"
    info = {"input": "fixture:" + src.name if a.fixture else a.input, "input_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "guideline": guide.name, "guideline_sha256": hashlib.sha256(guide.read_bytes()).hexdigest(),
            "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "annotate_local_sha256": hashlib.sha256((MAIN / "scripts/annotate_local.py").read_bytes()).hexdigest(),
            "backend": a.backend, "model": be.model, "level": level, "max_output_tokens": MAX_OUT,
            "system_prompt": "guideline + annotate_local.OUTPUT_NOTE", **{"api": be.info()}}
    if meta.exists():
        old = json.load(open(meta))
        diff = [k for k in info if old.get(k) != info[k]]
        if diff:
            raise SystemExit(f"run {a.run} was started with different {diff}; use a new run name")
    else:
        json.dump(info, open(meta, "w"), indent=1)
    if (out / "_tokens.json").exists():
        old = json.load(open(out / "_tokens.json"))
        RMODELS.update(old.pop("reply_model_ids", {}))
        old.pop("updated", None)
        TOK.update({k: v for k, v in old.items() if isinstance(v, int)})
    todo = [r for r in R if not (out / f"a{r['a']:05d}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"[{time.strftime('%H:%M:%S')}] {a.run}: {info['input']}, {len(R)} abstracts, {len(todo)} to do, workers "
          f"{a.workers}, {a.backend} {be.model} level {level}", flush=True)
    st, t0 = Counter(), time.time()

    def job(r):
        if STATE["stop"]:
            return "skipped_after_hard_stop"
        try:
            return process(r, be, out, system)
        except HardStop:
            return "skipped_after_hard_stop"
        except Exception as e:  # noqa: BLE001
            print(f"  a={r['a']}: errored ({type(e).__name__}: {str(e)[:200]})", flush=True)
            return "errored"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, r) for r in todo]
        for k, f in enumerate(cf.as_completed(futs), start=1):
            st[f.result()] += 1
            if k % 25 == 0 or k == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {dict(st)} calls {TOK['calls']}", flush=True)
    save_tokens(out)
    print(f"[{time.strftime('%H:%M:%S')}] {a.run} done: {dict(st)} in {time.time() - t0:.0f} s; reply model ids "
          f"{dict(RMODELS)}", flush=True)
    if STATE["stop"]:
        print(f"HARD STOP: more than {MAX_CONSEC_FAIL} consecutive failed calls", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
