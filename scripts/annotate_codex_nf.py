#!/usr/bin/env python3
"""P4 plan NF, amendment NF-A2 (provenance/posthoc_NF_frontier_models_20261211_AMENDMENTS.txt): GPT 6 as an annotator
through the author's Codex command-line client (signed in with the author's ChatGPT account; no OpenAI API key exists),
one fresh Codex session per abstract. Public PubMed abstracts only; no person-level data.

Protocol = scripts/annotate_api_nf.py with Codex in place of the HTTP API:
  instructions = guideline text + annotate_local.OUTPUT_NOTE, written once to runs/<run>/_instructions.md and given to
                 Codex as model_instructions_file, which REPLACES Codex's own built-in agent instructions (checked in
                 every session record: the session's base instructions must hash to the same sha256)
  user         = the abstract block exactly as rendered by build_corpus.py (stdin)
  parse / validate / RETRY text / record layout / token counting imported from annotate_api_nf.py and annotate_local.py
  (unchanged); a reply with format errors gets ONE retry turn (the same text), sent by resuming the same session, and
  the retry is final. One result file per abstract (runs/<run>/a#####.json), restartable.
Codex settings (fixed in NF-A2): codex exec, user config.toml ignored, model gpt-6.2-sol, model_reasoning_effort high,
read-only sandbox, approval_policy never, no web search, no AGENTS.md, environment / permission / app / collaboration
context off, and the optional tools below disabled. What Codex cannot switch off (a short tool list, a list of its four
system skills and a multi-agent role note, about 3,100 characters) is present in every session and recorded as a
difference from the API route. Any non-message item in a session (command, file change, web search, tool call) is
listed per attempt in the result file (field codex.tool_items); nothing is excluded for it.
Codex exposes no output-token cap: finish = "stop" when the turn completed, otherwise the call failed and is retried.
Transport / service failures: the backoff of annotate_api_nf.call (5 tries per call, hard stop after more than 20
consecutive failures). A ChatGPT usage-limit message stops the run at once; re-run later to continue.
Token counts: for a resumed session Codex reports the session's running totals, so _tokens.json counts the first turn
of a retried abstract twice (cost bookkeeping only; nothing is analysed from it).
Repair turns (plan NF consistency pass): --repair-requests FILE (written by nf_repair.py --export) resumes each
abstract's own session with the REPAIR text and writes the replies for nf_repair.py --import.
Prints progress counts only.
usage: annotate_codex_nf.py --run NAME [--level high|medium] [--workers 8] [--limit N] [--only 1,2] [--fixture FILE]
       annotate_codex_nf.py --run NAME --repair-requests FILE --repair-out FILE [--workers 8]"""
import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402  (parse, validate, OUTPUT_NOTE, INPUTS: identical rules)
import annotate_api_nf as NF  # noqa: E402  (call/backoff, RETRY_NOTE, token counting: identical)

MODEL = "gpt-6.2-sol"
# the Codex CLI: CODEX_BIN, else the copy that ships with the editor's Codex extension in CODEX_EXTENSIONS_DIR (the
# editor's extensions folder)
EXT = Path(os.environ.get("CODEX_EXTENSIONS_DIR", "/path/to/extensions"))
CODEX = os.environ.get("CODEX_BIN") or str(EXT / "openai.chatgpt-26.51209.21055-linux-x64"
                                           "/bin/linux-x86_64/codex")
if not Path(CODEX).exists():  # the extension updated itself: newest installed copy (its version is logged in _run_meta)
    _c = sorted(glob.glob(str(EXT / "openai.chatgpt-*/bin/linux-x86_64/codex")),
                key=os.path.getmtime)
    CODEX = _c[-1] if _c else CODEX
DISABLE = ["apps", "browser_use", "browser_use_external", "computer_use", "goals", "image_generation", "multi_agent",
           "plugins", "remote_plugin", "hooks", "view_image", "sleep_tool", "tool_suggest", "shell_tool", "unified_exec",
           "in_app_browser", "fast_mode", "ultrafast_mode"]
CONFIG = ["approval_policy=never", "sandbox_mode=read-only", "include_permissions_instructions=false",
          "include_environment_context=false", "include_apps_instructions=false",
          "include_collaboration_mode_instructions=false", "project_doc_max_bytes=0", "web_search=disabled"]
SESSIONS = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "sessions"  # Codex default ~/.codex
CALL_TIMEOUT = 3600
USAGE_LIMIT = ("usage limit", "upgrade to pro", "purchase more credits")


def codex_version():
    return subprocess.run([CODEX, "--version"], capture_output=True, text=True, timeout=60).stdout.strip()


class CodexSession:
    """One abstract = one Codex session. request() has the annotate_api_nf.Backend signature so NF.call applies."""

    def __init__(self, level, instr_file, instr_sha, cwd, thread=None):
        self.level, self.instr_file, self.instr_sha = level, Path(instr_file).resolve(), instr_sha
        self.cwd = Path(cwd).resolve()
        self.thread = thread
        self.model = MODEL
        self.last = {}

    def _args(self):
        common = ["--ignore-user-config", "--skip-git-repo-check", "--json", "-m", MODEL]
        for f in DISABLE:
            common += ["--disable", f]
        for c in CONFIG + [f"model_reasoning_effort={self.level}", f"model_instructions_file={self.instr_file}"]:
            common += ["-c", c]
        if self.thread is None:
            return [CODEX, "exec", *common, "-C", str(self.cwd), "-"]
        return [CODEX, "exec", "resume", *common, self.thread, "-"]

    def request(self, system, turns):
        prompt = turns[-1][1]
        new = self.thread is None
        if new:
            assert len(turns) == 1, "a new session must start with the abstract"
        try:
            p = subprocess.run(self._args(), input=prompt, capture_output=True, text=True, timeout=CALL_TIMEOUT,
                               cwd=str(self.cwd))
        except subprocess.TimeoutExpired:
            raise NF.Transient(f"codex timed out after {CALL_TIMEOUT} s")
        text, usage, done, err, tools, thread = None, None, False, "", [], None
        for line in p.stdout.splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            t = e.get("type")
            if t == "thread.started":
                thread = e.get("thread_id")
            elif t == "item.completed":
                it = e.get("item") or {}
                if it.get("type") == "agent_message":
                    text = it.get("text") or ""
                elif it.get("type") not in ("reasoning",):
                    tools.append(it.get("type"))
            elif t == "turn.completed":
                done, usage = True, e.get("usage") or {}
            elif t in ("turn.failed", "error"):
                err += " " + json.dumps(e.get("error") or e.get("message") or e)[:400]
        if thread and new:
            self.thread = thread
        if not done or text is None:
            if new:
                self.thread = None  # a failed first turn is retried in a fresh session
            msg = (err + " " + p.stderr[-400:]).strip()
            if any(k in msg.lower() for k in USAGE_LIMIT):
                with NF._LOCK:
                    NF.STATE["stop"] = True
                print(f"  ChatGPT usage limit reached: {msg[:200]}", flush=True)
                raise NF.HardStop()
            raise NF.Transient(f"codex exit {p.returncode}: {msg[:200]}")
        rec = self.session_record()
        u = {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
             "input_tokens_details": {"cached_tokens": usage.get("cached_input_tokens")},
             "output_tokens_details": {"reasoning_tokens": usage.get("reasoning_output_tokens")}}
        self.last = {"thread": self.thread, "tool_items": tools, **rec}
        return text, "stop", u, rec.get("model")

    def session_record(self):
        """Model, effort and instruction hash as written in Codex's own session file (read-only)."""
        hits = glob.glob(str(SESSIONS / "*" / "*" / "*" / f"rollout-*-{self.thread}.jsonl"))
        out = {"model": None, "effort": None, "instructions_sha_ok": None, "session_file_found": bool(hits)}
        if not hits:
            return out
        for line in open(hits[0]):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            p = d.get("payload") or {}
            if d.get("type") == "session_meta":
                bi = p.get("base_instructions")
                txt = bi.get("text") if isinstance(bi, dict) else bi
                out["instructions_sha_ok"] = hashlib.sha256((txt or "").encode()).hexdigest() == self.instr_sha
                out["cli_version"] = p.get("cli_version")
            elif d.get("type") == "turn_context":
                out["model"], out["effort"] = p.get("model"), p.get("effort")
        return out


def process(rec, level, outdir, system, instr_file, instr_sha, cwd):
    """= annotate_api_nf.process, with one Codex session per abstract and the session facts kept per attempt."""
    be = CodexSession(level, instr_file, instr_sha, cwd)
    turns = [("user", rec["block"])]
    out = {"a": rec["a"], "pmid": rec["pmid"], "model": MODEL, "attempts": []}
    for attempt in range(2):
        text, finish, u, rmodel = NF.call(be, system, turns, outdir, rec["a"])
        objs = al.parse(text)
        errs = al.validate(rec, objs)
        out["attempts"].append({"reply": text, "reasoning": "", "lines": objs, "errors": errs, "finish": finish,
                                "resp_model": rmodel, "usage": u, "codex": dict(be.last)})
        NF.count_usage(u, rmodel)
        NF.save_tokens(outdir)
        if not errs:
            break
        if attempt == 0:
            turns += [("assistant", text), ("user", NF.RETRY_NOTE.format(errs="\n- ".join(errs)))]
    fin = out["attempts"][-1]
    out["final"] = {"lines": fin["lines"], "errors": fin["errors"], "valid": not fin["errors"],
                    "retried": len(out["attempts"]) > 1}
    if len(out["attempts"]) > 1:
        with NF._LOCK, open(outdir / "_repairs.log", "a") as f:
            f.write(json.dumps({"a": rec["a"], "first_errors": out["attempts"][0]["errors"],
                                "after_retry": fin["errors"], "valid_after_retry": not fin["errors"]}) + "\n")
    tmp = outdir / f"a{rec['a']:05d}.json.tmp"
    json.dump(out, open(tmp, "w"), indent=1, ensure_ascii=False)
    tmp.replace(outdir / f"a{rec['a']:05d}.json")
    return ("ok" if not out["final"]["retried"] else "ok_after_retry") if out["final"]["valid"] else "invalid"


def run_pool(items, fn, workers, label):
    st, t0 = Counter(), time.time()

    def job(x):
        if NF.STATE["stop"]:
            return "skipped_after_hard_stop"
        try:
            return fn(x)
        except NF.HardStop:
            return "skipped_after_hard_stop"
        except Exception as e:  # noqa: BLE001
            print(f"  a={x['a']}: errored ({type(e).__name__}: {str(e)[:200]})", flush=True)
            return "errored"

    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(job, x) for x in items]
        for k, f in enumerate(cf.as_completed(futs), start=1):
            st[f.result()] += 1
            if k % 25 == 0 or k == len(items):
                print(f"[{time.strftime('%H:%M:%S')}] {label} {k}/{len(items)} {dict(st)} calls {NF.TOK['calls']}",
                      flush=True)
    return st, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--input", choices=list(al.INPUTS), default="corpus_S1P")
    ap.add_argument("--fixture", default="", help="a JSONL file of test abstracts (code test only; not a study input)")
    ap.add_argument("--level", default="high", choices=["high", "medium"])
    ap.add_argument("--guideline", default=str(MAIN / "lit/GUIDELINE_P4_v1.1.md"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--repair-requests", default="")
    ap.add_argument("--repair-out", default="")
    a = ap.parse_args()
    out = MAIN / "runs" / a.run
    if a.repair_requests:
        return repair(a, out)
    guide = Path(a.guideline)
    system = guide.read_text() + al.OUTPUT_NOTE
    src = Path(a.fixture) if a.fixture else al.INPUTS[a.input]
    R = [json.loads(l) for l in open(src)]
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        R = [r for r in R if r["a"] in keep]
    out.mkdir(parents=True, exist_ok=True)
    cwd = out / "_cwd"
    cwd.mkdir(exist_ok=True)
    instr = out / "_instructions.md"
    if not instr.exists():
        instr.write_text(system)
    instr_sha = hashlib.sha256(system.encode()).hexdigest()
    assert hashlib.sha256(instr.read_text().encode()).hexdigest() == instr_sha, "_instructions.md differs from the guideline"
    ver = codex_version()
    meta = out / "_run_meta.json"
    info = {"input": "fixture:" + src.name if a.fixture else a.input, "input_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "guideline": guide.name, "guideline_sha256": hashlib.sha256(guide.read_bytes()).hexdigest(),
            "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "annotate_api_nf_sha256": hashlib.sha256((MAIN / "scripts/annotate_api_nf.py").read_bytes()).hexdigest(),
            "annotate_local_sha256": hashlib.sha256((MAIN / "scripts/annotate_local.py").read_bytes()).hexdigest(),
            "backend": "codex", "model": MODEL, "level": a.level, "max_output_tokens": None,
            "system_prompt": "guideline + annotate_local.OUTPUT_NOTE (Codex model_instructions_file)",
            "instructions_sha256": instr_sha,
            "api": {"route": "Codex CLI 'codex exec', ChatGPT sign-in of the author (no API key)", "model": MODEL,
                    "model_reasoning_effort": a.level, "disabled_features": DISABLE, "config": CONFIG,
                    "user_config": "ignored", "sampling": "model defaults", "output_cap": "none exposed by Codex"}}
    if meta.exists():
        old = json.load(open(meta))
        diff = [k for k in info if old.get(k) != info[k]]
        if diff:
            raise SystemExit(f"run {a.run} was started with different {diff}; use a new run name")
        vers = old.get("codex_versions", [])
    else:
        vers = []
    if ver not in vers:
        vers.append(ver)
    info["codex_versions"] = vers
    tmp = out / "_run_meta.json.tmp"
    json.dump(info, open(tmp, "w"), indent=1)
    tmp.replace(meta)
    if (out / "_tokens.json").exists():
        old = json.load(open(out / "_tokens.json"))
        NF.RMODELS.update(old.pop("reply_model_ids", {}))
        old.pop("updated", None)
        NF.TOK.update({k: v for k, v in old.items() if isinstance(v, int)})
    todo = [r for r in R if not (out / f"a{r['a']:05d}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"[{time.strftime('%H:%M:%S')}] {a.run}: {info['input']}, {len(R)} abstracts, {len(todo)} to do, workers "
          f"{a.workers}, codex {ver}, {MODEL} effort {a.level}", flush=True)
    st, dt = run_pool(todo, lambda r: process(r, a.level, out, system, instr, instr_sha, cwd), a.workers, a.run)
    NF.save_tokens(out)
    print(f"[{time.strftime('%H:%M:%S')}] {a.run} done: {dict(st)} in {dt:.0f} s; reply model ids {dict(NF.RMODELS)}",
          flush=True)
    if NF.STATE["stop"]:
        print("STOPPED (usage limit or more than 20 consecutive failed calls); re-run the same command later", flush=True)
        sys.exit(3)


def repair(a, out):
    """Send the repair turns of nf_repair.py --export by resuming each abstract's own Codex session."""
    meta = json.load(open(out / "_run_meta.json"))
    assert meta["backend"] == "codex"
    guide = MAIN / "lit" / meta["guideline"]
    assert hashlib.sha256(guide.read_bytes()).hexdigest() == meta["guideline_sha256"], "guideline changed since the run"
    system = guide.read_text() + al.OUTPUT_NOTE
    instr, cwd = out / "_instructions.md", out / "_cwd"
    instr_sha = meta["instructions_sha256"]
    assert hashlib.sha256(instr.read_text().encode()).hexdigest() == instr_sha
    corpus = {json.loads(x)["a"]: json.loads(x) for x in open(al.INPUTS[meta["input"]])}
    reqs = [json.loads(l) for l in open(a.repair_requests)]
    done = {json.loads(l)["a"] for l in open(a.repair_out)} if Path(a.repair_out).exists() else set()
    todo = [r for r in reqs if r["a"] not in done]
    lock = threading.Lock()

    def one(r):
        d = json.load(open(out / f"a{r['a']:05d}.json"))
        last = d["attempts"][-1]
        assert r["turns"][0][1] == corpus[r["a"]]["block"] and r["turns"][1][1] == last["reply"], \
            "repair request does not continue this abstract's final reply"
        be = CodexSession(meta["level"], instr, instr_sha, cwd, thread=last["codex"]["thread"])
        text, finish, u, rmodel = NF.call(be, system, [("user", r["turns"][-1][1])], out, r["a"])
        with lock, open(a.repair_out, "a") as f:
            f.write(json.dumps({"a": r["a"], "reply": text, "finish": finish, "usage": u, "resp_model": rmodel,
                                "codex": dict(be.last)}, ensure_ascii=False) + "\n")
        return "replied"

    st, dt = run_pool(todo, one, a.workers, "repair")
    print(f"requests {len(reqs)}; already replied {len(done)}; now {dict(st)} in {dt:.0f} s; re-run to retry errored "
          f"requests", flush=True)
    if NF.STATE["stop"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
