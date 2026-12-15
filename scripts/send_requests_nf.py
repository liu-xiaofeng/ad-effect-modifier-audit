#!/usr/bin/env python3
"""P4 plan NF: send prepared repair requests (scripts/nf_repair.py --export) with the run's own backend and settings
(scripts/annotate_api_nf.py) and write the replies for nf_repair.py --import. Used where the run itself was made
(OpenAI through the author's official key, executed by Codex). One call per request, no retries beyond the client's
transport backoff; nothing is judged here. Prints counts only.
usage: send_requests_nf.py --run RUN --requests FILE --out FILE [--workers 8]"""
import argparse
import concurrent.futures as cf
import json
import sys
import threading
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
import annotate_local as al  # noqa: E402
import annotate_api_nf as NF  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    meta = json.load(open(MAIN / "runs" / a.run / "_run_meta.json"))
    guide = MAIN / "lit" / meta["guideline"]
    import hashlib
    assert hashlib.sha256(guide.read_bytes()).hexdigest() == meta["guideline_sha256"], "guideline changed since the run"
    system = guide.read_text() + al.OUTPUT_NOTE
    key = NF.load_key(meta["backend"])
    be = NF.Backend(meta["backend"], meta["level"], key)
    del key
    assert be.model == meta["model"]
    reqs = [json.loads(l) for l in open(a.requests)]
    done = {json.loads(l)["a"] for l in open(a.out)} if Path(a.out).exists() else set()
    todo = [r for r in reqs if r["a"] not in done]
    logdir = MAIN / "runs" / a.run
    lock, st = threading.Lock(), Counter()

    def job(r):
        try:
            text, finish, u, rmodel = NF.call(be, system, [tuple(t) for t in r["turns"]], logdir, r["a"])
        except Exception as e:  # noqa: BLE001
            print(f"  a={r['a']}: errored ({type(e).__name__})", flush=True)
            return "errored"
        with lock, open(a.out, "a") as f:
            f.write(json.dumps({"a": r["a"], "reply": text, "finish": finish, "usage": u, "resp_model": rmodel},
                               ensure_ascii=False) + "\n")
        return "replied"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for s in ex.map(job, todo):
            st[s] += 1
    print(f"requests {len(reqs)}; already replied {len(done)}; now {dict(st)}; re-run to retry errored requests")


if __name__ == "__main__":
    main()
