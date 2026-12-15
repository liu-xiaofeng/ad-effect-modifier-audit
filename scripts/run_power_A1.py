#!/usr/bin/env python3
"""ADDENDUM A1 power-stage re-run (provenance/addendum_A1_post_freeze.txt, A1.1 / A1.3; WP5, 2026-11-21).

  run_power_A1.py --roles C1,C2,E --claims <run> --name confirm_<x> [--variant ...]

Re-runs ONLY stage 4 (power) of the frozen run_confirm.py, with scripts/expected_power_A1.py (high-leverage chunks
evaluated by the executor) instead of scripts/expected_power.py. Everything else is the frozen code path: tables,
claim compilation and variant (run_confirm.load_tables / load_claims), the F-R2 discoveries and the e-BH depth read from
the original confirm/<name>/SEALED/families_verdicts.json (read to compute, never printed), the threshold grid, the
vascular no-ADNI jobs, seed, draws and n_verify. Output: confirm/<name>/SEALED_A1/power.jsonl and stage_log.json.
The original SEALED folder is never written.

Gate (confirmation roles): freeze_p4.verify on the frozen pipeline (run_confirm.gate), ADagent/shared/paths.py sha256,
and the sha256 of every A1 file equal to the value recorded in the addendum's "A1 implementation" section.
Self-check (A1.1): max |p_fast - p_executor| over the checked draws must be <= 1e-6, otherwise exit code 3 (STOP).
stdout carries structural fields only (counts, timing, self-check).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import run_confirm as rc  # noqa: E402  (frozen; imported, never modified)
import expected_power_A1 as ep1  # noqa: E402

ADDENDUM = MAIN / "provenance" / "addendum_A1_post_freeze.txt"
A1_FILES = ["main/scripts/expected_power_A1.py", "main/scripts/run_power_A1.py", "main/scripts/analyze_main_A1.py"]
PATHS_PY = MAIN.parents[1] / "shared" / "paths.py"
PATHS_SHA = "37e050568f872786235de63e81ab7bd04bdb02bdd2e27b7bdaf582e9c3a575a7"
SELF_CHECK_MAX = 1e-6
LOG = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def a1_hashes():
    """{repo-relative path: sha256} from the addendum section 'A1 implementation' (lines '<sha256>  <path>  NEW')."""
    txt = ADDENDUM.read_text()
    if "A1 implementation" not in txt:
        raise SystemExit("addendum has no 'A1 implementation' section: record the hashes before running")
    sec = txt[txt.index("A1 implementation"):]
    return {m.group(2): m.group(1) for m in re.finditer(r"([0-9a-f]{64})\s+(main/\S+)\s+NEW", sec)}


def a1_gate(roles, dev):
    mode = rc.gate(roles)                                   # confirmation roles: freeze_p4.verify on the frozen files
    if mode == "rehearsal":
        if not dev:
            raise SystemExit("role D only with --dev (smoke runs)")
        return mode, {}
    if dev:
        raise SystemExit("--dev is for role D only")
    got = sha(PATHS_PY)
    if got != PATHS_SHA:
        raise SystemExit(f"paths.py sha256 {got} != frozen {PATHS_SHA}")
    rec = a1_hashes()
    out = {}
    for f in A1_FILES:
        h = sha(MAIN.parent / f)
        if rec.get(f) != h:
            raise SystemExit(f"{f}: sha256 {h} not the value recorded in the A1 implementation section ({rec.get(f)})")
        out[f] = h
    return mode, out


def _power_one_A1(args):
    """run_confirm._power_one with expected_power_A1; adds the structural routing counts."""
    i, thresholds, draws, no_adni = args
    c = rc.CLAIMS[i]
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            excl = list(c["sources"]) + (["ADNI"] if no_adni else [])
            res = ep1.expected_power(c["rec"], rc.DF, exclude_cohorts=excl, fams=("R2",), n_draws=draws,
                                     thresholds=tuple(thresholds), size_sets=("rel",), seed=rc.SEED, n_verify=2)
        r2 = res.get("R2")
        route = dict(routed_chunks=res["routed_chunks"], routed_log_draws=res["routed_log_draws"],
                     chunks=(next(iter(r2.values()))["chunks"] if r2 else 0))
        if not r2 or res.get("me_std") is None:
            return dict(claim_id=c["claim_id"], ok=True, usable=False, no_adni=no_adni, me_std=res.get("me_std"),
                        sec=time.time() - t0, **route)
        P = {str(t): [r2[ep1.rlabel(r)]["p"][t] for r in ep1.R_GRID] for t in thresholds}
        Pp = {str(t): [r2[ep1.rlabel(r)]["p_primary"][t] for r in ep1.R_GRID] for t in thresholds}
        capped = sum(r2[ep1.rlabel(r)].get("capped_chunks", 0) for r in ep1.R_GRID)
        return dict(claim_id=c["claim_id"], ok=True, usable=True, no_adni=no_adni, me_std=res["me_std"], P=P, P_primary=Pp,
                    verify_max_dp=res["verify_max_dp"], capped=capped, sec=time.time() - t0, **route)
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, no_adni=no_adni, error=f"{type(e).__name__}: {str(e)[:200]}",
                    sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--name", required=True, help="confirm/<name>/ (inputs from SEALED/, outputs to SEALED_A1/)")
    ap.add_argument("--variant", default="primary", choices=["primary", "modelbased", "adjusted"])
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dev", help="role D smoke run: output folder (instead of SEALED_A1)")
    a = ap.parse_args()
    if a.draws < 1000 and not a.limit:
        raise SystemExit("D22a: P_i(r) needs >= 1,000 draws per r (use --limit for a smoke run)")
    roles = a.roles.split(",")
    mode, hashes = a1_gate(roles, a.dev)
    name = a.name[:-len("/SEALED")] if a.name.endswith("/SEALED") else a.name
    src = rc.MAIN / "confirm" / name / "SEALED"
    dst = Path(a.dev) if a.dev else rc.MAIN / "confirm" / name / "SEALED_A1"
    if not (src / "families_verdicts.json").exists():
        raise SystemExit(f"missing {src}/families_verdicts.json")
    if dst.resolve() == src.resolve():
        raise SystemExit("refusing to write into the original SEALED folder")
    if (dst / "power.jsonl").exists():
        raise SystemExit(f"{dst}/power.jsonl exists: SEALED_A1 is written once")
    dst.mkdir(parents=True, exist_ok=True)
    LOG.update(addendum="A1", name=name, roles=roles, mode=mode, claims=a.claims, variant=a.variant, draws=a.draws,
               workers=a.workers, a1_files_sha256=hashes, lev_route=ep1.LEV_ROUTE, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with rc.Stage("0_load"):
        rc.DF, counts = rc.load_tables(roles)
    with rc.Stage("1_compile"):
        rc.CLAIMS, integ = rc.load_claims(a.claims, a.variant, list(rc.DF.columns))
        if a.limit:
            rc.CLAIMS = rc.CLAIMS[:a.limit]
        LOG["compile"] = integ
    with rc.Stage("4_power_A1"):
        fam = json.load(open(src / "families_verdicts.json"))["families"]
        ids = {cid for cid in fam["F-R2"]["discovered"]}
        thr = sorted(set(rc.THR_GRID + [round(fam["F-R2"]["t_depth"], 6)] if fam["F-R2"]["t_depth"] else rc.THR_GRID))
        idx = [i for i, c in enumerate(rc.CLAIMS) if c["claim_id"] in ids]
        vasc = [i for i in idx if "vascular_metabolic" in (rc.CLAIMS[i]["x_code"], rc.CLAIMS[i]["y_code"])
                and "ADNI" not in rc.CLAIMS[i]["sources"]]
        jobs = [(i, thr, a.draws, False) for i in idx] + [(i, thr, a.draws, True) for i in vasc]
        with Pool(a.workers) as pool:
            pw = pool.map(_power_one_A1, jobs, chunksize=1)
        with open(dst / "power.jsonl", "w") as f:
            for r in pw:
                f.write(json.dumps(r, default=float) + "\n")
        ok = [r for r in pw if r["ok"]]
        vmax = float(max([r.get("verify_max_dp", 0) for r in ok] or [0]))
        LOG["power"] = dict(jobs=len(jobs), claims=len(idx), vascular_noADNI=len(vasc), exceptions=sum(not r["ok"] for r in pw),
                            not_usable=sum(1 for r in ok if not r["usable"]),
                            verify_max_dp=vmax, self_check_pass=bool(vmax <= SELF_CHECK_MAX),
                            capped_chunk_sizes=int(sum(r.get("capped", 0) for r in ok)),
                            routed_chunks=dict(
                                primary_jobs=int(sum(r.get("routed_chunks", 0) for r in ok if not r["no_adni"])),
                                noADNI_jobs=int(sum(r.get("routed_chunks", 0) for r in ok if r["no_adni"])),
                                chunks_primary_jobs=int(sum(r.get("chunks", 0) for r in ok if not r["no_adni"])),
                                jobs_with_routed_chunk=int(sum(1 for r in ok if r.get("routed_chunks", 0) > 0))),
                            routed_log_draws=int(sum(r.get("routed_log_draws", 0) for r in ok)),
                            thresholds=len(thr), draws=a.draws,
                            sec_per_job_median=float(np.median([r["sec"] for r in pw])) if pw else None)
    LOG["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    LOG["stages"] = rc.LOG.get("stages", {})                # timing / memory recorded by run_confirm.Stage
    json.dump(LOG, open(dst / "stage_log.json", "w"), indent=1, default=str)
    print(json.dumps(LOG, indent=1, default=str))
    if not LOG["power"]["self_check_pass"] or LOG["power"]["exceptions"]:
        print(f"STOP: self-check {vmax:.3g} (limit {SELF_CHECK_MAX:g}) / exceptions {LOG['power']['exceptions']}")
        sys.exit(3)


if __name__ == "__main__":
    main()
