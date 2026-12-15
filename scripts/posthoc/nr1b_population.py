"""Plan NR, part NR-1b (provenance/posthoc_NR_nature_review_20261207.txt): claim-to-test fidelity with the population of
the claim respected. POST HOC (planned after unsealing); reported whatever it shows.

  map      Applies the frozen population map (results/posthoc/NR_1b_map/population_map.tsv: ordered text patterns, one
           restriction code each, first match wins; no match = ALL, listed) to the free-text population
           (annotation.population) of the paired claims (F-R2 and F-ME of the sealed main analysis) of both annotations
           -> results/posthoc/NR_1b_map/population_codes_check.csv (annotation, claim_id, population text, proposed code,
           rule matched; checked_code is left blank for the two annotators, who check the codes from the text alone).
           With --dev-name / --dev-claims / --dev-out: proposed codes for a development rehearsal (D test).
  run      Every paired claim whose code is not NONE is evaluated by the frozen engine (p4_core.evaluate) on the rows
           its code keeps, the same rows for the R2 and the ME readings; chunk labels are row-wise, so the restriction
           applies to every chunk, and chunks that fall below the engine's size rules drop out and are counted. e-BH
           (q 0.10) is re-run within F-R2 and within F-ME of the restricted set. P_i(r) is re-simulated on the restricted
           rows (nr_power: grid 0, 0.05, ..., 0.5, 0.75, 1, 1.5; 1,000 draws per claim and r; seed 20261207) at the
           restricted e-BH depth. Confirmation roles only with --codes = the annotators' checked codes; the sha256 of the
           codes, of the map and of the scripts must be in provenance/posthoc_NR_record_20261207_NR1b.txt.
  analyze  Claims testable under restriction (and why not), replicated / detected, paired difference (cluster bootstrap
           over papers, 2,000, seed 20261121), r* with its CI, by restriction code and by modifier family; the plan's
           reading.
Aggregates only (claim-level results stay in the output files; nothing participant-level is written or printed).
usage: nr1b_population.py map
       nr1b_population.py map --dev-name rehearsal_D_q38_r2 --dev-claims full_q38_v1.1_r2 --dev-out NR_1b_dev/codes_dev.csv
       nr1b_population.py run --roles D --claims full_q38_v1.1_r2 --name rehearsal_D_q38_r2 --ann q38 --codes <csv> --tag dev
       nr1b_population.py analyze --name rehearsal_D_q38_r2 --tag dev [--main-hi 0.37]
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nr_power as N  # noqa: E402

rc, pc, AM = N.rc, N.pc, N.AM
MAPDIR = N.OUT / "NR_1b_map"
MAP = MAPDIR / "population_map.tsv"


# ================================================================================================ map
def paired_claims(name):
    """paired claims of a sealed run: in F-R2 and in F-ME (the claims of the paired contrast)."""
    _, fam = N.sealed(name)
    return [c for c in fam["F-R2"]["discovered"] if c in fam["F-ME"]["discovered"]]


def claim_texts(claims):
    out = {}
    for line in open(N.MAIN / "claims" / claims / "claims.jsonl", encoding="utf-8"):
        c = json.loads(line)
        out[c["claim_id"]] = (c["annotation"].get("population") or "").strip()
    return out


def code_rows(tag, name, claims, rules):
    txt = claim_texts(claims)
    rows = []
    for cid in paired_claims(name):
        code, rid = N.map_population(txt[cid], rules)
        rows.append(dict(annotation=tag, claim_id=cid, population_text=txt[cid], proposed_code=code, rule_matched=rid,
                         checked_code=""))
    return rows


def cmd_map(a):
    rules = N.load_population_map(MAP)
    fields = ["annotation", "claim_id", "population_text", "proposed_code", "rule_matched", "checked_code"]
    if a.dev_name:
        out = N.OUT / a.dev_out
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = code_rows(a.dev_ann, a.dev_name, a.dev_claims, rules)
    else:
        out = MAPDIR / "population_codes_check.csv"
        N.once(out)
        rows = [r for tag, (name, claims) in N.ANN.items() for r in code_rows(tag, name, claims, rules)]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summ = {tag: dict(Counter(r["proposed_code"] for r in rows if r["annotation"] == tag))
            for tag in sorted({r["annotation"] for r in rows})}
    unmatched = sum(1 for r in rows if r["rule_matched"].startswith("none"))
    print(json.dumps(dict(out=N.relpath(out), rows=len(rows), rules=len(rules), codes=summ, unmatched_default_ALL=unmatched,
                          map_sha256=N.sha(MAP)), indent=1))


def read_codes(path, ann):
    """{claim_id: code} of one annotation; the column checked_code when filled, otherwise code / proposed_code."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("annotation", ann) != ann:
                continue
            code = (r.get("checked_code") or r.get("code") or r.get("proposed_code") or "").strip()
            if not N.CODE_RX.match(code):
                raise SystemExit(f"codes: invalid code {code!r} for {r['claim_id']}")
            out[r["claim_id"]] = code
    return out


# ================================================================================================ run
def _test_one(i):
    """restricted evaluation of one claim (R2 and ME), eligible chunks without / with the restriction (every option)
    and the engine's reason for each chunk lost."""
    c = rc.CLAIMS[i]
    t0 = time.time()
    try:
        m = N.ROWS[c["claim_id"]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            evo = pc.evaluate(c["rec"], rc.DF[m], exclude_cohorts=c["sources"], families=("R2", "ME"))
            keep = pd.Series(m, index=rc.DF.index)
            d_all = rc.DF[~rc.DF["cohort"].isin(set(c["sources"]))]
            elig, why = {"R2": [0, 0], "ME": [0, 0]}, Counter()
            for fam in ("R2", "ME"):
                for sp in c["rec"]["readings"].get(fam, []):
                    for ch, g in d_all.groupby(pc.chunk(sp, d_all)):
                        if not pc.sample(sp, g)["eligible"]:
                            continue
                        elig[fam][0] += 1
                        gr = g[keep.loc[g.index].to_numpy()]
                        s = pc.sample(sp, gr) if len(gr) else dict(eligible=False, why=f"n<{pc.N_MIN}")
                        if s["eligible"]:
                            elig[fam][1] += 1
                        else:
                            why[f"{fam}: {s['why']}"] += 1
        sl = rc._slim(evo)
        return dict(claim_id=c["claim_id"], ok=True, family=c["family"], paper_id=c["paper_id"], ev=sl,
                    e_R2=sl.get("R2", {}).get("e"), e_ME=sl.get("ME", {}).get("e"), chunks=elig, dropped_why=dict(why),
                    sec=time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(e).__name__}: {str(e)[:200]}", sec=time.time() - t0)


def cmd_run(a):
    roles = a.roles.split(",")
    codes_path = Path(a.codes).resolve()
    mode, hashes = N.gate(roles, "NR1b", [Path(__file__), Path(N.__file__), MAP, codes_path])
    if mode != "rehearsal" and a.limit:
        raise SystemExit("--limit is for development runs only")
    od = N.out_dir("1b", a.tag, mode)
    N.once(od / "restricted_tests.jsonl")
    t0 = time.time()
    integ = N.setup(roles, a.claims)
    pair = paired_claims(a.name)
    codes = read_codes(codes_path, a.ann)
    missing = [c for c in pair if c not in codes]
    if missing:
        raise SystemExit(f"{len(missing)} paired claims have no code")
    pos = {c["claim_id"]: i for i, c in enumerate(rc.CLAIMS)}
    tested = [cid for cid in pair if codes[cid] != "NONE"]
    if a.limit:
        tested = tested[:a.limit]
    masks = {k: N.restriction_mask(rc.DF, k) for k in sorted({codes[c] for c in tested})}
    rows = {cid: masks[codes[cid]] for cid in tested}
    N.ROWS.clear()
    N.ROWS.update(rows)                                   # set before the workers fork
    with Pool(a.workers) as pool:
        tests = pool.map(_test_one, [pos[c] for c in tested], chunksize=1)
    for t in tests:
        t["code"] = codes[t["claim_id"]]
    N.write_jsonl(od / "restricted_tests.jsonl", tests)
    ok = [t for t in tests if t["ok"]]
    fR2 = N.ebh_family({t["claim_id"]: t["e_R2"] for t in ok})
    fME = N.ebh_family({t["claim_id"]: t["e_ME"] for t in ok})
    json.dump({"F-R2": fR2, "F-ME": fME}, open(od / "families_restricted.json", "w"), default=float)
    thr = N.thresholds_for(fR2["t_depth"])
    idx = [pos[c] for c in fR2["discovered"]]
    pw = N.run_power(idx, dict(grid=N.NR_GRID, draws=a.draws, seed=N.NR_SEED, thr=thr, yardstick="marginal",
                               perm="chunk"), a.workers, rows=rows)
    N.write_jsonl(od / "power_restricted.jsonl", pw)
    log = dict(part="NR-1b", mode=mode, roles=roles, claims=a.claims, name=a.name, ann=a.ann, tag=a.tag,
               codes_file=N.relpath(codes_path), codes_sha256=N.sha(codes_path), map_sha256=N.sha(MAP), files_sha256=hashes,
               compile=integ, paired=len(pair), coded=dict(Counter(codes[c] for c in pair)), tested=len(tested),
               test_exceptions=sum(not t["ok"] for t in tests), restricted_R2=dict(m=fR2["m"], R=fR2["discoveries"]),
               restricted_ME=dict(m=fME["m"], R=fME["discoveries"]),
               rows_kept={k: int(v.sum()) for k, v in masks.items()},
               power=N.power_log(pw, grid=list(N.NR_GRID), draws=a.draws, seed=N.NR_SEED, thresholds=len(thr)),
               wall_s=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(log, open(od / "run_log.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in log.items() if k not in ("rows_kept",)}, indent=1, default=str))


# ================================================================================================ analyze
def cmd_analyze(a):
    od = N.OUT / f"NR_1b_{a.tag}"
    once_txt = od / "nr1b.txt"
    if not a.tag.startswith("dev"):
        N.once(once_txt)
    res, fam = N.sealed(a.name)
    paper_of = {cid: r["paper_id"] for cid, r in res.items()}
    family_of = {cid: r["family"] for cid, r in res.items()}
    pair = paired_claims(a.name)
    tests = {t["claim_id"]: t for t in N.read_jsonl(od / "restricted_tests.jsonl")}
    log = json.load(open(od / "run_log.json"))
    fr = json.load(open(od / "families_restricted.json"))
    fR2, fME = fr["F-R2"], fr["F-ME"]
    pw = {r["claim_id"]: r for r in N.read_jsonl(od / "power_restricted.jsonl")}
    codes = {cid: t["code"] for cid, t in tests.items()}
    coded = log["coded"]
    L = [f"NR-1b (POST HOC; plan NR, provenance/posthoc_NR_nature_review_20261207.txt). Run {a.name}; annotation {log['ann']}; "
         f"mode {log['mode']}", f"codes file {log['codes_file']} (sha256 {log['codes_sha256']}); map sha256 {log['map_sha256']}", ""]
    J = dict(name=a.name, ann=log["ann"], coded=coded, paired=len(pair))
    # ---- testability
    ok = [t for t in tests.values() if t["ok"]]
    both = [t for t in ok if t["e_R2"] is not None and t["e_ME"] is not None]
    why = Counter()
    for t in ok:
        if t["e_R2"] is None or t["e_ME"] is None:
            for k, v in t["dropped_why"].items():
                why[k] += v
    chunks = {f: [int(sum(t["chunks"][f][0] for t in ok)), int(sum(t["chunks"][f][1] for t in ok))] for f in ("R2", "ME")}
    L.append(f"paired claims {len(pair)}; codes: " + ", ".join(f"{k} {v}" for k, v in sorted(coded.items())))
    L.append(f"  not tested (NONE) {coded.get('NONE', 0)}; tested {len(tests)} (exceptions {sum(not t['ok'] for t in tests.values())})")
    L.append(f"  testable under restriction: R2 {fR2['m']}, ME {fME['m']}, both {len(both)}; not testable in R2 or ME "
             f"{len(ok) - len(both)}")
    L.append("  eligible chunk-readings (all options) without / with restriction: " + "; ".join(
        f"{f} {chunks[f][0]} / {chunks[f][1]} (dropped {chunks[f][0] - chunks[f][1]})" for f in ("R2", "ME")))
    L.append("  engine reasons for the chunks lost by claims that became untestable: " +
             ("; ".join(f"{k} {v}" for k, v in why.most_common()) or "none"))
    J.update(tested=len(tests), testable_R2=fR2["m"], testable_ME=fME["m"], testable_both=len(both), chunks=chunks,
             why_untestable=dict(why))
    # ---- paired contrast within the restricted paired set
    def contrast(ids):
        if not ids:
            return None
        O = np.array([float(fR2["discovered"][c]) for c in ids])
        Qv = np.array([float(fME["discovered"][c]) for c in ids])
        m_, ci = AM.cluster_boot_mean(O - Qv, [paper_of[c] for c in ids])
        return dict(n=len(ids), O=int(O.sum()), Q=int(Qv.sum()), diff=m_, ci=ci)
    pids = [t["claim_id"] for t in both]
    pc_all = contrast(pids)
    if pc_all:
        L.append(f"  replicated {pc_all['O']}/{pc_all['n']}, detected {pc_all['Q']}/{pc_all['n']}; paired difference "
                 f"{pc_all['diff']:+.3f} [{pc_all['ci'][0]:+.3f}, {pc_all['ci'][1]:+.3f}] (restricted e-BH depths: R2 "
                 f"t = {fR2['t_depth']:.1f}, ME t = {fME['t_depth']:.1f})")
    J["paired_contrast"] = pc_all
    # ---- r*
    t = fR2["t_depth"]
    P, O, papers, ids, miss = N.assemble(fR2, pw, paper_of, t)
    J["rstar"] = None
    if len(P):
        bs = N.boot(P, O, papers, N.NR_GRID)
        J["rstar"] = N.rjson(bs, N.NR_GRID, len(ids))
        L.append(f"  r* = {N.fmt_r(bs, N.NR_GRID)}; claims {len(ids)} (without usable P {miss}); P_i(r) on the restricted rows")
        hi = bs["ci95"][1]
        pt = N.rnum(bs["point"])
        holds = bool(hi < 1)
        unchanged = bool(holds and pt <= a.main_hi)
        J["reading"] = dict(holds=holds, unchanged=unchanged, main_hi=a.main_hi)
        L.append(f"  reading (fixed in the plan): {'HOLDS' if holds else 'DOES NOT HOLD'} (upper limit {N.fmt_v(hi, N.NR_GRID)} "
                 f"{'<' if holds else '>='} 1); {'unchanged' if unchanged else 'changed'} (point estimate "
                 f"{N.fmt_v(pt, N.NR_GRID)} {'within' if unchanged else 'outside'} the main-analysis interval <0.25 to {a.main_hi:g})")
        # ---- by restriction code and by modifier family
        for lab, key in (("restriction code", codes), ("modifier family", family_of)):
            grp = [key[c] for c in ids]
            bg = N.ep1.bootstrap_rstar(P, O, papers, B=N.B, seed=N.BOOT_SEED, grid=N.NR_GRID, groups=grp)
            L.append(f"  by {lab}:")
            J[f"by_{lab.split()[-1]}"] = {}
            for k in sorted(set(grp)):
                sub = [c for c in pids if key[c] == k]
                ct = contrast(sub)
                g = bg["groups"][k]
                L.append(f"    {k:18s} r* claims {grp.count(k):3d}: {N.fmt_r(dict(point=g['point'], ci95=g['ci95']), N.NR_GRID)}"
                         + (f"; paired {ct['n']}: replicated {ct['O']}, detected {ct['Q']}, difference {ct['diff']:+.3f} "
                            f"[{ct['ci'][0]:+.3f}, {ct['ci'][1]:+.3f}]" if ct else ""))
                J[f"by_{lab.split()[-1]}"][k] = dict(rstar=N.rjson(dict(point=g["point"], ci95=g["ci95"]), N.NR_GRID,
                                                                    grp.count(k)), contrast=ct)
    (od / "nr1b.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "nr1b.json", "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["map", "run", "analyze"])
    ap.add_argument("--roles")
    ap.add_argument("--claims")
    ap.add_argument("--name")
    ap.add_argument("--ann", default="ens", help="annotation tag of the codes file (ens / q38)")
    ap.add_argument("--codes")
    ap.add_argument("--tag")
    ap.add_argument("--draws", type=int, default=N.NR_DRAWS)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--main-hi", type=float, default=0.37, help="upper limit of the main-analysis interval")
    ap.add_argument("--dev-name")
    ap.add_argument("--dev-claims")
    ap.add_argument("--dev-ann", default="dev")
    ap.add_argument("--dev-out")
    a = ap.parse_args()
    if a.cmd == "run" and a.draws != N.NR_DRAWS and not a.limit:
        raise SystemExit("the plan fixes 1,000 draws (use --limit for a smoke run)")
    {"map": cmd_map, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
