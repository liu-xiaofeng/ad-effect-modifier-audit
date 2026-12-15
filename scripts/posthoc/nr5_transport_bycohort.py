"""POST HOC, planned after unsealing: plan NR, part NR-5 (provenance/posthoc_NR_nature_review_20261207.txt; dated
entries in provenance/posthoc_NR_record_20261207_NR5.txt). Transport gap by cohort and by outcome type.

For every cell, the statistics of Supplementary Table 3: the equal-n gap (F4a, mode n), the same-size control gap
(mode c), the exposure-matched gap (mode x) and the change under matching (x - c), with cluster-bootstrap CIs and the
reading of plan PH (amendment PH-1), and one-sided label-permutation P values of plan PN (K permutations per group).
Cells
  cohort sets    all (HABS_HD, ADNI, SCAN; reproduces PH-A3 and PN), HABS_HD, ADNI, SCAN, no_HABS_HD (ADNI and SCAN).
                 run_confirm.F4_COHORTS is set to the cohorts of the set, so the e-values of a claim are products over
                 the chunks of these cohorts only; e-BH per group family and per subsample over the claims of the cell.
  outcome types  (all three cohorts) PET_MRI and COG_CLIN, from the outcome code of the annotation (guideline section
                 3.2); the e-values of the set 'all', with e-BH re-run within the claims of the type. Claims with any
                 other outcome code are counted and belong to neither cell.
Templates imported unchanged: ph_f4_diag (_f4a_ph, f4a_rates, boot_ci; plan PH) and pn_null (permute, stats; plan PN).
Labellings: k = 0 observed, F4_GROUPS as in PH-A (same RNG streams); k >= 1 pn_null.permute over the three cohorts
(seed [20261126, g, k]) with F4_GROUPS = [G]; the same labelling serves every cell.
Steps (one invocation each; every record is its own file, so a requeued job resumes where it stopped):
  --observed                 k = 0, both groups, every cell                                 -> observed.json
  --group G --k0 a --k1 b    permutations a..b of group G                                   -> records/<G>_<k>.json
  --summarize --K 200        reproduction check of the cell 'all' against PH-A3 (--ph) and the PN records (--pn),
                             permutation P values, readings                                 -> nr5.txt, nr5.json
Aggregates only: no participant row is written or printed.
usage: nr5_transport_bycohort.py --roles C1,C2,E --claims ensemble_v1 --out NR_5_ens --ph PH_A_ensemble_v1 --pn PN_ens
       (--observed | --group NH_Black --k0 1 --k1 50 | --summarize --K 200) [--workers 32] [--limit N]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "scripts/posthoc"))
import run_confirm as RC  # noqa: E402  (frozen; tables, claims, F4 constants)
import ph_f4_diag as PH  # noqa: E402  (plan PH; unchanged)
import pn_null as PN  # noqa: E402  (plan PN; unchanged)

GROUPS0 = list(RC.F4_GROUPS)                     # PH-A order (RNG streams of k = 0)
COHORTS0 = list(RC.F4_COHORTS)
assert GROUPS0 == PN.GROUPS0 == ["NH_Black", "Hispanic"] and COHORTS0 == ["HABS_HD", "ADNI", "SCAN"]
CSETS = {"all": COHORTS0, "HABS_HD": ["HABS_HD"], "ADNI": ["ADNI"], "SCAN": ["SCAN"], "no_HABS_HD": ["ADNI", "SCAN"]}
MODES = ("n", "c", "x")
# outcome codes of the annotation guideline (section 3.2): PET and MRI against cognitive and clinical outcomes
PET_MRI = ("amyloid_pet", "amyloid_pet_change", "tau_pet", "tau_pet_change", "fdg_pet",
           "mri_hippocampus", "mri_structure_other", "mri_change", "mri_wmh")
COG_CLIN = ("cog_global", "cog_global_change", "cog_domain", "cog_domain_change", "diagnosis", "progression")
OTYPES = ("PET_MRI", "COG_CLIN")
CELLS = list(CSETS) + list(OTYPES)
NAME = {"all": "All three cohorts", "HABS_HD": "HABS-HD", "ADNI": "ADNI", "SCAN": "SCAN",
        "no_HABS_HD": "Without HABS-HD (ADNI, SCAN)", "PET_MRI": "PET and MRI outcomes",
        "COG_CLIN": "Cognitive and clinical outcomes"}
MIN_CLAIMS = 30          # a cell is reported only with at least 30 claims (the cohort rule of plan CX-1)
STATS = ("gap_n", "gap_c", "gap_x", "change")
TOL = 1e-9               # reproduction tolerance, as the k = 0 check of pn_null


def outcome_type(c):
    y = c.get("y_code")
    return "PET_MRI" if y in PET_MRI else "COG_CLIN" if y in COG_CLIN else "other"


def script_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _write_json(path, obj):
    """atomic write (a preempted job leaves no partial record)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ computation
def _task(args):
    """one claim x mode x cohort set in a worker: F4_COHORTS is set here, then the unchanged ph_f4_diag._f4a_ph runs.
    Every task sets it, so any worker may serve any cohort set; the parent process keeps the three cohorts.
    Warnings of the model fits (convergence, separation) are not printed, as in run_confirm._exec_one; they change
    no result (the D tests compare with the templates run without this)."""
    i, mode, cs = args
    RC.F4_COHORTS = list(CSETS[cs])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PH._f4a_ph((i, mode))


def run_labelling(DF, groups, idx, workers):
    """every cohort set and mode for one labelling; DF and F4_GROUPS are set BEFORE the workers fork."""
    assert RC.F4_COHORTS == COHORTS0
    RC.DF, RC.F4_GROUPS = DF, list(groups)
    tasks = [(i, m, cs) for cs in CSETS for m in MODES for i in idx]
    with Pool(workers) as pool:
        res = pool.map(_task, tasks, chunksize=1)
    out, j = {}, 0
    for cs in CSETS:
        out[cs] = {}
        for m in MODES:
            out[cs][m] = res[j:j + len(idx)]
            j += len(idx)
    return out


def cells_of(out, otype):
    """cohort sets as run; an outcome type = the results of the set 'all' for the claims of that type."""
    cells = {cs: out[cs] for cs in CSETS}
    for t in OTYPES:
        cells[t] = {m: [r for r in out["all"][m] if otype[r["claim_id"]] == t] for m in MODES}
    return cells


def _eligible(rows, G):
    return {r["claim_id"]: r for r in rows if r.get("ok") and r.get("eligible", {}).get(G)}


def cell_stats(res, G):
    """pn_null.stats of one cell; a cell without claims (or without claims in both matched draws) gets None where
    f4a_rates has nothing to work on."""
    r0, r1, rc = _eligible(res["n"], G), _eligible(res["x"], G), _eligible(res["c"], G)
    common = [c for c in r0 if c in r1 and c in rc]
    if r0 and common:
        return PN.stats(res, G)
    out = dict(gap_n=None, gap_c=None, gap_x=None, change=None, claims_n=len(r0), claims_common=len(common),
               exceptions=sum(1 for m in res for r in res[m] if not r.get("ok")))
    if r0:
        pG, pW = PH.f4a_rates(list(r0.values()), G)
        out["gap_n"] = float((pG - pW).mean())
    return out


def a3_block(res, G, paper):
    """the A3 block of ph_f4_diag.main for one cell (same statements; reading of amendment PH-1)."""
    r0, r1, rc = _eligible(res["n"], G), _eligible(res["x"], G), _eligible(res["c"], G)
    out = dict(claims_all=len(r0), claims_same=len([c for c in r0 if c in r1]))
    if not r0:
        return out
    p0G, p0W = PH.f4a_rates(list(r0.values()), G)
    g0, ci0 = PH.boot_ci(list(p0G - p0W), [paper[c] for c in r0])
    out.update(g0_all=[g0, ci0], rates_n=[float(p0G.mean()), float(p0W.mean())])
    if not r1:
        return out
    assert set(r1) == set(rc), "matched and control must have the same claims"
    common = [c for c in r0 if c in r1]
    pp = [paper[c] for c in common]
    p1G, p1W = PH.f4a_rates([r1[c] for c in common], G)
    g1, ci1 = PH.boot_ci(list(p1G - p1W), pp)
    pcG, pcW = PH.f4a_rates([rc[c] for c in common], G)
    gc, cic = PH.boot_ci(list(pcG - pcW), pp)
    dd, cid_ = PH.boot_ci(list((p1G - p1W) - (pcG - pcW)), pp)          # paired change matched - control
    p0Gc, p0Wc = PH.f4a_rates([r0[c] for c in common], G)
    g0c, ci0c = PH.boot_ci(list(p0Gc - p0Wc), pp)
    drop = sum(r.get("dropped_by_matching", {}).get(G, 0) for r in res["x"] if r.get("ok"))
    sb = [v for r in res["x"] if r.get("ok") for v in r.get("sdx_ratio_before", {}).get(G, [])]
    sa = [v for r in res["x"] if r.get("ok") for v in r.get("sdx_ratio_after", {}).get(G, [])]
    sc = [v for r in res["c"] if r.get("ok") for v in r.get("sdx_ratio_after", {}).get(G, [])]
    if ci1[0] <= 0 <= ci1[1] and abs(g1) <= 0.5 * abs(gc):
        lab = "largely explained by exposure range"
    elif not (ci1[0] <= 0 <= ci1[1]) and abs(g1) >= 0.75 * abs(gc):
        lab = "not explained by exposure range"
    else:
        lab = "partly explained by exposure range"
    gm = lambda v: math.exp(np.mean(v)) if v else float("nan")  # noqa: E731
    out.update(g0_same=[g0c, ci0c], g_control=[gc, cic], g_matched=[g1, ci1], change=[dd, cid_],
               rates_control=[float(pcG.mean()), float(pcW.mean())], rates_matched=[float(p1G.mean()), float(p1W.mean())],
               chunks_dropped=drop, sdx_ratio=dict(full=gm(sb), control=gm(sc), matched=gm(sa)), reading=lab)
    return out


def group_counts(DF):
    """participants per F4 cohort and stratum in these roles (the n of PH-A1); cells below 11 suppressed (None)."""
    d = DF[DF["cohort"].isin(COHORTS0) & DF["race_ethnicity"].isin([RC.F4_REF] + GROUPS0)]
    n = d.groupby(["cohort", "race_ethnicity"]).size()
    get = lambda co, s: int(n[(co, s)]) if (co, s) in n.index else 0  # noqa: E731
    return {s: {co: (get(co, s) if get(co, s) >= PH.NSUP else None) for co in COHORTS0} for s in [RC.F4_REF] + GROUPS0}


def load(a):
    roles = a.roles.split(",")
    RC.gate(roles)
    DF0, _ = RC.load_tables(roles)
    RC.CLAIMS, integ = RC.load_claims(a.claims, "primary", list(DF0.columns))
    assert integ["record_mismatch_vs_stored"] == 0 and integ["recompile_failed"] == 0, integ
    idx = [i for i, c in enumerate(RC.CLAIMS) if c["rec"]["readings"].get("ME")]
    if a.limit:
        idx = idx[:a.limit]
    otype = {RC.CLAIMS[i]["claim_id"]: outcome_type(RC.CLAIMS[i]) for i in idx}
    paper = {c["claim_id"]: c["paper_id"] for c in RC.CLAIMS}
    return roles, DF0, idx, otype, paper


def meta(a, roles, idx):
    return dict(plan="provenance/posthoc_NR_nature_review_20261207.txt, NR-5", script_sha256=script_sha256(),
                claims=a.claims, roles=roles, n_claims_ME=len(idx), limit=a.limit, node=os.uname().nodename)


def step_observed(a, od):
    t0 = time.time()
    roles, DF0, idx, otype, paper = load(a)
    out = run_labelling(DF0, GROUPS0, idx, a.workers)
    cells = cells_of(out, otype)
    codes = {}
    for i in idx:
        c = RC.CLAIMS[i]
        codes.setdefault(otype[c["claim_id"]], {}).setdefault(c["y_code"], 0)
        codes[otype[c["claim_id"]]][c["y_code"]] += 1
    res = dict(k=0, **meta(a, roles, idx), composition=group_counts(DF0), outcome_codes=codes,
               groups={G: {cell: dict(stats=cell_stats(cells[cell], G), a3=a3_block(cells[cell], G, paper))
                           for cell in CELLS} for G in GROUPS0}, sec=time.time() - t0)
    _write_json(od / "observed.json", res)
    # progress only (claim counts); the results are read in the summary
    for G in GROUPS0:
        print(G, "claims per cell (n / common):", json.dumps({cell: [res["groups"][G][cell]["stats"][s] for s in
                                                                     ("claims_n", "claims_common")] for cell in CELLS}))
    print(f"observed done in {time.time() - t0:.0f} s on {a.workers} workers", flush=True)


def step_null(a, od):
    roles, DF0, idx, otype, _ = load(a)
    rd = od / "records"
    rd.mkdir(parents=True, exist_ok=True)
    for k in range(a.k0, a.k1 + 1):
        f = rd / f"{a.group}_{k:03d}.json"
        if f.exists():
            continue
        t0 = time.time()
        assert k >= 1 and RC.F4_COHORTS == COHORTS0          # the PN labelling is drawn over the three cohorts
        DF = PN.permute(DF0, a.group, k)
        cells = cells_of(run_labelling(DF, [a.group], idx, a.workers), otype)
        rec = dict(k=k, G=a.group, **meta(a, roles, idx), cells={cell: cell_stats(cells[cell], a.group) for cell in CELLS},
                   sec=time.time() - t0)
        _write_json(f, rec)
        print(f"k {k} {a.group} done in {rec['sec']:.0f} s", flush=True)          # progress only


# ------------------------------------------------------------------------------------------------ summary
def perm(obs, vals, side):
    """plan PN: one-sided P = (1 + #{null <= observed}) / (K + 1) for gaps, (1 + #{null >= observed}) / (K + 1) for
    the change; K counts the permutations in which the statistic is defined."""
    v = np.array([x for x in vals if x is not None], float)
    if obs is None or len(v) < 2:
        return None
    p = (1 + int(np.sum(v >= obs if side == "upper" else v <= obs))) / (len(v) + 1)
    m, sd = float(v.mean()), float(v.std(ddof=1))
    return dict(observed=obs, mean=m, sd=sd, p2_5=float(np.percentile(v, 2.5)), p97_5=float(np.percentile(v, 97.5)),
                p_perm=p, side=side, K_valid=int(len(v)), centred=obs - m, z=((obs - m) / sd if sd > 0 else float("nan")))


def _d(u, v):
    """|u - v| over scalars or lists; None or NaN on one side only counts as an infinite difference."""
    if isinstance(u, (list, tuple)) or isinstance(v, (list, tuple)):
        ok = isinstance(u, (list, tuple)) and isinstance(v, (list, tuple)) and len(u) == len(v)
        return max([_d(x, y) for x, y in zip(u, v)] + [0.0]) if ok else float("inf")
    if u is None or v is None:
        return 0.0 if u is None and v is None else float("inf")
    nu, nv = math.isnan(float(u)), math.isnan(float(v))
    if nu or nv:
        return 0.0 if nu and nv else float("inf")
    return abs(float(u) - float(v))


def reproduction(a, obs, recs):
    """the cell 'all' must reproduce PH-A3 (k = 0) and the PN record of every k: |difference| <= TOL, counts and
    readings equal."""
    ph = json.load(open(MAIN / "results/posthoc" / a.ph / "ph_f4.json"))["A3"]
    out, L = {}, []
    for G in GROUPS0:
        mine, ref = obs["groups"][G]["all"]["a3"], ph[G]
        dA = max([_d(mine.get(k), ref.get(k)) for k in ("g0_all", "g0_same", "g_control", "g_matched", "change",
                                                         "rates_control", "rates_matched")]
                 + [_d(mine.get("sdx_ratio", {}).get(k), ref["sdx_ratio"][k]) for k in ("full", "control", "matched")])
        eqA = all(mine.get(k) == ref.get(k) for k in ("claims_all", "claims_same", "chunks_dropped", "reading"))
        pn = {}
        for f in sorted((MAIN / "results/posthoc" / f"{a.pn}_{G}").glob("records*.jsonl")):
            for r in map(json.loads, open(f)):
                pn[r["k"]] = r
        dN, eqN, miss = 0.0, True, []
        for k in range(0, a.K + 1):
            m = obs["groups"][G]["all"]["stats"] if k == 0 else recs[G][k]["cells"]["all"]
            r = pn.get(k)
            if r is None:
                miss.append(k)
                continue
            dN = max(dN, *(_d(m[s], r[s]) for s in STATS))
            eqN &= m["claims_n"] == r["claims_n"] and m["claims_common"] == r["claims_common"]
        okG = dA <= TOL and eqA and dN <= TOL and eqN and not miss
        out[G] = dict(ph_max_abs_diff=dA, ph_counts_reading_equal=eqA, pn_k_compared=a.K + 1 - len(miss), pn_k_missing=miss,
                      pn_max_abs_diff=dN, pn_counts_equal=eqN, passed=okG)
        L.append(f"  {G}: PH-A3 (gaps, CIs, rates, SD ratios) max |diff| {dA:.3g}, claims / chunks dropped / reading equal "
                 f"{eqA}; PN records k = 0..{a.K}: compared {a.K + 1 - len(miss)}, missing {len(miss)}, max |diff| "
                 f"{dN:.3g}, claim counts equal {eqN} -> {'PASS' if okG else 'FAIL'}")
    return out, L


def summarize(a, od):
    obs = json.load(open(od / "observed.json"))
    recs = {G: {} for G in GROUPS0}
    for f in sorted((od / "records").glob("*.json")):
        r = json.load(open(f))
        recs[r["G"]][r["k"]] = r
    missing = {G: [k for k in range(1, a.K + 1) if k not in recs[G]] for G in GROUPS0}
    if any(missing.values()):
        raise SystemExit(f"missing permutations: { {G: v[:10] for G, v in missing.items()} }")
    used = [obs] + [recs[G][k] for G in GROUPS0 for k in range(1, a.K + 1)]
    hashes = sorted({r["script_sha256"] for r in used})
    assert len({(r["claims"], r["n_claims_ME"], r["limit"], tuple(r["roles"])) for r in used}) == 1, "mixed runs"
    rep, Lrep = reproduction(a, obs, recs)
    exc = sum(obs["groups"][GROUPS0[0]][c]["stats"]["exceptions"] for c in CSETS) + \
        sum(recs[G][k]["cells"][c]["exceptions"] for G in GROUPS0 for k in range(1, a.K + 1) for c in CSETS)
    # (k = 0 runs both groups on the same results, so its exceptions are counted once)
    S = {}
    for G in GROUPS0:
        S[G] = {}
        for cell in CELLS:
            st, a3 = obs["groups"][G][cell]["stats"], obs["groups"][G][cell]["a3"]
            nul = [recs[G][k]["cells"][cell] for k in range(1, a.K + 1)]
            P = {s: perm(st[s], [r[s] for r in nul], "upper" if s == "change" else "lower") for s in STATS}
            gc = st["gap_c"]
            share_raw = st["change"] / abs(gc) if gc else float("nan")
            share_net = P["change"]["centred"] / abs(gc) if (gc and P["change"]) else float("nan")
            S[G][cell] = dict(
                claims_n=st["claims_n"], claims_common=st["claims_common"], observed=st, a3=a3, perm=P,
                share_raw=share_raw, share_net=share_net,
                reportable=dict(gap=st["claims_n"] >= MIN_CLAIMS, matching=st["claims_common"] >= MIN_CLAIMS),
                readings=dict(
                    gap=(None if P["gap_n"] is None else "calibrated" if P["gap_n"]["p_perm"] < 0.05
                         else "within label-exchangeability noise"),
                    change=(None if P["change"] is None else "exceeds the matching artefact" if P["change"]["p_perm"] < 0.05
                            else "within the matching artefact"),
                    matching=a3.get("reading")))
    # people per cohort and group (aggregates of PH-A1) and the cohort that dominates each group
    comp = obs["composition"]
    dom = {}
    for G in GROUPS0:
        cnt = {co: v for co, v in comp[G].items() if v is not None}
        tot = sum(cnt.values())
        top = max(cnt, key=cnt.get) if cnt else None
        dom[G] = dict(cohort=top, n=cnt.get(top), total=tot, share=(cnt[top] / tot if top else None),
                      shares={co: v / tot for co, v in cnt.items()}, suppressed=[co for co, v in comp[G].items() if v is None])
    # ---------------------------------------------------------------------------------------- report
    f3 = lambda v: "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.3f}"  # noqa: E731
    fp = lambda d: "n/a" if d is None else f"{d['p_perm']:.3f}"  # noqa: E731
    L = [f"POST HOC, planned after unsealing: plan NR, part NR-5 (provenance/posthoc_NR_nature_review_20261207.txt).",
         f"Transport gap by cohort and by outcome type. Claims {obs['claims']}; roles {obs['roles']}; claims with a paired ME "
         f"{obs['n_claims_ME']}{' (limit)' if obs['limit'] else ''}; K = {a.K} label permutations per group (plan PN, seed "
         f"[20261126, g, k], within cohort and data split over the three cohorts; the same labellings for every cell).",
         f"Script sha256 of all runs: {', '.join(hashes)}. Exceptions over all runs and cohort sets: {exc}.",
         f"Reproduction of the cell 'all' (reference PH-A3: {a.ph}; PN records: {a.pn}_<group>):", *Lrep,
         "", "People per cohort and group (rows of the F4 cohorts in these roles; cells below 11 suppressed):"]
    for s in [RC.F4_REF] + GROUPS0:
        L.append(f"  {s:9s} " + "; ".join(f"{co} {comp[s][co] if comp[s][co] is not None else 'suppressed'}" for co in COHORTS0))
    L.append("Claims by outcome type (outcome code of the annotation; 'other' belongs to neither cell): "
             + "; ".join(f"{t} {sum(v.values())} ({', '.join(f'{k} {n}' for k, n in sorted(v.items()))})"
                         for t, v in sorted(obs["outcome_codes"].items())))
    L += ["", f"Cells with fewer than {MIN_CLAIMS} claims (rule of plan CX-1) are not reported; their claim counts are given.",
          "Claims: eligible for the equal-n comparison / eligible in both matched and control draws. Gap [95% CI, cluster "
          "bootstrap over papers] (one-sided permutation P). Change = matched - control (null mean; P). Share closed, net = "
          "(change - null mean) / |control gap|. Reading: rule of plan PH (amendment PH-1)."]
    for G in GROUPS0:
        L += ["", f"Group {G} vs NH_White"]
        for cell in CELLS:
            s = S[G][cell]
            a3, P = s["a3"], s["perm"]
            head = f"  {NAME[cell]:32s} claims {s['claims_n']:3d} / {s['claims_common']:3d}"
            if not s["reportable"]["gap"]:
                L.append(f"{head}: fewer than {MIN_CLAIMS} claims, not reported")
                continue
            g0 = a3["g0_all"]
            line = f"{head}; equal-n gap {f3(g0[0])} [{f3(g0[1][0])}, {f3(g0[1][1])}] (P {fp(P['gap_n'])})"
            if s["reportable"]["matching"] and "g_matched" in a3:
                ch = P["change"]
                line += (f"; control {f3(a3['g_control'][0])} (P {fp(P['gap_c'])}); matched {f3(a3['g_matched'][0])} "
                         f"(P {fp(P['gap_x'])}); change {f3(a3['change'][0])} ({f3(ch['mean'] if ch else None)}; P {fp(ch)}); "
                         f"share closed, net {s['share_net']:.2f}; reading: {s['readings']['matching']}")
            else:
                line += f"; matching columns not reported ({s['claims_common']} claims in both draws)"
            kv = sorted({d["K_valid"] for d in P.values() if d is not None and d["K_valid"] < a.K})
            if kv:
                line += f" [some P over fewer permutations: {kv}]"
            L.append(line)
        L.append("  readings of plan PN: " + "; ".join(
            f"{NAME[c]}: gap {S[G][c]['readings']['gap']}"
            + (f", change {S[G][c]['readings']['change']}" if S[G][c]["reportable"]["matching"] else "")
            for c in CELLS if S[G][c]["reportable"]["gap"]))
        L.append("  within-group discovery rates (group / NH_White), equal n; control; matched; and geometric-mean SD of X, "
                 "NH_White / group (full strata, control, matched):")
        for cell in CELLS:
            a3 = S[G][cell]["a3"]
            if S[G][cell]["reportable"]["gap"] and "g_matched" in a3:
                r_, sx = a3, a3["sdx_ratio"]
                L.append(f"    {NAME[cell]:32s} {r_['rates_n'][0]:.3f} / {r_['rates_n'][1]:.3f}; {r_['rates_control'][0]:.3f} / "
                         f"{r_['rates_control'][1]:.3f}; {r_['rates_matched'][0]:.3f} / {r_['rates_matched'][1]:.3f}; "
                         f"SD ratio {sx['full']:.3f}, {sx['control']:.3f}, {sx['matched']:.3f}; chunks dropped by matching "
                         f"{a3['chunks_dropped']}")
    L += ["", "Reading of plan NR-5 (report whatever it shows; the Results name the cohort that dominates each group):"]
    for G in GROUPS0:
        d = dom[G]
        if d["cohort"] is None:
            L.append(f"  {G}: every cohort count suppressed")
            continue
        L.append(f"  {G}: {d['cohort']} contributes {d['n']} of {d['total']} group participants of the three cohorts "
                 f"({100 * d['share']:.1f}%); shares " + ", ".join(f"{co} {100 * v:.1f}%" for co, v in d["shares"].items())
                 + (f"; suppressed: {d['suppressed']}" if d["suppressed"] else ""))
    L.append(f"\nwall time of the summary {time.time() - T0:.0f} s; node {os.uname().nodename}")
    (od / "nr5.txt").write_text("\n".join(L) + "\n")
    _write_json(od / "nr5.json", dict(plan="provenance/posthoc_NR_nature_review_20261207.txt, NR-5", claims=obs["claims"],
                                      roles=obs["roles"], K=a.K, n_claims_ME=obs["n_claims_ME"], limit=obs["limit"],
                                      script_sha256=hashes, reproduction=rep, exceptions=exc, composition=comp,
                                      dominant_cohort=dom, outcome_codes=obs["outcome_codes"], min_claims=MIN_CLAIMS,
                                      cells=S, cohort_sets=CSETS, outcome_types=dict(PET_MRI=PET_MRI, COG_CLIN=COG_CLIN)))
    print("\n".join(L))


T0 = time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--out", required=True, help="results/posthoc/<out>/")
    ap.add_argument("--ph", help="results/posthoc/<ph>/ph_f4.json: PH-A3 of this claim list (reproduction check)")
    ap.add_argument("--pn", help="results/posthoc/<pn>_<group>/records*.jsonl: PN records of this claim list")
    step = ap.add_mutually_exclusive_group(required=True)
    step.add_argument("--observed", action="store_true")
    step.add_argument("--group", choices=GROUPS0)
    step.add_argument("--summarize", action="store_true")
    ap.add_argument("--k0", type=int, default=1)
    ap.add_argument("--k1", type=int, default=200)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    od = MAIN / "results/posthoc" / a.out
    od.mkdir(parents=True, exist_ok=True)
    if a.observed:
        step_observed(a, od)
    elif a.group:
        step_null(a, od)
    else:
        if not (a.ph and a.pn):
            raise SystemExit("--summarize needs --ph and --pn")
        summarize(a, od)


if __name__ == "__main__":
    main()
