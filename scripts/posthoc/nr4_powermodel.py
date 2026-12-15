"""Plan NR, part NR-4 (provenance/posthoc_NR_nature_review_20261207.txt): error model and interpolation of the power
simulation. POST HOC (planned after unsealing); reported whatever it shows.

  power    P_i(r) of the sealed F-R2 claims on the NR grid (0, 0.05, ..., 0.45, 0.5, 0.75, 1, 1.5), 1,000 draws per claim
           and r, seed 20261207, marginal yardstick, with --model base (residuals permuted over the chunk, as now) or
           --model group (permuted within modifier group x exposure tertile of each chunk, centred within cells:
           amendment NR4-A1); --variant primary (HC3) or modelbased (model-based errors: the power stage with model-based
           variances, as run_power_A1 --variant modelbased, read against the observed discoveries and e-BH depth of
           confirm/<name>_modelbased/SEALED).
  loco     one cohort left out: F-R2 recomputed from the sealed chunk-level results without that cohort's chunks
           (analyze_main_A1.option_e; e-BH re-run within the remaining family; with no cohort left out this reproduces
           the sealed family, checked) and P_i(r) re-simulated without the cohort (base model, HC3, NR grid). The stored
           power files keep no per-chunk draws, so a cohort cannot be dropped from them.
  analyze  (a) r* with the group permutation under HC3 and under model-based errors; (b) r* with monotone cubic (PCHIP)
           interpolation beside the linear one, on the prespecified grid (stored A1 P_i(r)) and on the NR grid (base
           model); (c) r* with each cohort left out; the plan's rule for "excluded 0.5" over every upper limit of this
           part (both annotations).
  dev-*    development data D only: dev-null (r = 0 and 0.25 under the chunk, uncentred-group and centred-group
           permutation; amendment NR4-A1), dev-bank (marginal NR-grid P bank and r = 0.3 observed bank of the M1 claims),
           dev-m1 ((d): the M1 scenarios with a planted 0.3 added, prespecified and NR grid, linear and PCHIP).
Aggregates only.
usage: nr4_powermodel.py power --roles C1,C2,E --claims ensemble_v1 --name confirm_ensemble_v1 --tag ens --model group
       nr4_powermodel.py loco  --roles C1,C2,E --claims ensemble_v1 --name confirm_ensemble_v1 --tag ens --cohort ADNI
       nr4_powermodel.py analyze --tags ens,q38
       nr4_powermodel.py dev-null | dev-bank --kind newgrid|obs03 | dev-m1     (role D, tag dev)
"""
import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nr_power as N  # noqa: E402

rc, pc, AM, ep1 = N.rc, N.pc, N.AM, N.ep1
COHORTS = list(rc.INTERNAL) + list(rc.E_COHORTS)
VTAG = {"primary": "hc3", "modelbased": "mb"}


# ================================================================================================ confirmation runs
def cmd_power(a):
    roles = a.roles.split(",")
    mode, hashes = N.gate(roles, "NR4", [Path(__file__), Path(N.__file__)])
    if mode != "rehearsal" and (a.limit or a.draws != N.NR_DRAWS):
        raise SystemExit("--limit / --draws are for development runs only")
    od = N.out_dir("4", a.tag, mode)
    stem = f"power_{a.model}_{VTAG[a.variant]}"
    out = N.once(od / f"{stem}.jsonl")
    t0 = time.time()
    integ = N.setup(roles, a.claims, a.variant)
    name = a.name if a.variant == "primary" else f"{a.name}_modelbased"
    _, fam = N.sealed(name)
    ids = set(fam["F-R2"]["discovered"])
    idx = [i for i, c in enumerate(rc.CLAIMS) if c["claim_id"] in ids]
    if a.limit:
        idx = idx[:a.limit]
    thr = N.thresholds_for(fam["F-R2"]["t_depth"])
    perm = {"base": "chunk", "group": "group"}[a.model]
    pw = N.run_power(idx, dict(grid=N.NR_GRID, draws=a.draws, seed=N.NR_SEED, thr=thr, yardstick="marginal", perm=perm),
                     a.workers)
    N.write_jsonl(out, pw)
    log = dict(part="NR-4", cmd="power", model=a.model, perm=perm, variant=a.variant, cov=pc.CONFIG["cov"], mode=mode,
               roles=roles, claims=a.claims, name=name, tag=a.tag, files_sha256=hashes, compile=integ,
               power=N.power_log(pw, grid=list(N.NR_GRID), draws=a.draws, seed=N.NR_SEED, thresholds=len(thr), claims=len(idx)),
               wall_s=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(log, open(od / f"{stem}_log.json", "w"), indent=1, default=str)
    print(json.dumps(log, indent=1, default=str))


def cmd_loco(a):
    if a.cohort not in COHORTS:
        raise SystemExit(f"unknown cohort {a.cohort}")
    roles = a.roles.split(",")
    mode, hashes = N.gate(roles, "NR4", [Path(__file__), Path(N.__file__)])
    if mode != "rehearsal" and (a.limit or a.draws != N.NR_DRAWS):
        raise SystemExit("--limit / --draws are for development runs only")
    od = N.out_dir("4", a.tag, mode) / "loco"
    od.mkdir(exist_ok=True)
    out = N.once(od / f"power_{a.cohort}.jsonl")
    t0 = time.time()
    integ = N.setup(roles, a.claims)
    res, fam = N.sealed(a.name)
    f0, _ = N.loco_family(res, fam["F-R2"], None)
    if f0["discovered"] != fam["F-R2"]["discovered"] or abs(f0["t_depth"] - fam["F-R2"]["t_depth"]) > 1e-9:
        raise SystemExit("the recomputed F-R2 (no cohort left out) does not reproduce the sealed family: STOP")
    fk, _ = N.loco_family(res, fam["F-R2"], a.cohort)
    json.dump(dict(cohort=a.cohort, family=fk), open(od / f"family_{a.cohort}.json", "w"), default=float)
    idx = [i for i, c in enumerate(rc.CLAIMS) if c["claim_id"] in fk["discovered"]]
    if a.limit:
        idx = idx[:a.limit]
    thr = N.thresholds_for(fk["t_depth"])
    pw = N.run_power(idx, dict(grid=N.NR_GRID, draws=a.draws, seed=N.NR_SEED, thr=thr, yardstick="marginal",
                               perm="chunk", exclude=[a.cohort]), a.workers)
    N.write_jsonl(out, pw)
    log = dict(part="NR-4", cmd="loco", cohort=a.cohort, mode=mode, roles=roles, claims=a.claims, name=a.name, tag=a.tag,
               files_sha256=hashes, compile=integ, sealed_family_reproduced=True,
               family=dict(m=fk["m"], discoveries=fk["discoveries"], t_depth=fk["t_depth"], m_sealed=fam["F-R2"]["m"]),
               power=N.power_log(pw, grid=list(N.NR_GRID), draws=a.draws, seed=N.NR_SEED, thresholds=len(thr), claims=len(idx)),
               wall_s=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(log, open(od / f"power_{a.cohort}_log.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in log.items() if k != "compile"}, indent=1, default=str))


# ================================================================================================ analysis
def rstar_of(fam_R2, power_by_id, paper_of, grid, method="linear"):
    t = fam_R2["t_depth"]
    P, O, papers, ids, miss = N.assemble(fam_R2, power_by_id, paper_of, t)
    if not len(P):
        return None
    out = N.rjson(N.boot(P, O, papers, grid, method=method), grid, len(ids))
    out.update(without_P=miss, t=t, method=method)
    return out


def load_power(path):
    return {r["claim_id"]: r for r in N.read_jsonl(path)} if Path(path).exists() else None


def analyze_tag(tag, name, a1):
    od = N.OUT / f"NR_4_{tag}"
    res, fam = N.sealed(name)
    paper_of = {cid: r["paper_id"] for cid, r in res.items()}
    J, L = dict(tag=tag, name=name), [f"--- annotation {tag} (run {name}) ---"]
    G, OG = N.NR_GRID, N.OLD_GRID
    stored = N.stored_power(name, a1=a1)
    mb_name = f"{name}_modelbased"
    mb_ok = (N.MAIN / "confirm" / mb_name / "SEALED" / "families_verdicts.json").exists()
    _, fam_mb = N.sealed(mb_name) if mb_ok else (None, None)
    rows = {}

    def put(key, label, val, counted):
        rows[key] = dict(label=label, counted=counted, **(val or {}))
        if val:
            L.append(f"  {label}: r* = {val['text']}; claims {val['claims']} (without usable P {val['without_P']}); "
                     f"t = {val['t']:.1f}" + ("" if counted else "  [reference]"))
        else:
            L.append(f"  {label}: not available")
    L.append("(a) error model: residuals permuted within modifier group x exposure tertile (centred within cells), NR grid")
    pg = load_power(od / "power_group_hc3.jsonl")
    put("a_group_hc3", "group permutation, HC3", rstar_of(fam["F-R2"], pg, paper_of, G) if pg else None, True)
    pgm = load_power(od / "power_group_mb.jsonl")
    put("a_group_mb", "group permutation, model-based errors",
        rstar_of(fam_mb["F-R2"], pgm, paper_of, G) if (pgm and mb_ok) else None, True)
    pb = load_power(od / "power_base_hc3.jsonl")
    put("ref_base_hc3", "chunk permutation (as now), HC3, NR grid", rstar_of(fam["F-R2"], pb, paper_of, G) if pb else None, False)
    pbm = load_power(od / "power_base_mb.jsonl")
    put("ref_base_mb", "chunk permutation (as now), model-based errors, NR grid",
        rstar_of(fam_mb["F-R2"], pbm, paper_of, G) if (pbm and mb_ok) else None, False)
    put("ref_primary", "prespecified primary (stored A1 P, grid 0.25-1.5)", rstar_of(fam["F-R2"], stored, paper_of, OG), False)
    if mb_ok:
        try:
            smb = N.stored_power(mb_name, a1=a1)
            put("ref_primary_mb", "prespecified model-based variant (stored A1 P, grid 0.25-1.5)",
                rstar_of(fam_mb["F-R2"], smb, paper_of, OG), False)
        except FileNotFoundError:
            pass
    L.append("(b) interpolation: linear (as now) and monotone cubic (PCHIP) of the summed curve")
    put("b_old_linear", "prespecified grid, linear (= primary)", rstar_of(fam["F-R2"], stored, paper_of, OG), False)
    put("b_old_pchip", "prespecified grid, PCHIP", rstar_of(fam["F-R2"], stored, paper_of, OG, "pchip"), True)
    put("b_new_linear", "NR grid, linear (base model)", rstar_of(fam["F-R2"], pb, paper_of, G) if pb else None, True)
    put("b_new_pchip", "NR grid, PCHIP (base model)", rstar_of(fam["F-R2"], pb, paper_of, G, "pchip") if pb else None, True)
    L.append("(c) each cohort left out in turn (F-R2 and e-BH recomputed without the cohort; P_i(r) re-simulated without it)")
    for k in COHORTS:
        fp, pp = od / "loco" / f"family_{k}.json", od / "loco" / f"power_{k}.jsonl"
        if not fp.exists() or not pp.exists():
            continue
        fk = json.load(open(fp))["family"]
        val = rstar_of(fk, load_power(pp), paper_of, G)
        if val:
            val.update(m=fk["m"], discoveries=fk["discoveries"])
        put(f"c_loco_{k}", f"without {k} (F-R2 m {fk['m']}, discoveries {fk['discoveries']})", val, True)
    J["rows"] = rows
    return J, L


def ul(row):
    return row["ci"][1] if row.get("ci") else None


def cmd_analyze(a):
    tags = a.tags.split(",")
    names = {t: (a.name if a.name else N.ANN[t][0]) for t in tags}
    a1 = not a.dev_stored
    out = {}
    for t in tags:
        if not t.startswith("dev"):
            N.once(N.OUT / f"NR_4_{t}" / "nr4.txt")
        out[t] = analyze_tag(t, names[t], a1)
    # the plan's rule: "excluded 0.5" stays only if every upper limit of this part is below 0.5
    counted = [(t, k, r["label"], ul(r)) for t in tags for k, r in out[t][0]["rows"].items()
               if r["counted"] and ul(r) is not None]
    mx = max(counted, key=lambda x: x[3]) if counted else None
    stays = bool(counted) and all(x[3] < 0.5 for x in counted)
    rule = dict(upper_limits=[dict(tag=t, key=k, label=lb, upper=u) for t, k, lb, u in counted],
                largest=(dict(tag=mx[0], key=mx[1], label=mx[2], upper=mx[3]) if mx else None),
                excluded_05_stays=stays, n_limits=len(counted))
    R = ["", "RULE (fixed in the plan): 'excluded 0.5' stays in the Results only if every upper limit of this part is below 0.5;",
         "otherwise the sentence gives the largest upper limit.",
         f"  upper limits counted: {len(counted)} (parts a, b and c, annotations {', '.join(tags)}); largest "
         f"{N.fmt_v(mx[3], N.NR_GRID) if mx else 'none'} ({mx[2] + ', ' + mx[0] if mx else ''})",
         f"  -> {'EXCLUDED 0.5 STAYS' if stays else 'EXCLUDED 0.5 DOES NOT STAY: the sentence gives the largest upper limit'}"]
    for t in tags:
        J, L = out[t]
        J["rule"] = rule
        head = [f"NR-4 (POST HOC; plan NR, provenance/posthoc_NR_nature_review_20261207.txt). Error model and interpolation "
                f"of the power simulation; NR grid {', '.join(f'{g:g}' for g in N.NR_GRID)}; 1,000 draws; seed 20261207; "
                f"cluster bootstrap over papers (2,000, seed 20261121)", ""]
        od = N.OUT / f"NR_4_{t}"
        od.mkdir(parents=True, exist_ok=True)
        (od / "nr4.txt").write_text("\n".join(head + L + R) + "\n")
        json.dump(J, open(od / "nr4.json", "w"), indent=1, default=float)
        print("\n".join(head + L))
    print("\n".join(R))


# ================================================================================================ development (D only)
BANK = {}


def _bank_job(i):
    c = rc.CLAIMS[i]
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if BANK["kind"] == "newgrid":
                res = N.power_claim(c["rec"], rc.DF, c["sources"], grid=N.NR_GRID, n_draws=N.NR_DRAWS, seed=N.NR_SEED,
                                    thresholds=(10.0,), keep_draws=True)
                if not res.get("R2") or res.get("me_std") is None:
                    return dict(claim_id=c["claim_id"], ok=False, error="no yardstick / eligible chunk")
                e = np.array([res["R2"][N.rlab(r)]["e"] for r in N.NR_GRID])
                return dict(claim_id=c["claim_id"], ok=True, e=e, me=res["me_std"], verify=res["verify_max_dp"],
                            sec=time.time() - t0)
            rs = BANK["rs"]
            e, me = N.bank_claim(c["rec"], rc.DF, c["sources"], rs, BANK["n"],
                                 lambda r: N.bank_rng(BANK["prefix"], r, c["claim_id"]))
            if e is None:
                return dict(claim_id=c["claim_id"], ok=False, error="no yardstick / eligible chunk")
            return dict(claim_id=c["claim_id"], ok=True, e=e, me=me, sec=time.time() - t0)
    except Exception as ex:  # noqa: BLE001
        return dict(claim_id=c["claim_id"], ok=False, error=f"{type(ex).__name__}: {str(ex)[:200]}")


def dev_setup(claims="ensemble_v1"):
    if rc.gate(["D"]) != "rehearsal":
        raise SystemExit("development checks run on role D only")
    od = N.out_dir("4", "dev", "rehearsal")
    N.setup(["D"], claims)
    return od


def cmd_dev_bank(a):
    od = dev_setup()
    idx, meta = N.m1_claims()
    if a.limit:
        idx = idx[:a.limit]
    BANK.clear()
    if a.kind == "newgrid":
        BANK.update(kind="newgrid")
    elif a.kind == "obs03":
        BANK.update(kind="obs", rs=[0.3], n=300, prefix="obs")
    elif a.kind == "obs05check":                       # reproduction of the stored M1 observed bank at r = 0.5 and 1
        BANK.update(kind="obs", rs=[0.5, 1.0], n=300, prefix="obs")
    t0 = time.time()
    with Pool(a.workers) as pool:
        out = pool.map(_bank_job, idx, chunksize=1)
    ok = [r for r in out if r["ok"]]
    stem = f"bank_{a.kind}" + (f"_limit{a.limit}" if a.limit else "")
    np.savez_compressed(od / f"{stem}.npz", e=np.stack([r["e"] for r in ok]))
    info = dict(kind=a.kind, claims=[r["claim_id"] for r in ok], me=[r["me"] for r in ok], failed=len(out) - len(ok),
                errors=sorted({r["error"] for r in out if not r["ok"]}), wall_s=round(time.time() - t0, 1),
                verify_max_dp=float(max([r.get("verify", 0.0) for r in ok] or [0.0])))
    if a.kind == "obs05check":
        z = np.load(N.M1_DIR / "banks_clean.npz")
        pos = {c["claim_id"]: k for k, c in enumerate(meta["claims"])}
        info["vs_stored_M1_obs"] = N.bank_diff(np.stack([r["e"] for r in ok]),
                                               np.stack([z["obs"][pos[r["claim_id"]], [2, 4], :] for r in ok]))
    json.dump(info, open(od / f"{stem}_meta.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in info.items() if k not in ("claims", "me")}, indent=1, default=float))


def cmd_dev_null(a):
    """amendment NR4-A1 check (D): P_i(r) at r = 0, 0.25 and 0.5 for the F-R2 claims of the D rehearsal under the chunk,
    the uncentred-group and the centred-group permutation; summed at the rehearsal's e-BH depth, and P_i(0) for the claims
    replicated in the rehearsal against the others."""
    od = dev_setup(a.claims)
    res, fam = N.sealed(a.name)
    ids = set(fam["F-R2"]["discovered"])
    idx = [i for i, c in enumerate(rc.CLAIMS) if c["claim_id"] in ids]
    if a.limit:
        idx = idx[:a.limit]
    t = fam["F-R2"]["t_depth"]
    thr = N.thresholds_for(t)
    grid = (0.0, 0.25, 0.5)
    paper_of = {cid: r["paper_id"] for cid, r in res.items()}
    L = [f"NR-4 development check of amendment NR4-A1 (D only; run {a.name}; F-R2 m {fam['F-R2']['m']}, discoveries "
         f"{fam['F-R2']['discoveries']}, t {t:.1f}); P_i(r) at r = 0, 0.25, 0.5; {a.draws} draws; seed 20261207"]
    J = {}
    for perm in ("chunk", "group_raw", "group"):
        pw = N.run_power(idx, dict(grid=grid, draws=a.draws, seed=N.NR_SEED, thr=thr, yardstick="marginal", perm=perm),
                         a.workers)
        N.write_jsonl(od / f"null_{perm}.jsonl", pw)
        P, O, papers, cids, miss = N.assemble(fam["F-R2"], {r["claim_id"]: r for r in pw}, paper_of, t)
        S = P.sum(axis=0)
        rep = O == 1
        J[perm] = dict(S=S.tolist(), claims=len(cids), O=float(O.sum()), exceptions=sum(not r["ok"] for r in pw),
                       P0_replicated=(float(P[rep, 0].mean()) if rep.any() else None), P0_others=float(P[~rep, 0].mean()),
                       P0_max=float(P[:, 0].max()), claims_P0_above_001=int((P[:, 0] > 0.01).sum()))
        L.append(f"  {perm:9s}: expected replications at r = 0 / 0.25 / 0.5: {S[0]:.2f} / {S[1]:.2f} / {S[2]:.2f} (observed "
                 f"{O.sum():.0f}; claims {len(cids)}); mean P_i(0) replicated claims "
                 f"{J[perm]['P0_replicated'] if J[perm]['P0_replicated'] is None else round(J[perm]['P0_replicated'], 4)}, "
                 f"others {J[perm]['P0_others']:.4f}; claims with P_i(0) > 0.01: {J[perm]['claims_P0_above_001']}")
    (od / "dev_null.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "dev_null.json", "w"), indent=1, default=float)
    print("\n".join(L))


SCEN = None


def _m1_job(args):
    scen, cfg = args
    S = SCEN
    true_r = S["scen"][scen]
    obs_idx = np.array([S["obs_axis"].index(float(r)) for r in true_r])
    Pb, grid, method, full, axis = S["cfg"][cfg]
    recs = N.m1_run(S["obs"], Pb, S["papers"], obs_idx, grid, reps=S["reps"], Bb=S["B"], seed=1000, method=method)
    single = {"H0": 0.0, "H25": 0.25, "H30": 0.3, "H50": 0.5, "H100": 1.0}
    if scen in single:
        target = single[scen]
    else:
        tmed = float(np.median([x["t"] for x in recs]))
        target = N.m1_target(full, axis, true_r, tmed, grid, method)
    return scen, cfg, N.m1_summ(recs, target, grid)


def cmd_dev_m1(a):
    """(d) M1 scenarios with a planted 0.3 added (D only): observed banks of M1 (r = 0, 0.25, 0.5, 0.75, 1, 1.5) plus
    the r = 0.3 bank; analysis P banks: the stored M1 P bank on the prespecified grid and the marginal NR-grid bank;
    linear and PCHIP. Same scenario draws and bootstrap seeds as M1 (the prespecified-grid linear rows reproduce M1)."""
    global SCEN
    od = N.OUT / "NR_4_dev"
    z = np.load(N.M1_DIR / "banks_clean.npz")
    meta = json.load(open(N.M1_DIR / "banks_clean_meta.json"))
    ids = [c["claim_id"] for c in meta["claims"]]
    papers = np.array([c["paper_id"] for c in meta["claims"]])
    o3 = np.load(od / "bank_obs03.npz")["e"]
    m3 = json.load(open(od / "bank_obs03_meta.json"))
    ng = np.load(od / "bank_newgrid.npz")["e"]
    mg = json.load(open(od / "bank_newgrid_meta.json"))
    if m3["claims"] != ids or mg["claims"] != ids:
        raise SystemExit("development banks do not hold the M1 claims in the M1 order")
    obs_axis = [0.0, 0.25, 0.3, 0.5, 0.75, 1.0, 1.5]
    obs = np.concatenate([z["obs"][:, :2, :], o3, z["obs"][:, 2:, :]], axis=1)
    m = len(ids)
    rng = np.random.default_rng(20261124)                 # identical scenario draws to M1 (m12_analyze)
    R = np.array(N.M1_RBANK)
    scen = {"H0": np.zeros(m), "H25": np.full(m, 0.25), "H30": np.full(m, 0.3), "H50": np.full(m, 0.5),
            "H100": np.full(m, 1.0), "MIX": R[np.where(rng.random(m) < 0.3, 4, 0)], "HET": R[rng.integers(0, 5, m)]}
    cfg = {"prespecified grid, linear": (z["P"][:, 1:, :], N.OLD_GRID, "linear", z["P"], N.M1_RBANK),
           "prespecified grid, PCHIP": (z["P"][:, 1:, :], N.OLD_GRID, "pchip", z["P"], N.M1_RBANK),
           "NR grid, linear": (ng, N.NR_GRID, "linear", ng, list(N.NR_GRID)),
           "NR grid, PCHIP": (ng, N.NR_GRID, "pchip", ng, list(N.NR_GRID))}
    SCEN = dict(scen=scen, obs=obs, obs_axis=obs_axis, papers=papers, cfg=cfg, reps=a.reps, B=a.B)
    jobs = [(s, c) for s in scen for c in cfg]
    with Pool(a.workers) as pool:
        out = pool.map(_m1_job, jobs, chunksize=1)
    J = {}
    for s, c, d in out:
        J.setdefault(s, {})[c] = d
    m1 = json.load(open(N.M1_DIR / "m12_results.json"))
    L = [f"NR-4 (d), development data D only: M1 scenarios with a planted 0.3 added ({m} claims; {a.reps} literatures per "
         f"scenario; cluster bootstrap B {a.B}; scenario draws and bootstrap seeds as M1)", ""]
    for s in scen:
        for c in cfg:
            d = J[s][c]
            L.append(f"  {s:5s} {c:27s} target {d['target']:.3f}: r* median {d['median']:.3f} (bias "
                     f"{d['bias']:+.3f}); IQR [{d['iqr'][0]:.3f}, {d['iqr'][1]:.3f}]; below grid {d['share_below_grid']:.2f}; "
                     f"coverage {d['coverage']:.2f}; upper limit < 0.5 in {d['hi_below_05']:.2f}; mean R {d['mean_R']:.1f}")
        if s in m1 and "median" in m1[s]:
            L.append(f"        (stored M1, prespecified grid, linear: median {m1[s]['median']:.3f}, coverage {m1[s]['coverage']:.2f})")
    J["reproduces_M1"] = {s: dict(median=abs(J[s]["prespecified grid, linear"]["median"] - m1[s]["median"]),
                                  coverage=abs(J[s]["prespecified grid, linear"]["coverage"] - m1[s]["coverage"]))
                          for s in scen if s in m1 and "median" in m1[s]}
    L.append("  reproduction of M1 (prespecified grid, linear): max |median diff| "
             f"{max(v['median'] for v in J['reproduces_M1'].values()):.2e}, max |coverage diff| "
             f"{max(v['coverage'] for v in J['reproduces_M1'].values()):.2e}")
    (od / "dev_m1_h30.txt").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "dev_m1_h30.json", "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["power", "loco", "analyze", "dev-null", "dev-bank", "dev-m1"])
    ap.add_argument("--roles")
    ap.add_argument("--claims", default="ensemble_v1")
    ap.add_argument("--name")
    ap.add_argument("--tag")
    ap.add_argument("--tags")
    ap.add_argument("--model", choices=["base", "group"], default="base")
    ap.add_argument("--variant", choices=["primary", "modelbased"], default="primary")
    ap.add_argument("--cohort")
    ap.add_argument("--kind", choices=["newgrid", "obs03", "obs05check"])
    ap.add_argument("--draws", type=int, default=N.NR_DRAWS)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dev-stored", action="store_true", help="analyze: stored P from SEALED (development rehearsals)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        {"power": cmd_power, "loco": cmd_loco, "analyze": cmd_analyze, "dev-null": cmd_dev_null, "dev-bank": cmd_dev_bank,
         "dev-m1": cmd_dev_m1}[a.cmd](a)


if __name__ == "__main__":
    main()
