#!/usr/bin/env python3
"""ADDENDUM A1 VERSION (provenance/addendum_A1_post_freeze.txt, A1.1-A1.3). Identical to the frozen
scripts/analyze_main.py except:
  - inputs: P_i(r) (power.jsonl) from confirm/<name>/SEALED_A1/ (run_power_A1.py, executor-routed high-leverage chunks);
    every other input from the original confirm/<name>/SEALED/; the report goes to confirm/<name>/SEALED_A1/analysis.txt.
    Labels are <name> (a trailing '/SEALED' is accepted and stripped).
  - A1.2 (F4b / F4c): a chunk whose entropy balancing did not converge is left out of the claim's reweighted estimate
    and counted (run_confirm._reweight already does this: eb_fail); a claim of which no chunk could be reweighted
    (reweighted estimate built from 0 chunks) is labelled "not reweighted", as binary outcomes are, and leaves the
    persistence denominator. The unweighted heterogeneity e-values / e-BH are unchanged.

P4 main analysis (WP5, 2026-11-21; prespecified_P4_main sections 1.5, 5, 6) from run_confirm.py outputs.

  analyze_main.py --label <primary label> --claims-run <run> [--variant name=label ...] [--sealed]

Fig 1   descriptive tables of the claim list (claims/<run>/fig1_tables.txt, Clopper-Pearson 95% CIs).
E1      r*: sum_i P_i(r) = sum_i O_i over F-R2 claims; P_i at the e-BH depth threshold t = m / (q R) (interpolated
        in log t on the stored threshold grid); 95% CI by cluster bootstrap over papers (2,000, seed 20261121).
E2      r* by evidence type (interaction_reported vs the rest) and the difference (same bootstrap).
E3      paired raw rates O (R2) vs Q (paired ME) with a cluster-bootstrap CI of the difference; verdict distributions
        for R2, ME and M-null (Clopper-Pearson).
Sens.   model-based variance (variant), + age + sex (+ education) (variant), instrument-equivalent subset, vascular
        claims without ADNI, |ME| >= 0.10 SD, primary column only, e >= 10 instead of the e-BH depth, each sensitivity
        annotator (variants), proxy claim list (variant), excluding M-sub claims whose named group is the larger group.
F4a/b/c transport (section 6).
Aggregates only. With --sealed (rehearsal) the report goes to confirm/<label>/SEALED/analysis.txt and only the
section status and entry counts are printed.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN / "scripts"))
sys.path.insert(0, str(MAIN / "engine"))
import expected_power_A1 as ep  # noqa: E402
import p4_core as pc  # noqa: E402
from compile_corpus import cp  # noqa: E402

ev = pc.ev
B, SEED, Q = 2000, 20261121, 0.10


# ------------------------------------------------------------------------------------------------ loading
def _name(label):
    return label[:-len("/SEALED")] if label.endswith("/SEALED") else label


def rdir(label):
    """A1: the original sealed outputs (read only)."""
    return MAIN / "confirm" / _name(label) / "SEALED"


def a1dir(label):
    """A1: the re-run power stage and this report."""
    return MAIN / "confirm" / _name(label) / "SEALED_A1"


def load(label):
    d = rdir(label)
    out = dict(label=label)
    out["claims"] = {r["claim_id"]: r for r in map(json.loads, open(d / "claims_results.jsonl"))}
    fv = json.load(open(d / "families_verdicts.json"))
    out["fam"], out["ver"] = fv["families"], fv["verdicts"]
    pw = [json.loads(x) for x in open(a1dir(label) / "power.jsonl")]          # A1.1: required (FileNotFoundError otherwise)
    out["power"] = {r["claim_id"]: r for r in pw if not r.get("no_adni")}
    out["power_noadni"] = {r["claim_id"]: r for r in pw if r.get("no_adni")}
    out["f4"] = json.load(open(d / "f4.json")) if (d / "f4.json").exists() else None
    return out


def interp_P(Pd, t):
    """P(r) vector at threshold t, linear in log t between stored thresholds (clamped at the ends)."""
    ks = sorted(float(k) for k in Pd)
    vals = np.array([Pd[next(k for k in Pd if float(k) == x)] for x in ks], float)
    lt = np.log(ks)
    x = math.log(max(min(t, ks[-1]), ks[0]))
    return np.array([np.interp(x, lt, vals[:, j]) for j in range(vals.shape[1])])


# ------------------------------------------------------------------------------------------------ helpers
def cluster_boot_mean(vals, papers, B=B, seed=SEED):
    vals, papers = np.asarray(vals, float), np.asarray(papers)
    up = np.unique(papers)
    idx = {u: np.flatnonzero(papers == u) for u in up}
    rng = np.random.default_rng(seed)
    bs = [vals[np.concatenate([idx[u] for u in rng.choice(up, len(up))])].mean() for _ in range(B)]
    return float(vals.mean()), [ep._q(bs, 0.025, "lower"), ep._q(bs, 0.975, "higher")]


def fmt_r(bs):
    pt = bs["point"]
    r = f"{pt['rstar']:.3f}" if pt["rstar"] is not None else pt["bound"]
    lo, hi = bs["ci95"]
    f = lambda v: ("<0.25" if v == -np.inf else ">1.5" if v == np.inf else f"{v:.3f}")  # noqa: E731
    return f"r* = {r}  95% CI [{f(lo)}, {f(hi)}]  (sum O {pt['O']:.0f})"


def e1(D, subset=None, t=None, O_override=None, P_source="P", power_override=None, groups=None):
    """returns (bootstrap dict, n claims, n without usable P)."""
    famR2 = D["fam"]["F-R2"]
    t = famR2["t_depth"] if t is None else t
    ids = [cid for cid in famR2["discovered"] if subset is None or cid in subset]
    P, O, papers, grp, miss = [], [], [], [], 0
    pwr = power_override or D["power"]
    for cid in ids:
        pw = pwr.get(cid)
        if not pw or not pw.get("ok") or not pw.get("usable"):
            miss += 1
            continue
        P.append(interp_P(pw[P_source], t))
        O.append(float(O_override[cid] if O_override is not None else famR2["discovered"][cid]))
        papers.append(D["claims"][cid]["paper_id"])
        if groups:
            grp.append(groups(cid))
    if not P:
        return None, 0, miss
    bs = ep.bootstrap_rstar(np.array(P), np.array(O), papers, B=B, seed=SEED, groups=grp if groups else None)
    return bs, len(P), miss


def ebh_flags(evals):
    ids = [k for k, v in evals.items() if v is not None]
    rej = ev.ebh([evals[k] for k in ids], Q) if ids else []
    R_ = int(np.sum(rej))
    return {k: bool(r) for k, r in zip(ids, rej)}, (len(ids) / (Q * max(R_, 1)) if ids else None)


def option_e(opt, drop_cohorts=()):
    rows = [r for r in opt["chunks"] if not r["failed"] and r["chunk"].split("|")[0] not in drop_cohorts]
    return float(np.prod([ev.e_mixlr(r["p"], r["n"]) for r in rows])) if rows else None


# ------------------------------------------------------------------------------------------------ main
def analyze(label, claims_run, variants):
    D = load(label)
    L, status = [], {}
    L.append(f"P4 MAIN ANALYSIS - label {label} - claim list {claims_run}")
    f1 = MAIN / "claims" / claims_run / "fig1_tables.txt"
    L += ["", "=== FIG 1 ===", f1.read_text() if f1.exists() else "(fig1_tables.txt missing)"]
    status["Fig1"] = "computed" if f1.exists() else "missing"
    # ---------------- E1 / E2
    L.append("=== FIG 3 ===")
    famR2 = D["fam"]["F-R2"]
    bs, n, miss = e1(D)
    status["E1"] = dict(claims=n, without_P=miss)
    if bs:
        L.append(f"E1 PRIMARY: {fmt_r(bs)}; claims {n} (without usable P_i: {miss}); t = {famR2['t_depth']:.1f} "
                 f"(m {famR2['m']}, R {famR2['discoveries']})")
        L.append(f"   kill / flip: E1 CI includes 1 -> {bs['ci95'][0] <= 1 <= bs['ci95'][1]}")
    grp = lambda cid: "interaction_reported" if D["claims"][cid]["evidence"] == "interaction_reported" else "other"  # noqa: E731
    bs2, n2, _ = e1(D, groups=grp)
    if bs2 and "groups" in bs2:
        for k, v in bs2["groups"].items():
            L.append(f"E2 {k}: {fmt_r(dict(point=v['point'], ci95=v['ci95']))}")
        if "difference" in bs2:
            L.append(f"E2 difference ({bs2['difference']['labels'][0]} - {bs2['difference']['labels'][1]}): 95% CI "
                     f"{bs2['difference']['ci95']} (undefined share {bs2['difference']['share_undefined']:.3f})")
        status["E2"] = "computed"
    # ---------------- E3
    famME = D["fam"]["F-ME"]["discovered"]
    pair = [cid for cid in famR2["discovered"] if cid in famME]
    if pair:
        diffs = [float(famR2["discovered"][c]) - float(famME[c]) for c in pair]
        papers = [D["claims"][c]["paper_id"] for c in pair]
        m_, ci = cluster_boot_mean(diffs, papers)
        L.append(f"E3 paired rates over {len(pair)} claims: O (R2) {cp(sum(famR2['discovered'][c] for c in pair), len(pair))}; "
                 f"Q (ME) {cp(sum(famME[c] for c in pair), len(pair))}; O - Q {m_:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    for key in ("R2", "ME", "M-null"):
        vs = [v[key] for v in D["ver"].values() if key in v]
        if vs:
            cnt = Counter(vs)
            L.append(f"E3 verdicts {key} (n {len(vs)}): " + "; ".join(f"{k} {cp(c, len(vs))}" for k, c in sorted(cnt.items())))
    status["E3"] = dict(paired_claims=len(pair))
    # ---------------- sensitivity analyses
    L.append("=== SENSITIVITY (section 5) ===")
    sens = {}
    ie = {cid for cid, c in D["claims"].items() if c.get("instrument_equivalent")}
    sens["instrument-equivalent subset"] = e1(D, subset=ie)
    # vascular claims without ADNI
    t = famR2["t_depth"]
    Ov, pov = {}, dict(D["power"])
    for cid in famR2["discovered"]:
        c = D["claims"][cid]
        Ov[cid] = famR2["discovered"][cid]
        if "vascular_metabolic" in (c["x_code"], c["y_code"]) and cid in D["power_noadni"]:
            es = [option_e(o, ("ADNI",)) for o in c["ev"]["R2"]["options"]]
            es = [x for x in es if x is not None]
            Ov[cid] = bool(es and min(es) >= t)
            pov[cid] = D["power_noadni"][cid]
    sens["vascular claims without ADNI"] = e1(D, O_override=Ov, power_override=pov)
    # |ME| >= 0.10
    big = {cid for cid, p in D["power"].items() if p.get("me_std") is not None and abs(p["me_std"]) >= 0.10}
    sens["|ME| >= 0.10 SD"] = e1(D, subset=big)
    # primary column only: e of the first (X, Y) option (both scales), e-BH re-run within F-R2
    ep_ = {}
    for cid in famR2["discovered"]:
        opts = D["claims"][cid]["ev"]["R2"]["options"]
        k0 = json.dumps([opts[0]["x"], opts[0]["y"]], default=list)
        es = [o["e"] for o in opts if json.dumps([o["x"], o["y"]], default=list) == k0 and o["e"] is not None]
        ep_[cid] = min(es) if es else None
    disc_p, t_p = ebh_flags(ep_)
    sens["primary column only"] = e1(D, t=t_p, O_override={k: disc_p.get(k, False) for k in famR2["discovered"]},
                                     P_source="P_primary") if t_p else (None, 0, 0)
    # e >= 10
    O10 = {cid: (D["claims"][cid]["ev"]["R2"]["e"] or 0) >= 10 for cid in famR2["discovered"]}
    sens["e >= 10 instead of e-BH depth"] = e1(D, t=10.0, O_override=O10)
    # named group is the larger group
    keep = set()
    for cid in famR2["discovered"]:
        c = D["claims"][cid]
        gs = c.get("group_share") or {}
        if c["form"] == "M-sub" and gs:
            n_ = sum(v["n"] for v in gs.values())
            if sum(v["named_share"] * v["n"] for v in gs.values()) / n_ > 0.5:
                continue
        keep.add(cid)
    sens["excluding M-sub claims whose named group is the larger group"] = e1(D, subset=keep)
    for name, lab in variants.items():
        try:
            Dv = load(lab)
            sens[f"variant {name} ({lab})"] = e1(Dv)
        except FileNotFoundError as e:
            sens[f"variant {name} ({lab})"] = (None, 0, f"missing: {e}")
    for name, (b_, n_, m_) in sens.items():
        L.append(f"  {name}: {fmt_r(b_) if b_ else 'not computed'}; claims {n_} (without P: {m_})")
        status[f"sens: {name}"] = dict(claims=n_, computed=b_ is not None)
    # ---------------- F4
    L.append("=== FIG 4 ===")
    f4 = D["f4"]
    if f4:
        for G in f4["groups"]:
            rows = [r for r in f4["f4a"] if r.get("ok") and r.get("eligible", {}).get(G)]
            if not rows:
                L.append(f"F4a {G}: no eligible claim")
                status[f"F4a {G}"] = dict(claims=0)
                continue
            eg = np.array([r["e_G"][G] for r in rows])          # claims x subsamples (D26.1: larger stratum subsampled)
            ew = np.array([r["e_W"][G] for r in rows])
            pG, pW = np.zeros(len(rows)), np.zeros(len(rows))
            for k in range(ew.shape[1]):                        # D26.7: e-BH per family within each subsample
                dg, _ = ebh_flags({r["claim_id"]: eg[i, k] for i, r in enumerate(rows)})
                dk, _ = ebh_flags({r["claim_id"]: ew[i, k] for i, r in enumerate(rows)})
                pG += np.array([dg[r["claim_id"]] for r in rows], float)
                pW += np.array([dk[r["claim_id"]] for r in rows], float)
            pG /= ew.shape[1]
            pW /= ew.shape[1]
            gap = list(pG - pW)
            papers = [D["claims"][r["claim_id"]]["paper_id"] for r in rows]
            m_, ci = cluster_boot_mean(gap, papers)
            L.append(f"F4a {G}: claims {len(rows)}; power-equalised within-{G} rate {pG.mean():.3f}; NH_White rate "
                     f"{pW.mean():.3f}; gap {m_:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
            status[f"F4a {G}"] = dict(claims=len(rows))
            rb = [r for r in f4["f4b"] if r.get("ok") and G in r.get("e", {})]
            fb, _ = ebh_flags({r["claim_id"]: r["e"][G] for r in rb})
            disc = [r for r in rb if fb.get(r["claim_id"])]
            notrw = [r for r in disc if r["reweight"][G].get("not_reweighted")]
            disc = [r for r in disc if not r["reweight"][G].get("not_reweighted")]
            notrw_eb = [r for r in disc if not r["reweight"][G].get("chunks")]       # A1.2: no chunk reweighted
            disc = [r for r in disc if r["reweight"][G].get("chunks")]
            pers = 0
            for r in disc:
                rw, un = r["reweight"][G]["reweighted"], r["reweight"][G]["unweighted"]
                if rw["b"] is not None and un["b"] is not None and rw["se"]:
                    lo, hi = rw["b"] - 1.96 * rw["se"], rw["b"] + 1.96 * rw["se"]
                    pers += (lo > 0 or hi < 0) and np.sign(rw["b"]) == np.sign(un["b"])
            L.append(f"F4b {G}: claims {len(rb)}; heterogeneity discoveries {cp(len(disc) + len(notrw) + len(notrw_eb), len(rb))} "
                     f"(not reweighted: binary outcomes {len(notrw)}, no chunk reweighted (A1.2) {len(notrw_eb)}); "
                     f"continuous-outcome discoveries persisting after reweighting {cp(pers, len(disc))}")
            status[f"F4b {G}"] = dict(claims=len(rb))
        f4c = f4.get("f4c") or []
        if not f4c:
            L.append("F4c: dropped (tau_choroid_plexus_suvr absent when the run was made)")
            status["F4c"] = "dropped"
        tracers = sorted({tr for r in f4c if r.get("ok") for tr in r.get("by_tracer", {})},
                         key=lambda x: ["PI2620", "MK6240", "AV1451"].index(x) if x in ("PI2620", "MK6240", "AV1451") else 9)
        for tr in tracers:
            for G in f4["groups"]:
                rows = [r for r in f4c if r.get("ok") and G in r["by_tracer"].get(tr, {}).get("e", {})]
                if not rows:
                    continue
                role = rows[0]["by_tracer"][tr]["role"]
                un, _ = ebh_flags({r["claim_id"]: r["by_tracer"][tr]["e"][G] for r in rows})
                ad, _ = ebh_flags({r["claim_id"]: r["by_tracer"][tr]["e_adj"][G] for r in rows})
                d_un = [k for k, v in un.items() if v]
                d_ad = [r for r in rows if ad.get(r["claim_id"])]
                notrw_eb = [r for r in d_ad if not r["by_tracer"][tr]["reweight_adj"][G].get("chunks")]   # A1.2
                d_rw = [r for r in d_ad if r["by_tracer"][tr]["reweight_adj"][G].get("chunks")]
                pers = 0
                for r in d_rw:
                    rw, uw = r["by_tracer"][tr]["reweight_adj"][G]["reweighted"], r["by_tracer"][tr]["reweight_adj"][G]["unweighted"]
                    if rw["b"] is not None and uw["b"] is not None and rw["se"]:
                        lo, hi = rw["b"] - 1.96 * rw["se"], rw["b"] + 1.96 * rw["se"]
                        pers += (lo > 0 or hi < 0) and np.sign(rw["b"]) == np.sign(uw["b"])
                L.append(f"F4c {tr} ({role}) {G}: claims {len(rows)}; heterogeneity discoveries without choroid adjustment "
                         f"{cp(len(d_un), len(rows))}; with adjustment {cp(len(d_ad), len(rows))}; unadjusted discoveries kept "
                         f"after adjustment {cp(sum(ad.get(k, False) for k in d_un), len(d_un))}; adjusted discoveries not "
                         f"reweighted (no chunk reweighted, A1.2) {len(notrw_eb)}; adjusted discoveries persisting "
                         f"after reweighting {cp(pers, len(d_rw))}")
                status[f"F4c {tr} {G}"] = dict(claims=len(rows), role=role)
        L.append(f"A1.2 entropy-balancing failures (chunks left out of the reweighted estimates, all options and groups): "
                 f"F4b {int(sum(r.get('eb_fail', 0) for r in f4['f4b'] if r.get('ok')))}, "
                 f"F4c {int(sum(r.get('eb_fail', 0) for r in (f4.get('f4c') or []) if r.get('ok')))}")
    else:
        status["F4"] = "no f4.json"
    return "\n".join(L) + "\n", status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--claims-run", required=True)
    ap.add_argument("--variant", action="append", default=[], help="name=label")
    ap.add_argument("--sealed", action="store_true")
    a = ap.parse_args()
    variants = dict(v.split("=", 1) for v in a.variant)
    txt, status = analyze(a.label, a.claims_run, variants)
    out = a1dir(a.label) / "analysis.txt"
    if out.exists():
        raise SystemExit(f"{out} exists: SEALED_A1 is written once")
    out.write_text(txt)
    if a.sealed:
        print(f"analysis written (SEALED): {out}")
        print(json.dumps(status, indent=1, default=str))
    else:
        print(txt)


if __name__ == "__main__":
    main()
