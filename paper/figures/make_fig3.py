#!/usr/bin/env python3
"""Fig 3 | Claimed modifications point the right way but behave as a fraction of their main effects, in cohorts the
abstracts did not name. v2 (2026-11-25): every panel heading states its finding; c shows every claim's pooled estimate
(display of existing estimates, figdata_claims.json; no new statistic). Main text = ensemble_v1 (A3).
Numbers from figdata.json. The provenance of each panel is in the authors' internal notes."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle4 as ps  # noqa: E402

ps.apply()
J = json.load(open(HERE / "figdata.json"))
A = J["analysis"]["ensemble"]
RC = J["rcurve"]["ensemble"]
PB = J["phB"]["ensemble"]
CL = json.load(open(HERE / "figdata_claims.json"))["ensemble"]
MX1 = json.load(open(HERE.parents[1] / "results/posthoc/MX_ens/mx.json"))["mx1"]   # R1 (plan MX-1)
RS1 = json.load(open(HERE.parents[1] / "results/posthoc/RS/rs.json"))["RS-1"]     # R1-detected claims by R2 verdict (plan RS-1)
MG1 = json.load(open(HERE.parents[1] / "results/posthoc/MG/mg.json"))["MG-1"]     # |modification| against |main effect| (plan MG-1)
SRC = ps.Source("Fig3")
FAM = {"sex": "Sex", "apoe4": "APOE ε4", "amyloid": "Amyloid status", "clinical_stage": "Clinical stage",
       "age": "Age", "race_ethnicity": "Race / ethnicity", "education_reserve": "Education / reserve"}


def seg(ax, y, parts, height=0.6, bold=True, size=5.8):
    left, edges = 0.0, []
    for p, c, lab in parts:
        ax.barh(y, p, left=left, height=height, color=c, edgecolor=ps.WHITE, linewidth=0.6)
        if lab:
            ax.text(left + p / 2, y, lab, ha="center", va="center", fontsize=size, color=ps.on(c), fontweight="bold" if bold else "normal")
        edges.append((left, left + p))
        left += p
    return edges


# ------------------------------------------------------------------------------------------------ a: verdicts
def panel_a(F, x0, y0):
    """v4b: a middle row adds the prespecified R1 reading (the effect within the named group; plan MX-1), which has no
    equivalence verdict, so its bar is replicated / not replicated."""
    DY = 0.50                        # 2026-12-13: room for the split of the named-group detections (plan RS-1)
    AH, Y0, Y1 = 55.1 + 8.21 * DY, -0.62, 6.09 + DY   # 8.21 mm per row unit, as before; room for five robustness rows
    ax = F.ax(x0 + 16.0, y0 + 10.0, 41.0, AH)
    ax.set_xlim(0, 1)
    ax.set_ylim(Y1, Y0)
    ax.axis("off")
    rows = []
    YR = {"R2": 0.0, "R1": 0.95, "ME": 2.04 + DY}
    YS, HS = 1.60, 0.36              # the split bar: modification verdicts of the claims with R1 detected
    r1 = MX1
    e = seg(ax, YR["R1"], [(r1["R"] / r1["n"], ps.NAIVE, ""), (1 - r1["R"] / r1["n"], ps.G4, f"not detected {r1['n'] - r1['R']}")])
    ax.text(e[0][1] / 2, YR["R1"], f"{r1['R']} of {r1['n']} ({100 * r1['R'] / r1['n']:.0f}%)", ha="center", va="center", fontsize=5.8,
            color=ps.WHITE, fontweight="bold")
    rows.append(dict(reading="R1", verdict="replicated", k=r1["R"], n=r1["n"], p=r1["R"] / r1["n"]))
    sp = RS1["R1_by_R2"]
    assert RS1["n"] == r1["n"] and RS1["R1"] == r1["R"] == sum(sp.values())
    nS = RS1["R1"]
    es = seg(ax, YS, [(sp["replicated"] / nS, ps.MOD, ""), (sp["bounded_small"] / nS, ps.tint(ps.MOD, 0.6), f"{sp['bounded_small']}"),
                      (sp["inconclusive"] / nS, ps.G4, f"{sp['inconclusive']}")], height=HS, size=5.6)
    for xa, xb in ((0.0, 0.0), (e[0][1], 1.0)):          # the detected segment opens into the bar below
        ax.plot([xa, xb], [YR["R1"] + 0.3, YS - HS / 2], color=ps.G2, lw=0.4, zorder=1, clip_on=False)
    xm = es[0][1] / 2
    ax.plot([xm, xm, xm + 0.035], [YS + HS / 2, YS + 0.42, YS + 0.42], color=ps.INK, lw=0.45, clip_on=False)
    ax.text(xm + 0.045, YS + 0.42, f"{sp['replicated']} of {nS} replicated", ha="left", va="center", fontsize=5.6, color=ps.MOD,
            fontweight="bold")
    for k in ("replicated", "bounded_small", "inconclusive"):
        rows.append(dict(reading="R2 where R1 is detected", verdict=k, k=sp[k], n=nS, p=sp[k] / nS))
    for key, col in (("R2", ps.MOD), ("ME", ps.ME)):
        V = A["V_pair"][key]
        n = V["replicated"]["n"]
        yy = YR[key]
        # 2026-12-14: counts in the segments, as in the bar of the 96 claims (a share of 31% stood above a count of 31)
        parts = [(V["replicated"]["p"], col, ""), (V["bounded_small"]["p"], ps.tint(col, 0.6), f"{V['bounded_small']['k']}"),
                 (V["inconclusive"]["p"], ps.G4, f"{V['inconclusive']['k']}")]
        e = seg(ax, yy, parts)
        if key == "ME":
            ax.text(e[0][1] / 2, yy, f"{V['replicated']['k']} of {n} ({100 * V['replicated']['p']:.0f}%)", ha="center", va="center",
                    fontsize=5.8, color=ps.WHITE, fontweight="bold")
        else:
            xm = e[0][1] / 2
            ax.plot([xm, xm, xm + 0.035], [yy - 0.3, yy - 0.5, yy - 0.5], color=ps.INK, lw=0.45, clip_on=False)
            ax.text(xm + 0.045, yy - 0.5, f"{V['replicated']['k']} of {n} ({100 * V['replicated']['p']:.0f}%)", ha="left", va="center",
                    fontsize=5.8, color=ps.MOD, fontweight="bold")
        for k, v in V.items():
            rows.append(dict(reading=key, verdict=k, **v))
    # paired difference (modification minus main effect) under alternative units and thresholds (plan RB; Supplementary Table 5)
    RB = json.load(open(ps.P4 / "results/posthoc/RB_ens/rb.json"))
    rb_rows = [("ALL", "All claims"), ("THR10", "e ≥ 10 for both"), ("TEST", "Distinct tests"),
               ("STATED", "ME in abstract"), ("AUDIT", "Audited tests")]
    # plan MA: tests that two annotators judged to test the claim (strict or related), confirmed source cohorts removed
    RB = dict(RB, AUDIT=json.load(open(ps.P4 / "results/posthoc/MA_ens/ma.json"))["A3"][
        "(ii) strict + related (decision set), source-cleaned"])
    SH = 8.21 * DY
    F.text(x0 + 16.0, y0 + 35.4 + SH, "Modification − main effect, points (95% CI)", fontsize=5.6, color=ps.INK2)
    FH = 12.6
    fa = F.ax(x0 + 16.0, y0 + 38.4 + SH, 41.0, FH)
    rb_out = []
    for i, (k, lab) in enumerate(rb_rows):
        r_ = RB[k]
        fa.plot([100 * r_["ci"][0], 100 * r_["ci"][1]], [i, i], color=ps.INK, lw=1.0, solid_capstyle="butt", zorder=2)
        fa.plot(100 * r_["diff"], i, "o" if k == "ALL" else "o", ms=3.6 if k == "ALL" else 3.0, color=ps.MOD if k == "ALL" else ps.INK,
                mec=ps.WHITE, mew=0.3, zorder=3)
        fa.text(100 * r_["ci"][1] + 2.0, i, f"{r_['O']} vs {r_['Q']} of {r_['n']}", fontsize=5.2, ha="left", va="center", color=ps.INK2)
        F.text(x0 + 14.6, y0 + 38.4 + SH + FH * (i + 0.5) / len(rb_rows), lab, fontsize=5.4, ha="right", va="center")
        rb_out.append(dict(claim_set=lab, claims=r_["n"], modifications_replicated=r_["O"], main_effects_detected=r_["Q"],
                           difference=r_["diff"], ci_lo=r_["ci"][0], ci_hi=r_["ci"][1]))
    fa.axvline(0, color=ps.G2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    fa.set_ylim(len(rb_rows) - 0.5, -0.5)
    fa.set_xlim(-72, 12)
    fa.set_yticks([])
    fa.spines["left"].set_visible(False)
    fa.set_xticks([-60, -40, -20, 0])
    fa.set_xticklabels(["−60", "−40", "−20", "0"])
    fa.tick_params(axis="x", labelsize=5.6, pad=1.5)
    SRC.add("a_robustness", pd.DataFrame(rb_out))
    Vn = A["V_M-null"]
    nn = Vn["inconclusive"]["n"]
    tot = float(nn)                      # the one untestable claim is the pale end segment
    yn = 5.46 + DY
    e = seg(ax, yn, [(Vn["no_modification_supported"]["k"] / tot, ps.G1, f"supported {100 * Vn['no_modification_supported']['p']:.0f}%"),
                     (Vn["modification_found"]["k"] / tot, ps.MOD, ""),
                     (Vn["inconclusive"]["k"] / tot, ps.G4, f"inconclusive {100 * Vn['inconclusive']['p']:.0f}%"),
                     (Vn["untestable"]["k"] / tot, ps.G5, "")], bold=False, size=5.6)
    xm = (e[1][0] + e[1][1]) / 2
    ax.plot([xm, xm, xm + 0.035], [yn - 0.3, yn - 0.5, yn - 0.5], color=ps.INK, lw=0.45, clip_on=False)
    ax.text(xm + 0.045, yn - 0.5, f"contradicted {100 * Vn['modification_found']['p']:.0f}%", ha="left", va="center", fontsize=5.6)
    for yy, lab in ((0, "Claimed\nmodification"), (YR["R1"], "Effect in the\nnamed group"), (YR["ME"], "Its own\nmain effect"),
                    (yn, "Claimed no\nmodification")):
        F.fig.text((x0 + 14.6) / F.w, 1 - (y0 + 10.0 + AH * (yy - Y0) / (Y1 - Y0)) / F.h, lab, ha="right", va="center", fontsize=6.0,
                   linespacing=1.05)
    F.fig.text((x0 + 14.6) / F.w, 1 - (y0 + 10.0 + AH * (YS - Y0) / (Y1 - Y0)) / F.h, "Modification in\nthose 96 claims", ha="right",
               va="center", fontsize=5.6, linespacing=1.05, color=ps.INK2)
    ax.text(1.0, yn - 0.5, f"n = {nn}", ha="right", va="center", fontsize=5.6, color=ps.INK2)
    F.key(x0 + 16.0, y0 + 7.3, [("box", ps.MOD, ""), ("box", ps.NAIVE, ""), ("box", ps.ME, "discovered"), ("box", ps.tint(ps.MOD, 0.6), ""),
                                 ("box", ps.tint(ps.ME, 0.6), "bounded small"), ("box", ps.G4, "inconclusive")], gap=1.2, size=5.6, plain=True)
    SRC.add("a", pd.DataFrame(rows))
    SRC.add("a_no_modification", pd.DataFrame([dict(verdict=k, **v) for k, v in Vn.items()]))


# ------------------------------------------------------------------------------------------------ b: implied size
def panel_b(F, x0, y0, xoff=11.0, w=46.0):
    ax = F.ax(x0 + xoff, y0 + 10.0, w, 36.0)
    r, P = np.array(RC["r"]), np.array(RC["sumP"])
    O = RC["sumO"]
    e1 = A["E1"]
    # 95% CI: resolved part (0.25 to upper limit) solid; below the grid (< 0.25, lower limit not resolved) paler
    ax.axvspan(0.25, e1["hi"], color=ps.tint(ps.MOD, 0.88), lw=0, zorder=0)
    ax.axvspan(0.0, 0.25, color=ps.tint(ps.MOD, 0.95), lw=0, zorder=0)
    ps.grid(ax, "y")
    ax.plot(r, P, "-o", color=ps.MOD, ms=4.0, lw=1.5, mec=ps.WHITE, mew=0.4, zorder=3)
    ax.axhline(O, color=ps.INK, lw=1.0, zorder=2)
    ax.text(1.53, O + 3, f"observed: {O:.0f}", fontsize=5.6, ha="right", va="bottom")
    i1, i5 = list(r).index(1.0), list(r).index(0.5)
    ax.plot([1.0, 1.0], [0, P[i1]], color=ps.G2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.text(1.03, P[i1] - 5, f"{P[i1]:.0f} expected if as\nlarge as main effect", fontsize=5.6, va="top", ha="left", linespacing=1.1)
    ax.text(0.55, P[i5] - 2, f"{P[i5]:.0f} if half as large", fontsize=5.6, va="top", ha="left")
    ax.plot(e1["r"], O, "o", ms=5.0, color=ps.MOD, mec=ps.INK, mew=0.7, zorder=5)
    ax.plot([e1["r"], e1["r"]], [O + 4.5, 66], color=ps.INK, lw=0.5, zorder=4)
    ax.text(0.05, 77, f"implied size r* = {e1['r']:.2f}", fontsize=6.2, va="bottom", ha="left", color=ps.MOD, fontweight="bold")
    ax.text(0.05, 68.5, f"95% CI <0.25 to {e1['hi']:.2f}", fontsize=5.8, va="bottom", ha="left")
    ax.set_xlim(0, 1.55)
    ax.set_xticks([0, 0.25, 0.5, 1.0, 1.5])
    ax.set_xticklabels(["0", "0.25", "0.5", "1", "1.5"])
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel(f"Replications (of {RC['n']} claims)")
    ax.set_xlabel("Assumed size of the modifications, r\n(× the claim’s own main effect)", linespacing=1.1)
    b2 = PB["B2_numeric"]
    ax2 = F.ax(x0 + xoff, y0 + 56.4, w, 2.6)
    ax2.set_xlim(0, 1.55)
    ax2.set_ylim(-1, 1)
    ax2.axis("off")
    ps.pt(ax2, b2["r_direct"], 0, max(b2["ci"][0], 0.0), b2["ci"][1], c=ps.MOD, horiz=True, ms=3.4)
    if b2["ci"][0] < 0:   # interval continues below the axis: arrow at the left edge instead of a cut-off bar
        ax2.annotate("", xy=(-0.035, 0), xytext=(0.03, 0), annotation_clip=False,
                     arrowprops=dict(arrowstyle="-|>", lw=0.7, color=ps.MOD, mutation_scale=5, shrinkA=0, shrinkB=0))
    ax2.text(b2["ci"][1] + 0.05, 0, f"direct estimate {b2['r_direct']:.2f} (95% CI {b2['ci'][0]:.2f} to {b2['ci'][1]:.2f})".replace("-", "−"),
             fontsize=5.6, va="center", ha="left")
    F.key(x0 + xoff, y0 + 7.3, [("line", ps.MOD, "expected"), ("line", ps.INK, "observed")], gap=2.2, size=5.6)
    SRC.add("d", pd.DataFrame(dict(r=r, expected_sum_P=P, observed=O, claims=RC["n"], e_BH_depth=RC["t"])))
    SRC.add("d_direct", pd.DataFrame([b2]))


# ------------------------------------------------------------------------------------------------ c: every claim
def panel_c(F, x0, y0):
    """v4: every claim as one point, its modification against its own main effect (both pooled, standardized and oriented
    in the claimed direction; the same estimates as before, figdata_claims.json, no new statistic). If the claims were
    right the points would follow the diagonal. 2026-12-14 (plan MG-1): both diagonals are drawn, so that the points between
    them are the claims whose modification estimate is smaller in absolute size than the main-effect estimate; the line of
    the implied size is no longer drawn here (it is not a fit to these points; panel b)."""
    ax = F.ax(x0 + 10.5, y0 + 14.2, 32.5, 38.5)
    rows = [r for r in CL["rows"] if not r["binary"] and r["r2"] is not None and r["me"] is not None]
    xl, yl = (-0.42, 0.56), (-0.66, 0.70)
    ax.axhspan(-0.15, 0.15, color=ps.G5, lw=0, zorder=0)
    ax.axhline(0, color=ps.G3, lw=0.5, zorder=1)
    ax.axvline(0, color=ps.G3, lw=0.5, zorder=1)
    b2 = PB["B2_numeric"]
    xs = np.array([0.0, xl[1]])
    xd = np.array([xl[0], xl[1]])
    for sgn in (1, -1):                                    # |modification| = |main effect|
        ax.plot(xd, sgn * xd, color=ps.G1, lw=0.8, ls=(0, (3, 2)), zorder=2)
    out = []
    for r in rows:
        x, y = r["me"][0], r["r2"][0]
        c = ps.FAMC[r["family"]]
        ax.plot(x, np.clip(y, *yl), "o", ms=2.6, mfc=c, mec=ps.WHITE, mew=0.25, alpha=0.92, zorder=3)
        if r["discovered"]:
            ax.plot(x, y, "o", ms=4.8, mfc="none", mec=ps.INK, mew=0.8, zorder=6)
        out.append(dict(claim_id=r["claim_id"], pmid=r["pmid"], family=r["family"], main_effect=x, modification=y, main_effect_detected=r["verdict_me"] == "replicated", replicated=bool(r["discovered"]),
                        modification_smaller_in_absolute_size=bool(abs(y) < abs(x))))
    sm = MG1["sets"]["a all numeric (Fig. 3c)"]
    assert (sum(o["modification_smaller_in_absolute_size"] for o in out), len(out)) == (sm["smaller"], sm["n"])   # plan MG-1
    # the claim of Fig. 1a (APOE e4 and amyloid, stronger in women; PMID 35598071)
    ex = next(r for r in rows if r["claim_id"] == "a01153_c4")
    exx, exy = ex["me"][0], ex["r2"][0]
    ax.plot(exx, exy, "s", ms=4.6, mfc="none", mec=ps.INK, mew=0.7, zorder=7)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xticks([-0.25, 0, 0.25, 0.5])
    ax.set_xticklabels(["−0.25", "0", "0.25", "0.5"])
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_yticklabels(["−0.5", "0", "0.5"])
    ax.set_xlabel("Main effect of the claim (s.d.)")
    ax.set_ylabel("Claimed modification (s.d.)")
    xe = xl[1] + 0.025
    ax.text(xe, xl[1], "= main effect", fontsize=5.6, ha="left", va="center", color=ps.INK2, clip_on=False)
    ax.text(xl[1], -0.625, "= −main effect", fontsize=5.6, ha="right", va="center", color=ps.INK2)
    d1, d2 = PB["B1_me"], PB["B1_r2"]
    F.text(x0 + 10.5, y0 + 59.8, f"In the claimed direction (all {d2['n']} claims):\n{100 * d1['share']:.0f}% of main effects, {100 * d2['share']:.0f}% of modifications",
           fontsize=5.6, color=ps.INK2, linespacing=1.2)
    k1 = [("dot", ps.FAMC[f], lab) for f, lab in (("amyloid", "Amyloid"), ("sex", "Sex"), ("clinical_stage", "Stage"), ("apoe4", "APOE ε4"),
                                                  ("age", "Age"))]
    k2 = [("dot", ps.FAMC[f], lab) for f, lab in (("education_reserve", "Education"), ("race_ethnicity", "Race / ethnicity"))]
    k2.append(("open", ps.INK, "replicated"))
    F.key(x0 + 10.5, y0 + 7.4, k1, gap=1.5, size=5.6, plain=True)      # clear of the key of panel a
    F.key(x0 + 10.5, y0 + 10.3, k2, gap=1.5, size=5.6, plain=True)
    SRC.add("b", pd.DataFrame(out))
    SRC.add("b_magnitude", pd.DataFrame([dict(claim_set=k, **{kk: (vv if not isinstance(vv, list) else "/".join(f"{z:.3f}" for z in vv))
                                                              for kk, vv in v.items()}) for k, v in MG1["sets"].items()]))
    SRC.add("b_direction", pd.DataFrame([dict(reading=k, **{kk: vv for kk, vv in PB[k].items() if kk != "boot_ci"}, lo=PB[k]["boot_ci"][0],
                                              hi=PB[k]["boot_ci"][1]) for k in ("B1_r2", "B1_me")]))


# ------------------------------------------------------------------------------------------------ d, e: where
def expected_bars(ax, items, xmax, col_x):
    """Rows of: expected replications if r = 1 (bar), if r = 0.5 (tick), observed (dot)."""
    for i, (p1, p05, o, right, *col) in enumerate(items):
        c = col[0] if col else ps.MOD
        ax.barh(i, p1, height=0.70, color=ps.tint(c, 0.45), edgecolor="none", zorder=2)
        ax.plot([p05, p05], [i - 0.35, i + 0.35], color=c, lw=1.5, zorder=3, solid_capstyle="butt")
        ax.plot(o, i, "o", ms=4.4, mfc=ps.INK, mec=ps.WHITE, mew=0.5, zorder=4, clip_on=False)
        ax.text(col_x, i, right, va="center", ha="left", fontsize=5.6)
    ax.set_xlim(0, xmax)
    ps.grid(ax, "x")


def panel_d(F, x0, y0):
    ax = F.ax(x0 + 16.0, y0 + 13.0, 41.0, 11.5)      # bars start and end with those of panel a
    rc = RC["evidence"]
    items, rows = [], []
    for k, lab2 in (("E2_ir", "interaction_reported"), ("E2_other", "other")):
        d, e = A[k], rc[lab2]
        rs = "< 0.25" if d["r_censored"] else f"{d['r']:.2f}"
        items.append((e["P"][3], e["P"][1], e["O"], f"{e['O']} of {e['n']}",
                      ps.EVC["interaction_reported"] if lab2 == "interaction_reported" else ps.EVC["interaction_methods_only"]))
        rows.append(dict(evidence=lab2, **d, observed=e["O"], claims=e["n"], expected_r1=e["P"][3], expected_r05=e["P"][1], r_star=rs))
    expected_bars(ax, items, 50, 52.5)
    ps.cats(ax, ["Interaction test\nreported", "Other\nevidence"], axis="y", pad=0.62, linespacing=1.05)
    ax.tick_params(axis="y", pad=4.0)
    ax.set_xticks([0, 25, 50])
    ax.set_xlabel("Replications")
    ax.text(52.5, -0.95, "replicated", fontsize=5.6, ha="left", va="center", color=ps.INK2)
    for i, r_ in enumerate(rows):
        ax.text(66.5, i, r_["r_star"], fontsize=5.6, ha="left", va="center")
    ax.text(66.5, -0.95, "implied size r*", fontsize=5.6, ha="left", va="center", color=ps.INK2)
    F.key(x0 + 4.4, y0 + 7.6, [("box", ps.G3, "expected if as large as main effect"), ("tick", ps.G1, "if half as large"),
                                ("dot", ps.INK, "observed")], gap=1.8, size=5.6, plain=True)
    SRC.add("f", pd.DataFrame(rows))


def panel_src(F, x0, y0):
    """c (2026-12-14, plan OE, results/posthoc/OE/oe.json; no new statistic): the interaction relative to the main effect
    in the source papers and in the cohort tests of the same claims, median with 95% CI, for all claims with both
    estimates, the audited tests judged strict or related, the modifiers that compare two groups, and without the sign."""
    OE = json.load(open(ps.P4 / "results/posthoc/OE/oe.json"))["J"]
    # 2026-12-14: "two groups" is defined in the cohort test (some source models treated the modifier as continuous)
    items = [("Both ratios available", OE["O1"]), ("Strict or related", OE["O4"]["strict_or_related"]["O1"]),
             ("Two groups in test", OE["O9"]["b_binary"]), ("Without sign", OE["O9"]["a_unsigned"])]
    # 2026-12-14 (layout): right edge 171.25 mm, between the right edges of the axes of e (171.0) and g (171.5); top and
    # bottom as the axes of b (14.8 to 53.3 mm); the row labels keep their distance from the note '= main effect' of b
    AH = 38.5
    ax = F.ax(x0 + 20.0, y0 + 14.2, 31.25, AH)
    u = len(items) / AH              # rows per mm: the label and its count keep their spacing in mm (0.9 and 2.025 mm)
    ax.axvline(1.0, color=ps.G2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0.0, color=ps.G3, lw=0.5, zorder=1)
    rows = []
    for i, (lab, d) in enumerate(items):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=ps.ZEBRA, lw=0, zorder=0)
        ps.pt(ax, d["median_rho_orig"], i - 0.17, d["ci_rho_orig"][0], d["ci_rho_orig"][1], c=ps.INK, horiz=True, ms=3.2)
        ps.pt(ax, d["median_rho_rep"], i + 0.17, d["ci_rho_rep"][0], d["ci_rho_rep"][1], c=ps.MOD, horiz=True, ms=3.2)
        ax.text(-0.04, i - 0.9 * u, lab, transform=ax.get_yaxis_transform(), fontsize=5.6, ha="right", va="center")
        ax.text(-0.04, i + 2.025 * u, f"{d['n']} claims", transform=ax.get_yaxis_transform(), fontsize=5.0, ha="right", va="center", color=ps.INK2)
        rows.append(dict(claims=lab, n=d["n"], papers=d["papers"], median_in_papers=d["median_rho_orig"], papers_lo=d["ci_rho_orig"][0],
                         papers_hi=d["ci_rho_orig"][1], median_in_cohort_tests=d["median_rho_rep"], tests_lo=d["ci_rho_rep"][0],
                         tests_hi=d["ci_rho_rep"][1]))
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlim(-0.1, 2.0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
    ax.set_xlabel("Interaction relative to\nits main effect", linespacing=1.1)
    ax.text(1.0, -0.5 - 1.65 * u, "= main effect", fontsize=5.6, ha="center", va="center", color=ps.INK2)   # 1.65 mm above the axes, as before
    F.key(x0 + 4.4, y0 + 7.4, [("dot", ps.INK, "source papers"), ("dot", ps.MOD, "cohort tests")], gap=2.2, size=5.6)
    SRC.add("c", pd.DataFrame(rows))


def panel_e(F, x0, y0):
    ax = F.ax(x0 + 16.0, y0 + 9.0, 41.0, 39.0)       # bars start and end with those of panel a
    B3 = PB["B3"]
    fams = sorted(B3, key=lambda f: -B3[f]["P1"])
    items = [(B3[f]["P1"], B3[f]["P05"], B3[f]["O"], f"{B3[f]['O']} of {B3[f]['n']}", ps.FAMC[f]) for f in fams]
    expected_bars(ax, items, 20, 21.0)
    two = {"Education / reserve": "Education /\nreserve", "Race / ethnicity": "Race /\nethnicity"}      # labels fit the column of a
    ps.cats(ax, [two.get(FAM[f], FAM[f]) for f in fams], axis="y", pad=0.62, linespacing=1.05)
    ax.tick_params(axis="y", pad=4.0)
    ax.set_xticks([0, 10, 20])
    ax.set_xlabel("Replications")
    # 2026-12-14: the claims bounded small are no longer listed here; Fig. 4a shows the verdicts by modifier family
    ax.text(21.0, -0.95, "replicated", fontsize=5.6, ha="left", va="center", color=ps.INK2)
    SRC.add("e", pd.DataFrame([dict(family=f, **{k: (v if not isinstance(v, list) else "/".join(map(str, v))) for k, v in B3[f].items()})
                               for f in fams]))


# ------------------------------------------------------------------------------------------------ g: who read the claims
def rstar_mark(ax, d, y, m, big=False):
    """r* with its 95% CI; a lower limit below the simulated range (< 0.25) is drawn as an arrow left of the marker."""
    lo = min(0.25, d["r"]) - 0.07 if d["lo_censored"] else d["lo"]
    ax.plot([lo, d["hi"]], [y, y], color=ps.MOD, lw=1.3, solid_capstyle="butt" if d["lo_censored"] else "round", zorder=2)
    if d["lo_censored"]:
        ax.plot(lo, y, "<", ms=3.2, color=ps.MOD, mec="none", zorder=2)
    ax.plot(d["r"], y, m, ms=5.2 if big else 4.2, color=ps.MOD, mec=ps.WHITE, mew=0.4, zorder=3)


def panel_g(F, x0, y0):
    """v5 (2026-12-08): the two headline results under each reader of the abstracts. Left, the share of claimed
    modifications that replicated and of paired main effects that were detected (Clopper-Pearson 95% CIs, from the same
    verdict tables as panel a); right, the implied size. Marker shapes are those of the readers in Fig. 1a,e."""
    # 2026-12-14: the ensemble, then the three models of the design in the order of Fig. 1a; no single model is labeled
    readers = [("ensemble", "Ensemble (main text)", "o"), ("relay", "Claude Opus 5.5", "D"), ("gemma", "Gemma 4", "^"),
               ("q38", "Qwen3.8", "s"), ("q4", "Qwen4", "v"), ("gem4", "Gemini 4 Carbon", "p"), ("gpt6", "GPT 6.2 Sol", "h")]
    AH = 20.9                       # seven readers (plan NM added Qwen4, plan NF Gemini 4 and GPT 6; 2026-12-11)
    # the models added after the results were unsealed are set apart by a gap and a rule
    ys = [0, 1, 2, 3, 4.6, 5.6, 6.6]
    SEP = 3.8
    a1 = F.ax(x0 + 31.5, y0 + 12.6, 27.0, AH)
    a2 = F.ax(x0 + 62.5, y0 + 12.6, 23.0, AH)
    out = []
    for (key, name, m), y in zip(readers, ys):
        An = J["analysis"][key]
        r2_, me_ = An["V_pair"]["R2"]["replicated"], An["V_pair"]["ME"]["replicated"]
        for v, col in ((r2_, ps.MOD), (me_, ps.ME)):
            a1.plot([100 * v["lo"], 100 * v["hi"]], [y, y], color=col, lw=1.3, solid_capstyle="round", zorder=2)
            a1.plot(100 * v["p"], y, m, ms=4.6 if key == "ensemble" else 4.0, color=col, mec=ps.WHITE, mew=0.4, zorder=3)
        a1.text(100 * me_["lo"] - 3.0, y, f"{r2_['k']} vs {me_['k']} of {r2_['n']}", fontsize=5.0, ha="right", va="center",
                color=ps.INK2)
        rstar_mark(a2, An["E1"], y, m, big=key == "ensemble")
        out.append(dict(reader=name, claims=r2_["n"], modifications_replicated=r2_["k"], share_modifications=r2_["p"],
                        mod_lo=r2_["lo"], mod_hi=r2_["hi"], main_effects_detected=me_["k"], share_main_effects=me_["p"],
                        me_lo=me_["lo"], me_hi=me_["hi"], r_star=An["E1"]["r"], r_lo=An["E1"]["lo"], r_hi=An["E1"]["hi"],
                        r_lo_censored=An["E1"]["lo_censored"], claims_simulated=An["E1"]["claims"]))
    for a in (a1, a2):
        ps.bands(a, ys, half=0.5)
        ps.grid(a, "x")
        a.axhline(SEP, color=ps.G2, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
        a.set_ylim(ys[-1] + 0.5, -0.5)
        a.set_yticks(ys)
        a.tick_params(axis="y", length=0, pad=2.5)
    a1.set_yticklabels([n for _, n, _ in readers], fontsize=5.6)
    a1.text(-0.02, SEP, "further models", transform=a1.get_yaxis_transform(), fontsize=5.0, ha="right",
            va="center", color=ps.INK2, style="italic", bbox=dict(fc=ps.WHITE, ec="none", pad=0.3), clip_on=False)
    a2.set_yticklabels([])
    a1.set_xlim(-3, 66)
    a1.set_xticks([0, 25, 50])
    a1.set_xlabel("Claims (%)")
    a2.axvline(1.0, color=ps.G2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a2.set_xlim(0, 1.1)
    a2.set_xticks([0, 0.5, 1.0])
    a2.set_xticklabels(["0", "0.5", "1"])
    a2.set_xlabel("Implied size r*")
    a2.text(1.09, -0.95, "= main effect", fontsize=5.4, ha="right", va="center", color=ps.INK2, clip_on=False)
    F.key(x0 + 4.4, y0 + 7.6, [("dot", ps.MOD, "modification replicated"), ("dot", ps.ME, "its main effect detected")], gap=2.2, size=5.6)
    SRC.add("g", pd.DataFrame(out))  # panel g since 2026-12-13 (cited after the analysis choices)


# ------------------------------------------------------------------------------------------------ f: analysis choices
def panel_f(F, x0, y0):
    S = A["sens"]
    # The uncorrected claim lists exist for the single-model annotations only (the ensemble was built from the corrected
    # lists), so that prespecified sensitivity analysis is drawn for the annotation it was specified for (Qwen3.8).
    S_Q = J["analysis"]["q38"]["sens"]
    items = [("variant proxy", "Proxy measures allowed", "o"), ("variant modelbased", "Model-based variance", "o"),
             ("variant adjusted", "Adjusted for age, sex, education", "o"),
             ("instrument-equivalent subset", "Equivalent instruments", "o"),
             ("|ME| >= 0.10 SD", "Main effect ≥ 0.10 s.d.", "o"), ("primary column only", "First measure only", "o"),
             ("e >= 10 instead of e-BH depth", "Fixed threshold, e ≥ 10", "o"),
             ("excluding M-sub claims whose named group is the larger group", "Named group not the larger", "o"),
             ("vascular claims without ADNI", "Vascular claims without ADNI", "o"),
             (("q38", "variant annotation_r1"), "Uncorrected claim lists (Qwen3.8)", "s")]
    AH = 3.6 * len(items)
    ax = F.ax(x0 + 40.5, y0 + 9.0, 44.5, AH)
    ticks, labels, out = [], [], []
    for y, (key, name, m) in enumerate(items):
        d = S_Q[next(x for x in S_Q if x.startswith(key[1]))] if isinstance(key, tuple) else S[next(x for x in S if x.startswith(key))]
        rstar_mark(ax, d, y, m)
        ticks.append(y)
        labels.append(name)
        out.append(dict(analysis=name, **d))
    ps.bands(ax, ticks, half=0.5)
    ps.grid(ax, "x")
    ax.axvline(1.0, color=ps.G2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(1.09, -0.95, "= main effect", fontsize=5.4, ha="right", va="center", color=ps.INK2, clip_on=False)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=5.6)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Implied size r* (95% CI)")
    SRC.add("e", pd.DataFrame(out))


def main():
    F = ps.Fig(166.0)
    r2 = 71.0
    F.label("a", 0.0, 0.0, "6 of 281 interactions replicated", sub="beside the effect in the named group and the main effect")
    panel_a(F, 0.0, 0.6)
    # 2026-12-14 (second pass): the scatter (function panel_c) is panel b, cited first in the text (the estimates, before
    # any discovery threshold), and the curve (function panel_b) is panel c
    sm = MG1["sets"]["a all numeric (Fig. 3c)"]
    F.label("b", 62.0, 0.0, f"Modification estimate smaller in {100 * sm['share']:.0f}%",
            sub=f"of {sm['n']} pairs, in absolute size: left and right sectors")
    panel_c(F, 62.0, 0.6)
    # 2026-12-14 (third pass): c = the same ratio in the source papers and in the cohort tests (plan OE), d = the curve
    # (function panel_b, now in the left column), f = evidence in the abstract (function panel_d), e = sensitivity analyses (function panel_f); e is drawn first so that the Source Data sheets follow the letters. The panel by modifier
    # family (function panel_e) is no longer drawn; its numbers are in Supplementary Note 4 and the verdicts in Fig. 4a.
    F.label("c", 120.0, 0.0, "Higher ratios in source papers", sub="median interaction / main effect (95% CI)")
    panel_src(F, 120.0, 0.6)
    # 2026-12-14 (fourth pass): letters follow the rows of the lower block, d e / f g
    F.label("d", 0.0, r2, "Replications match a common size of 0.3", sub="expected and observed replications, at the observed threshold")
    panel_b(F, 0.0, r2 + 0.6, xoff=16.0, w=58.0)
    F.label("e", 86.0, r2, "Implied sizes across sensitivity analyses", sub="reference value of 1 for equal magnitudes")
    panel_f(F, 86.0, r2 + 0.6)
    F.label("f", 0.0, r2 + 62.0, "Replication by evidence in the abstract",
            sub="274 claims with a power curve, ensemble analysis")
    panel_d(F, 4.0, r2 + 62.6)          # 2026-12-14 (layout): the panel 4 mm in from the margin, its letter stays at 0
    # 2026-12-13: the analysis choices (f) stand above the models (g), the order in which the text cites them
    F.label("g", 86.0, r2 + 53.5, "Different test lists yield similar implied sizes", sub="36 of 669 tests appeared on all six single-model lists")
    panel_g(F, 86.0, r2 + 54.1)
    ps.save(F, "Fig3")
    SRC.save()


if __name__ == "__main__":
    main()
