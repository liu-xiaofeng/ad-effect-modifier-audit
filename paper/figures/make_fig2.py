#!/usr/bin/env python3
"""Fig 2 | The test instrument and what it returns.
v4 (2026-12-17) includes two panels from the Supplement.
a = one typed claim, its three readings (and EQ for claims of no modification), evidence combined into a verdict;
b = two claims of a stronger association in women (stored estimates, results/posthoc/RS/rs.json, plan RS-4);
c = with no interaction planted, 'significant in one group only' is common while the interaction test holds its level
    (development gate G1, figdata.json; drawing code of the former Supplementary Fig. 1a, unchanged);
d = r* recovers planted sizes (results/methods/pc_step1.json; the former panel c);
e = replication rate and r* when the sample is halved or the outcome is less reliable (results/methods/m12_results.json,
    m2own_results.json; drawing code of the former Supplementary Fig. 2, unchanged)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle4 as ps  # noqa: E402
import schem4 as sc  # noqa: E402

ps.apply()
SRC = ps.Source("Fig2")
RS4 = json.load(open(ps.P4 / "results/posthoc/RS/rs.json"))["RS-4"]["claims"]
G1 = json.load(open(HERE / "figdata.json"))["fig2"]["G1"]
M1 = json.load(open(ps.P4 / "results/methods/m12_results.json"))
M2 = json.load(open(ps.P4 / "results/methods/m2own_results.json"))["M2"]


# ------------------------------------------------------------------------------------------------ a: schematic
C_X, C_Y, C_M = ps.tint(ps.AMBER, 0.45), ps.tint(ps.SKY, 0.45), ps.tint(ps.MOD, 0.62)


def reading_card(ax, x, y, w, h, code, name, col, draw, cap, strong):
    if strong:
        sc.container(ax, x, y, w, h, col, lw=1.0, f=0.93)
    else:
        sc.card(ax, x, y, w, h, ec=ps.G2, lw=0.6, r=1.2, z=2)
    ax.add_patch(Rectangle((x + 1.6, y + h - 3.6), 1.6, 1.6, fc=col, ec="none", zorder=5))
    sc.txt(ax, x + 4.0, y + h - 2.85, code, size=5.8, bold=True, ha="left")
    sc.txt(ax, x + 4.0 + ps.tw(code, 5.8, True) + 1.0, y + h - 2.85, name, size=5.8, ha="left")
    ax0, ay0, aw, ah = x + 2.8, y + 2.6, w - 5.2, h - 9.0
    sc.mini_axes(ax, ax0, ay0, aw, ah, lw=0.5)
    draw(ax, ax0, ay0, aw, ah)
    sc.txt(ax, x + w / 2, y - 3.3, cap, size=5.6, color=ps.INK2, linespacing=1.1)


def d_r1(a, x, y, w, h):
    a.plot([x + 0.8, x + w - 0.4], [y + 1.2, y + h - 0.8], color=ps.NAIVE, lw=1.4, solid_capstyle="round", zorder=4)
    sc.txt(a, x + w - 0.4, y + h * 0.20, "women only", size=5.3, ha="right", bold=True, color=ps.NAIVE)


def d_r2(a, x, y, w, h):
    a.plot([x + 0.8, x + w - 0.4], [y + 1.2, y + h - 0.8], color=ps.MOD, lw=1.4, solid_capstyle="round", zorder=4)
    a.plot([x + 0.8, x + w - 0.4], [y + 1.2, y + h * 0.42], color=ps.G2, lw=1.4, solid_capstyle="round", zorder=4)
    sc.txt(a, x + w * 0.36, y + h * 0.84, "women", size=5.3, bold=True, color=ps.MOD)
    sc.txt(a, x + w - 0.4, y + h * 0.16, "men", size=5.3, ha="right", bold=True, color=ps.G1)


def d_me(a, x, y, w, h):
    rng = np.random.default_rng(4)
    u = np.r_[rng.uniform(0.06, 0.22, 8), rng.uniform(0.78, 0.94, 8)]     # APOE e4 non-carriers and carriers, as in Fig. 1a
    v = 0.12 + 0.62 * u + rng.normal(0, 0.09, u.size)
    a.plot(x + 0.5 + u * (w - 1.0), y + 0.6 + np.clip(v, 0.02, 0.98) * (h - 1.2), "o", ms=1.5, mfc=ps.tint(ps.ME, 0.5), mec="none", zorder=3)
    a.plot([x + 0.8, x + w - 0.4], [y + 0.6 + 0.16 * (h - 1.2), y + 0.6 + 0.74 * (h - 1.2)], color=ps.ME, lw=1.4, solid_capstyle="round", zorder=4)
    sc.txt(a, x + w - 0.4, y + h * 0.17, "everyone", size=5.3, ha="right", bold=True, color=ps.ME)


def d_eq(a, x, y, w, h):
    a.add_patch(Rectangle((x + 0.3, y + h * 0.33), w - 0.5, h * 0.34, fc=ps.G4, ec="none", zorder=2))
    a.plot([x + 0.3, x + w - 0.2], [y + h * 0.5] * 2, color=ps.G1, lw=0.5, zorder=3)
    a.plot([x + w * 0.52] * 2, [y + h * 0.41, y + h * 0.61], color=ps.INK, lw=1.0, zorder=4)
    a.plot(x + w * 0.52, y + h * 0.51, "o", ms=3.2, mfc=ps.INK, mec=ps.WHITE, mew=0.3, zorder=5)
    sc.txt(a, x + w - 0.3, y + h * 0.82, "±0.15 s.d.", size=5.3, ha="right")


def panel_a(F, y_top):
    W, H = 180.0, 43.0
    ax = F.canvas(0.0, y_top, W, H)
    yt, y0, h = H - 2.4, 9.0, 27.0
    # 1 the typed claim (same example and colors as Fig. 1a)
    sc.stepno(ax, 1.7, yt, 1, r=1.7)
    sc.txt(ax, 4.6, yt - 0.05, "One typed claim", size=7.0, bold=True, ha="left")
    x, w = 0.0, 28.0
    sc.card(ax, x, y0, w, h, ec=ps.G1, lw=0.6, r=1.2, z=2)
    rows = [("exposure", "APOE ε4", C_X), ("outcome", "amyloid PET", C_Y), ("differs by", "sex", C_M),
            ("stronger in", "women", C_M), ("direction", "harmful", ps.G4)]
    rh = (h - 2.0) / len(rows)
    for i, (k, v, c) in enumerate(rows):
        yy = y0 + h - 1.0 - (i + 0.5) * rh
        sc.txt(ax, x + 1.6, yy - 0.05, k, size=5.3, ha="left", color=ps.INK2)
        wv = ps.tw(v, 5.3, True) + 2.0
        sc.fpill(ax, x + w - 1.4 - wv, yy - 1.5, wv, 3.0, v, c, size=5.3, color=ps.INK)
    sc.harrow(ax, 28.6, 31.0, y0 + h / 2)
    # 2 four readings
    sc.stepno(ax, 33.2, yt, 2, r=1.7)
    sc.txt(ax, 36.1, yt - 0.05, "Readings, each run in every eligible cohort", size=7.0, bold=True, ha="left")
    cw, gap = 22.6, 1.6
    # 2026-12-14: the order of panel b (main effect, named group, modification); EQ belongs to claims of no modification
    specs = [("ME", "main effect", ps.ME, d_me, "effect in everyone\n(paired reference)", True),
             ("R1", "named group", ps.NAIVE, d_r1, "effect within\nthe named group", True),
             ("R2", "modification", ps.MOD, d_r2, "difference between\ngroups (primary)", True),
             ("EQ", "equivalence", ps.G1, d_eq, "for claims of\n‘no modification’", False)]
    for i, (code, name, col, draw, cap, strong) in enumerate(specs):
        reading_card(ax, 31.5 + i * (cw + gap), y0, cw, h, code, name, col, draw, cap, strong)
    xe = 31.5 + 4 * cw + 3 * gap
    sc.harrow(ax, xe + 0.6, xe + 3.0, y0 + h / 2)
    # 3 evidence -> verdict
    xv = xe + 3.6
    sc.stepno(ax, xv + 1.7, yt, 3, r=1.7)
    sc.txt(ax, xv + 4.6, yt - 0.05, "Evidence becomes a verdict", size=7.0, bold=True, ha="left")
    steps = ["e-value in each cohort", "multiplied across cohorts", "e-BH across claims, q = 0.10"]
    sh = 5.2
    for i, s in enumerate(steps):
        yy = y0 + h - sh - i * (sh + 2.3)
        sc.box(ax, xv, yy, W - 0.6 - xv, sh, fc=sc.SOFT, ec="none", r=1.0, z=2)
        sc.txt(ax, xv + 2.0, yy + sh / 2 - 0.05, s, size=5.8, ha="left")
        if i < len(steps) - 1:
            sc.arrow(ax, (xv + 5.0, yy - 0.2), (xv + 5.0, yy - 2.1), lw=0.6, color=ps.G1, ms=4.0)
    yv = y0 + h - 3 * sh - 2 * 2.3 - 2.3
    sc.arrow(ax, (xv + 5.0, yv + 2.1), (xv + 5.0, yv + 0.2), lw=0.6, color=ps.G1, ms=4.0)
    ver = [("replicated", ps.MOD), ("bounded small", ps.tint(ps.MOD, 0.62)), ("inconclusive", ps.G4)]
    wtot = sum(ps.tw(lab, 5.6, True) + 3.2 for lab, _ in ver)
    gapv = (W - 0.6 - xv - wtot) / 2
    xx = xv
    for lab, c in ver:
        ww = ps.tw(lab, 5.6, True) + 3.2
        sc.fpill(ax, xx, y0 - 0.2, ww, 4.6, lab, c, size=5.6)
        xx += ww + gapv
    sc.txt(ax, xv, y0 - 3.5, "bounded small: 90% CI within ±0.15 s.d.", size=5.6, ha="left", color=ps.INK2)


# ------------------------------------------------------------------------------------------------ b: two claims
EX = [("a01153_c4", "APOE ε4 → amyloid PET", "bounded small", ps.tint(ps.MOD, 0.62)),
      ("a01859_c1", "Amyloid PET → temporal tau PET", "inconclusive", ps.G4)]
ROWS = [("ME", "Main effect", "all participants", ps.ME, "o"), ("R1", "Effect in women", "the named group", ps.NAIVE, "s"),
        ("R2", "Modification", "women − men", ps.MOD, "D")]
VERDICT = {"bounded_small": "bounded small", "inconclusive": "inconclusive", "replicated": "replicated"}


def panel_b(F, x0, y0):
    """Two claims that an association is stronger in women (both judged strict in the audit; plan RS-4). Pooled standardized
    estimates of the first option with 90% CIs: main effect, effect within women (the named group), modification. The
    gray band is the bound of 'bounded small' (+-0.15 s.d.) on the modification row; the tag is the sealed verdict."""
    AW, AH, XL = 43.0, 19.0, (-0.22, 0.60)
    xs = [x0 + 27.0, x0 + 82.0]
    out = []
    for j, ((cid, title, tag, tagc), xa) in enumerate(zip(EX, xs)):
        d = RS4[cid]
        assert VERDICT[d["verdict_R2"]] == tag and d["R1_discovered"] and d["ME_discovered"], cid
        F.text(xa, y0 + 8.3, title, fontsize=6.4, fontweight="bold")
        F.text(xa, y0 + 11.3, f"{len(d['cohorts'])} cohorts, {d['ME']['n']:,} participants", fontsize=5.6, color=ps.INK2)
        ax = F.ax(xa, y0 + 15.5, AW, AH)
        ax.add_patch(Rectangle((-0.15, 1.5), 0.30, 1.0, fc=ps.G4, ec="none", zorder=0))
        ax.axvline(0, color=ps.G2, lw=0.6, zorder=1)
        for i, (rd, lab, sub, col, m) in enumerate(ROWS):
            s = d[rd]
            ps.pt(ax, s["b"], i, s["lo90"], s["hi90"], c=col, m=m, ms=3.6, horiz=True)
            ax.text(s["hi90"] + 0.025, i, f"{s['b']:.2f}", fontsize=5.8, ha="left", va="center", color=col, fontweight="bold")
            if j == 0:
                yy = y0 + 15.5 + AH * (i + 0.5) / len(ROWS)
                F.text(xa - 2.4, yy - 1.25, lab, fontsize=6.0, ha="right", va="center", color=col, fontweight="bold")
                F.text(xa - 2.4, yy + 1.35, sub, fontsize=5.4, ha="right", va="center", color=ps.INK2)
            out.append(dict(claim=title, cohorts=len(d["cohorts"]), reading=rd, row=lab, estimate=s["b"], ci90_lo=s["lo90"],
                            ci90_hi=s["hi90"], participants=s["n"], verdict_of_modification=tag))
        ax.set_xlim(*XL)
        ax.set_ylim(len(ROWS) - 0.5, -0.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([-0.15, 0, 0.15, 0.3, 0.45, 0.6])
        ax.set_xticklabels(["−0.15", "0", "0.15", "0.3", "0.45", "0.6"])
        ax.set_xlabel("Pooled standardized estimate (s.d.)")
        tg = F.canvas(xa, y0 + 43.3, AW, 4.4)
        sc.txt(tg, 0.0, 2.2, "Modification:", size=5.8, ha="left")
        w0 = ps.tw("Modification:", 5.8) + 1.4
        ww = ps.tw(tag, 5.6, True) + 3.2
        sc.fpill(tg, w0, 0.0, ww, 4.4, tag, tagc, size=5.6)
    F.key(x0 + 10.6, y0 + 37.4, [("box", ps.G4, "±0.15 s.d.")], size=5.6, plain=True)   # the bound of 'bounded small'
    SRC.add("b", pd.DataFrame(out))


# ------------------------------------------------------------------------------------------------ d: r* recovers sizes
PC = json.load(open(ps.P4 / "results/methods/pc_step1.json"))


def panel_d(F, x0, y0):
    """r* (median, IQR over 200 simulated literatures of the 276 development claims) against the planted size (panel c until 2026-12-17;
    results/methods/pc_step1.json)."""
    ax = F.ax(x0 + 10.0, y0 + 13.5, 25.0, 30.0)
    ax.plot([0, 1.08], [0, 1.08], color=ps.G2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    rows = []
    for k, lab, dx, dy, ha in (("H0", "none", 0, 0, "left"), ("H50", "", 0, 0, "left"), ("H100", "", 0, 0, "left"),
                               ("MIX", "mixture", -0.05, 0.0, "right"), ("HET", "spread", 0.06, -0.06, "left")):
        d = PC[k]
        t = 0.0 if k == "H0" else d["target"]
        if k == "H0":
            ax.annotate("", xy=(0, 0.08), xytext=(0, 0.25), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=ps.MOD, mutation_scale=5))
            ps.pt(ax, 0, 0.25, c=ps.MOD, ms=3.4)
            ax.text(0.13, 0.07, "none: below 0.25 in all", fontsize=5.4, ha="left", va="center")
        else:
            ps.pt(ax, t, d["median"], d["iqr"][0], d["iqr"][1], c=ps.MOD, ms=3.4)
            if lab:
                ax.text(t + dx, d["median"] + dy, lab, fontsize=5.4, ha=ha, va="center")
        rows.append(dict(scenario=k, target=t, median_rstar=d["median"], iqr_lo=d["iqr"][0], iqr_hi=d["iqr"][1],
                         share_below_grid=d["share_below_grid"], ci_coverage=d["coverage_B"]))
    ps.grid(ax, "y")
    ax.set_xlim(-0.08, 1.1)
    ax.set_ylim(-0.02, 1.1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Planted or count-equivalent size")
    ax.set_ylabel("Implied size r*")
    F.key(x0 + 4.0, y0 + 7.6, [("dot", ps.MOD, "r* (median, IQR of 200 literatures)")], size=5.6)
    F.key(x0 + 4.0, y0 + 10.5, [("line", ps.G2, "equal to planted")], size=5.6)
    SRC.add("d", pd.DataFrame(rows))


# ------------------------------------------------------------------------------------------------ c: subgroup contrasts
def panel_c(F, x0, y0):
    """Former Supplementary Fig. 1a, code unchanged: with no interaction planted, the rate of 'significant in the named
    group, not in the other' (violet) and the rejection rate of R2 (red) for the 14 development templates."""
    ax = F.ax(x0 + 10.0, y0 + 13.5, 24.0, 30.0)
    TPL = sorted(G1)
    has = [t for t in TPL if np.isfinite(G1[t]["contrast"])]          # templates that compare subgroups
    order = sorted(has, key=lambda t: G1[t]["contrast"]) + [t for t in TPL if t not in has]   # continuous modifiers last
    for i, t in enumerate(order):
        if t in has:
            ax.plot([i, i], [G1[t]["r2"], G1[t]["contrast"]], color=ps.tint(ps.NAIVE, 0.70), lw=2.2, solid_capstyle="round", zorder=1)
            ax.plot(i, G1[t]["contrast"], "o", ms=3.8, color=ps.NAIVE, mec=ps.WHITE, mew=0.3, zorder=3)
        ax.plot(i, G1[t]["r2"], "o", ms=3.8, color=ps.MOD, mec=ps.WHITE, mew=0.3, zorder=4)
    ps.nominal(ax, 0.10)
    ps.grid(ax, "y")
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_xticks([])
    ax.set_ylim(0, 0.27)
    ax.set_yticks([0, 0.1, 0.2])
    ax.set_yticklabels(["0", "10%", "20%"])
    ax.set_ylabel("Rate with no true interaction")
    ax.set_xlabel("14 claim templates")
    mx = max(G1[t]["contrast"] for t in has)
    ax.text(len(has) - 1.6, mx, f"{100 * mx:.0f}%", fontsize=5.6, ha="right", va="center")
    F.key(x0 + 4.0, y0 + 7.6, [("dot", ps.NAIVE, "‘significant in one group only’")], size=5.6)
    F.key(x0 + 4.0, y0 + 10.5, [("dot", ps.MOD, "interaction test (R2)")], size=5.6)
    SRC.add("c", pd.DataFrame([dict(template=t, **G1[t]) for t in TPL]))


# ------------------------------------------------------------------------------------------------ e: rate against r*
def conds():
    return [("Full", M1["H50"], "sample"), ("Half", M1["POWER"], "sample"),
            ("1.0", M2["clean_same"], "reliability"), ("0.7", M2["noise70own"], "reliability"), ("0.5", M2["noise50own"], "reliability")]


def panel_e(F, x0, y0, w=48.0, gap=16.0):
    """Former Supplementary Fig. 2a,b, code unchanged apart from positions: replication rate (left) and r* (right) with a
    modification of 0.5 times each claim's own main effect planted, for a halved sample and a less reliable outcome."""
    shade = {"Full": (ps.STEEL, 0.0), "Half": (ps.STEEL, 0.45), "1.0": (ps.TEAL, 0.0), "0.7": (ps.TEAL, 0.35), "0.5": (ps.TEAL, 0.62)}
    ax = F.ax(x0 + 11.0, y0 + 13.5, w, 30.0)
    ax2 = F.ax(x0 + 11.0 + w + gap, y0 + 13.5, w, 30.0)
    rows = []
    for i, (lab, d, kind) in enumerate(conds()):
        x = i + (0.4 if kind == "reliability" else 0)
        ax.bar(x, d["raw_rate"], width=0.66, color=ps.tint(*shade[lab]), lw=0, zorder=2)
        ax.text(x, d["raw_rate"] + 0.004, f"{100 * d['raw_rate']:.0f}%" if d["raw_rate"] >= 0.02 else f"{100 * d['raw_rate']:.1f}%",
                ha="center", va="bottom", fontsize=5.6)
        ps.pt(ax2, x, d["median"], d["iqr"][0], d["iqr"][1], c=ps.MOD, ms=3.4)
        rows.append(dict(condition=f"{kind} {lab}", raw_replication_rate=d["raw_rate"], mean_replications=d["mean_R"],
                         median_rstar=d["median"], iqr_lo=d["iqr"][0], iqr_hi=d["iqr"][1], ci_coverage=d["coverage"]))
    for a in (ax, ax2):
        a.set_xticks([0, 1, 2.4, 3.4, 4.4])
        a.set_xticklabels([c[0] for c in conds()])
        a.text(0.5, -0.2, "Sample", transform=a.get_xaxis_transform(), ha="center", fontsize=6.0)
        a.text(3.4, -0.2, "Outcome reliability", transform=a.get_xaxis_transform(), ha="center", fontsize=6.0)
    ax.set_ylim(0, 0.17)
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    ax.set_yticklabels(["0", "5%", "10%", "15%"])
    ax.set_ylabel("Replication rate")
    ps.grid(ax, "y")
    ax2.axhline(0.5, color=ps.ORACLE, lw=0.8, zorder=0)
    ax2.set_ylim(0, 1.0)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.set_yticklabels(["0", "0.5", "1"])
    ax2.set_ylabel("Implied size r*")
    ax2.text(0.5, 0.55, "planted 0.5", fontsize=5.6, ha="center", va="bottom")
    SRC.add("e", pd.DataFrame(rows))


def main():
    F = ps.Fig(164.0)
    F.label("a", 0.0, 0.0, "Three questions about an interaction and a separate test of equivalence",
            sub="For the example in Fig. 1a, an interaction tests whether the association differs between groups.")
    panel_a(F, 7.4)
    r = 57.0
    F.label("b", 0.0, r, "Two claims of a stronger association in women",
            sub="the association is detected in women in both; only one modification is bounded small")
    panel_b(F, 0.0, r)
    F.label("c", 139.0, r, "Subgroup contrasts", sub="No interaction planted")
    panel_c(F, 139.0, r)
    r3 = 110.0
    F.label("d", 0.0, r3, "Estimated and planted sizes", sub="Development data, 7,787 participants")
    panel_d(F, 0.0, r3)
    F.label("e", 52.0, r3, "Replication rate and implied size", sub="Planted size 0.5; 200 simulated literatures per condition")
    panel_e(F, 52.0, r3)
    ps.save(F, "Fig2")
    SRC.save()


if __name__ == "__main__":
    main()
