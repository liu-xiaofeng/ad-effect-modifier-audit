#!/usr/bin/env python3
"""Supplementary Fig 2 (Supplementary Fig 3 until 2026-12-17) (main Fig 5 until 2026-12-13, when the comparison between groups moved to one Results section with this figure in the
Supplement; drawing unchanged) | Main effects from the literature are harder to detect in Hispanic and NH Black participants at equal n, partly
because of who is enrolled. v2 (2026-11-25): a = the three devices (equal numbers, random labels, equal exposure);
b-e in the order of the text, each heading states its finding. Color and marker shape = participant group, always.
Gray = label-permutation null (plan PN). Numbers from figdata.json. Provenance: the authors' internal notes."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle4 as ps  # noqa: E402
import schem4 as sc  # noqa: E402

ps.apply()
J = json.load(open(HERE / "figdata.json"))
AN = J["analysis"]
PA = J["phA"]
PN = J["pn"]
CO = J["composition"]
SRC = ps.Source("SuppFig2")
GR = ["NH_White", "NH_Black", "Hispanic"]
COH = [("HABS_HD", "HABS-HD"), ("ADNI", "ADNI"), ("SCAN", "SCAN")]
MK = {"NH_White": "o", "NH_Black": "s", "Hispanic": "^"}
ANN = {"ensemble": "ensemble", "q38": "Qwen3.8"}


# ------------------------------------------------------------------------------------------------ a: the three devices
def dens(ax, x, y, w, h, curves):
    """Mini density plot. curves = [(mean, sd, color, linestyle, fill)] on a 0-1 exposure axis; equal areas."""
    sc.mini_axes(ax, x, y, w, h)
    u = np.linspace(0, 1, 120)
    top = max(1 / s for _, s, *_ in curves)
    for m, s, c, ls, fill in curves:
        d = np.exp(-0.5 * ((u - m) / s) ** 2) / s / top
        xx, yy = x + 0.4 + u * (w - 0.8), y + 0.25 + d * (h - 1.2)
        if fill:
            ax.fill_between(xx, y + 0.25, yy, color=ps.tint(c, 0.86), lw=0, zorder=3)
        ax.plot(xx, yy, color=c, lw=1.3, ls=ls, zorder=4, solid_capstyle="round")
    sc.txt(ax, x + w / 2, y - 1.6, "exposure", size=5.1, color=ps.INK2)


def panel_a(F, y_top):
    W, H = 180.0, 26.0
    ax = F.canvas(0.0, y_top, W, H)
    g, wcol = ps.BLACK_G, ps.G1   # generic minority stratum: violet line, pale lavender fill; NH White unfilled slate line
    wide, narrow = (0.58, 0.19), (0.36, 0.115)
    steps = [("Equal numbers", [(*wide, wcol, "-", False), (*narrow, g, "-", True)],
              ["In each cohort, the larger stratum", "is subsampled to the size of the", "smaller one."]),
             ("Random labels", [(0.50, 0.20, g, "-", True), (0.50, 0.20, wcol, (0, (2.2, 1.6)), False)],
              ["Group labels are shuffled within", "cohort: the gap that chance", "alone produces."]),
             ("Equal exposure", [(*narrow, g, "-", True), (*narrow, wcol, (0, (2.2, 1.6)), False)],
              ["Both strata are also drawn to", "the same distribution of the", "exposure."])]
    cw = 58.0
    for i, (title, curves, cap) in enumerate(steps):
        x = 6.0 + i * (cw + 0.0)
        sc.stepno(ax, x + 1.7, H - 3.4, i + 1, r=1.7)
        sc.txt(ax, x + 4.6, H - 3.45, title, size=7.0, bold=True, ha="left")
        dens(ax, x + 0.6, 4.2, 19.0, 14.6, curves)
        for k, line in enumerate(cap):
            sc.txt(ax, x + 24.6, 15.8 - k * 3.2, line, size=5.8, ha="left")
        if i == 0:
            sc.txt(ax, x + 13.8, 12.2, "NH White", size=5.3, ha="left", bold=True, color=ps.G1)
            sc.txt(ax, x + 9.4, 19.9, "minority stratum", size=5.3, ha="left", bold=True, color=g)
        if i < 2:
            sc.harrow(ax, x + cw - 5.6, x + cw - 2.2, 11.0)


# ------------------------------------------------------------------------------------------------ b: the gap at equal n
def rows_y():
    return [(g, s, i * 2 + j + (0.35 if i else 0.0)) for i, g in enumerate(("NH_Black", "Hispanic")) for j, s in enumerate(("ensemble", "q38"))]


def row_labels(ax, R):
    ax.set_yticks([y for _, _, y in R])
    ax.set_yticklabels([f"{ps.GROUP[g][0]} · {ANN[s]}" for g, s, _ in R])
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_ylim(R[-1][2] + 0.65, -0.65)


def panel_b(F, x0, y0):
    ax = F.ax(x0 + 22.0, y0 + 11.5, 30.0, 22.0)
    a = AN["ensemble"]["f4a"]
    rows = []
    for i, g in enumerate(("NH_Black", "Hispanic")):
        d = a[g]
        ax.plot([d["rW"], d["rG"]], [i, i], color=ps.tint(ps.GROUP[g][1], 0.62), lw=3.2, solid_capstyle="round", zorder=1)
        ax.plot(d["rW"], i, MK["NH_White"], ms=4.2, color=ps.GROUP["NH_White"][1], mec=ps.WHITE, mew=0.3, zorder=3)
        ax.plot(d["rG"], i, MK[g], ms=4.2, color=ps.GROUP[g][1], mec=ps.WHITE, mew=0.3, zorder=3)
        ax.text(d["rW"] + 0.022, i, f"{100 * d['rW']:.0f}%", va="center", fontsize=5.6)
        ax.text(d["rG"] - 0.022, i, f"{100 * d['rG']:.0f}%", va="center", ha="right", fontsize=5.8, color=ps.GROUP[g][1], fontweight="bold")
        rows.append(dict(group=g, rate_group=d["rG"], rate_NH_White=d["rW"], gap=d["gap"][0], lo=d["gap"][1], hi=d["gap"][2], claims=d["claims"]))
    ps.cats(ax, ["NH Black\nvs NH White", "Hispanic\nvs NH White"], axis="y", pad=0.6, linespacing=1.05)
    ps.grid(ax, "x")
    ax.set_xlim(0, 0.45)
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_xticklabels(["0", "20%", "40%"])
    ax.set_xlabel("Main effects discovered\n(equal n per stratum)", linespacing=1.1)
    ax2 = F.ax(x0 + 80.0, y0 + 11.5, 22.0, 22.0)
    R = rows_y()
    for g, s, y in R:
        sm = PN[s][g]["summary"]["gap_n"]
        ax2.plot([sm["p2_5"], sm["p97_5"]], [y, y], color=ps.G4, lw=3.8, solid_capstyle="butt", zorder=2)
        ax2.plot([sm["mean"]] * 2, [y - 0.17, y + 0.17], color=ps.G1, lw=0.6, zorder=2)
        ps.pt(ax2, sm["observed"], y, c=ps.GROUP[g][1], m=MK[g], ms=4.0, z=4)
        ax2.text(1.04, y, ps.pfmt(sm["p_perm"]), va="center", fontsize=5.6, transform=ax2.get_yaxis_transform())
        rows.append(dict(group=g, annotation=s, gap=sm["observed"], null_mean=sm["mean"], null_sd=sm["sd"], null_p2_5=sm["p2_5"],
                         null_p97_5=sm["p97_5"], p_permutation=sm["p_perm"], K=PN[s][g]["K"]))
    ps.grid(ax2, "x")
    ax2.axvline(0, color=ps.G2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    row_labels(ax2, R)
    ax2.set_xlim(-0.2, 0.125)
    ax2.set_xticks([-0.2, -0.1, 0, 0.1])
    ax2.set_xticklabels(["−0.2", "−0.1", "0", "0.1"])
    ax2.set_xlabel("Gap (group − NH White)")
    F.key(x0 + 22.0, y0 + 7.4, [(MK[g], ps.GROUP[g][1], ps.GROUP[g][0]) for g in GR], gap=2.0, size=5.6)
    F.key(x0 + 80.0, y0 + 7.4, [("box", ps.G4, "random labels (95%)")], size=5.6)
    SRC.add("b", pd.DataFrame(rows))


# ------------------------------------------------------------------------------------------------ c: direct tests
def panel_c(F, x0, y0):
    ax = F.ax(x0 + 17.0, y0 + 7.5, 26.0, 26.0)
    a = AN["ensemble"]
    ax.spines["left"].set_visible(False)
    blocks = [("Group × exposure interaction", [(g, a["f4b"][g]["disc"]) for g in ("NH_Black", "Hispanic")])]
    it = []
    for g in ("NH_Black", "Hispanic"):
        d = a["f4c"][f"PI2620|{g}"]
        lo, hi = ps.cp(d["adj"][0], d["adj"][1])
        it.append((g, dict(k=d["adj"][0], n=d["adj"][1], p=d["adj"][0] / d["adj"][1], lo=lo, hi=hi)))
    blocks.append(("Tau PET (PI-2620), choroid-adjusted", it))
    y, ticks, labs, rows = 0.0, [], [], []
    for title, items in blocks:
        ax.text(-0.62, y - 0.05, title, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.8, fontweight="bold")
        ax.plot([0, 0], [y + 0.5, y + 2.5], color=ps.INK, lw=0.5, zorder=1, clip_on=False)
        y += 1.0
        for g, d in items:
            ps.pt(ax, d["p"], y, d["lo"], d["hi"], c=ps.GROUP[g][1], m=MK[g], horiz=True, ms=4.0)
            lab = f"{d['k']} of {d['n']}" + ("\n(one association)" if title.startswith("Group") and g == "Hispanic" and d["k"] else "")
            ax.text(1.05, y, lab, va="center", fontsize=5.6, transform=ax.get_yaxis_transform(), linespacing=1.0)
            ticks.append(y)
            labs.append(ps.GROUP[g][0])
            rows.append(dict(test=title, group=g, **d))
            y += 1.0
        y += 0.45
    ax.set_yticks(ticks)
    ax.set_yticklabels(labs)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_ylim(y - 0.9, -0.55)
    ps.grid(ax, "x")
    ax.set_xlim(0, 0.1)
    ax.set_xticks([0, 0.05, 0.1])
    ax.set_xticklabels(["0", "5%", "10%"])
    ax.set_xlabel("Claims with a group difference\nin the main effect", linespacing=1.1)
    p = a["f4b"]["Hispanic"]["persist"]
    SRC.add("c", pd.DataFrame(rows))
    SRC.add("c_persist", pd.DataFrame([dict(group="Hispanic", persist_after_entropy_balancing=p[0], of=p[1])]))


# ------------------------------------------------------------------------------------------------ d: who is enrolled
def panel_d(F, x0, y0):
    specs = [("age", "Age (years)", (55, 76), [55, 65, 75]), ("amyloid", "Amyloid positive (%)", (0, 55), [0, 25, 50]),
             ("impaired", "Cognitively impaired (%)", (0, 70), [0, 30, 60])]
    rows = []
    for j, (k, lab, lim, ticks) in enumerate(specs):
        ax = F.ax(x0 + 14.0 + j * 26.5, y0 + 11.0, 22.0, 23.0)
        for i, (c, cl) in enumerate(COH):
            vals = []
            for gi, g in enumerate(GR):
                d = CO.get(f"{c}|{g}")
                if not d:
                    continue
                v = d[k] if k == "age" else d[k][0]
                vals.append(v)
                ax.plot(v, i + (gi - 1) * 0.24, MK[g], ms=3.8, color=ps.GROUP[g][1], mec=ps.WHITE, mew=0.3, zorder=3)
                if j == 0:
                    rows.append(dict(cohort=c, group=g, n=d["n"], age=d["age"], education=d["educ"], amyloid_pos_pct=d["amyloid"][0],
                                     impaired_pct=d["impaired"][0], apoe4_pct=d["apoe4"][0]))
            ax.axhspan(i - 0.44, i + 0.44, color=ps.ZEBRA if i % 2 == 0 else ps.WHITE, lw=0, zorder=0)
        ps.cats(ax, [cl for _, cl in COH] if j == 0 else [""] * 3, axis="y", pad=0.5)
        ps.grid(ax, "x")
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xlabel(lab)
    F.key(x0 + 14.0, y0 + 7.4, [(MK[g], ps.GROUP[g][1], ps.GROUP[g][0]) for g in GR], gap=2.0, size=5.6)
    SRC.add("d", pd.DataFrame(rows))


# ------------------------------------------------------------------------------------------------ e: equal exposure
def panel_e(F, x0, y0):
    ax = F.ax(x0 + 23.0, y0 + 11.0, 42.0, 23.0)
    R = rows_y()
    rows = []
    for g, s, y in R:
        d, pn = PA[s]["A3"][g], PN[s][g]
        ch = pn["summary"]["change"]
        gc, gm = d["g_control"], d["g_matched"]
        col = ps.GROUP[g][1]
        ax.annotate("", xy=(gm[0], y), xytext=(gc[0], y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=ps.tint(col, 0.3), mutation_scale=6, shrinkA=3.2, shrinkB=3.2))
        ps.pt(ax, gc[0], y, c=ps.tint(col, 0.55), m=MK[g], ms=3.8)
        ps.pt(ax, gm[0], y, c=col, m=MK[g], ms=4.2)
        ax.plot([gc[0] + ch["mean"]] * 2, [y - 0.26, y + 0.26], color=ps.G1, lw=0.8, zorder=2)
        share = pn["share_centred"]
        ax.text(1.05, y, f"{100 * share:.0f}%", va="center", fontsize=5.8, transform=ax.get_yaxis_transform(), color=col, fontweight="bold")
        ax.text(1.22, y, ps.pfmt(ch["p_perm"]), va="center", fontsize=5.6, transform=ax.get_yaxis_transform())
        rows.append(dict(group=g, annotation=s, gap_control=gc[0], gap_matched=gm[0], change=ch["observed"], change_null_mean=ch["mean"],
                         change_null_p97_5=ch["p97_5"], p_permutation=ch["p_perm"], share_closed_beyond_null=share,
                         claims=d["claims_same"], K=pn["K"]))
    ps.grid(ax, "x")
    ax.axvline(0, color=ps.G2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    row_labels(ax, R)
    ax.set_xlim(-0.2, 0.02)
    ax.set_xticks([-0.2, -0.1, 0])
    ax.set_xticklabels(["−0.2", "−0.1", "0"])
    ax.set_xlabel("Gap in main effects discovered\n(group − NH White)", linespacing=1.1)
    ax.text(1.05, -0.62, "closed", fontsize=5.6, ha="left", va="bottom", color=ps.INK2, transform=ax.get_yaxis_transform())
    F.key(x0 + 2.0, y0 + 7.4, [("dot", ps.G3, "equal n"), ("dot", ps.INK, "equal n and exposure"), ("tick", ps.G1, "expected from matching alone")],
          gap=1.8, size=5.6)
    SRC.add("e", pd.DataFrame(rows))


def main():
    F = ps.Fig(131.0)
    F.label("a", 0.0, 0.0, "How the groups are compared",
            sub="three steps, drawn for the distribution of an exposure in two strata of one cohort (illustrative)")
    panel_a(F, 6.6)
    r1, r2 = 35.5, 85.5
    F.label("b", 0.0, r1, "Detection rates at equal sample size in three cohorts",
            sub="share of main effects discovered at equal n, and the gap against random group labels")
    panel_b(F, 0.0, r1 + 1.2)
    F.label("c", 120.0, r1, "Few group differences were detected", sub="direct tests of a group difference in the main effect")
    panel_c(F, 120.0, r1 + 1.6)
    F.label("d", 0.0, r2, "Age and amyloid status in the three cohorts", sub="composition by cohort and group")
    panel_d(F, 0.0, r2 + 1.2)
    F.label("e", 96.0, r2, "Detection gaps after exposure matching", sub="gap at equal n, before and after matching the exposure distribution")
    panel_e(F, 96.0, r2 + 1.2)
    ps.save(F, "SuppFig2")
    SRC.save()


if __name__ == "__main__":
    main()
