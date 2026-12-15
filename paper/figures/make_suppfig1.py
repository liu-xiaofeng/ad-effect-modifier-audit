#!/usr/bin/env python3
"""Supplementary Fig 1 | Validation of the test instrument with planted truths on development data only.
(2026-12-13, story revision: these four panels were Fig. 2b-e; the drawing code is unchanged.) a = subgroup contrasts
err where the interaction test holds its level; b = scale artifacts removed by the log-scale reading; c = power at the
size of the confirmation cohorts; d = the equivalence reading rarely errs. Numbers from figdata.json (gates G1, G2, G4,
G5). The former Supplementary Fig. 1 (replication rate against power) is Supplementary Fig. 2 (make_suppfig2.py)."""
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
G = J["fig2"]
SRC = ps.Source("SuppFig1")
TPL = sorted(G["G1"])


# ------------------------------------------------------------------------------------------------ a: subgroup contrast
def panel_a(F, x0, y0):
    ax = F.ax(x0 + 10.0, y0 + 13.5, 24.0, 30.0)
    g1 = G["G1"]
    has = [t for t in TPL if np.isfinite(g1[t]["contrast"])]          # templates that compare subgroups
    order = sorted(has, key=lambda t: g1[t]["contrast"]) + [t for t in TPL if t not in has]   # continuous modifiers last
    for i, t in enumerate(order):
        if t in has:
            ax.plot([i, i], [g1[t]["r2"], g1[t]["contrast"]], color=ps.tint(ps.NAIVE, 0.70), lw=2.2, solid_capstyle="round", zorder=1)
            ax.plot(i, g1[t]["contrast"], "o", ms=3.8, color=ps.NAIVE, mec=ps.WHITE, mew=0.3, zorder=3)
        ax.plot(i, g1[t]["r2"], "o", ms=3.8, color=ps.MOD, mec=ps.WHITE, mew=0.3, zorder=4)
    ps.nominal(ax, 0.10)
    ps.grid(ax, "y")
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_xticks([])
    ax.set_ylim(0, 0.27)
    ax.set_yticks([0, 0.1, 0.2])
    ax.set_yticklabels(["0", "10%", "20%"])
    ax.set_ylabel("Rate with no true interaction")
    ax.set_xlabel("14 claim templates")
    mx = max(g1[t]["contrast"] for t in has)
    ax.text(len(has) - 1.6, mx, f"{100 * mx:.0f}%", fontsize=5.6, ha="right", va="center")
    F.key(x0 + 4.0, y0 + 7.6, [("dot", ps.NAIVE, "‘significant in one group only’")], size=5.6)
    F.key(x0 + 4.0, y0 + 10.5, [("dot", ps.MOD, "interaction test (R2)")], size=5.6)
    SRC.add("a", pd.DataFrame([dict(template=t, **g1[t]) for t in TPL]))


# ------------------------------------------------------------------------------------------------ b: scale artifact
def panel_b(F, x0, y0):
    ax = F.ax(x0 + 11.0, y0 + 13.5, 21.0, 30.0)
    g2 = G["G2"]
    ts = sorted(g2, key=lambda t: g2[t]["W2_k3"]["raw"])
    rows = []
    for i, t in enumerate(ts):
        v = g2[t]["W2_k3"]
        if v["raw"] - v["scale"] > 0.08:
            ax.bar(i, v["raw"] - v["scale"], bottom=v["scale"], width=0.50, color=ps.tint(ps.NAIVE, 0.72), lw=0, zorder=1)
            ax.annotate("", xy=(i, v["scale"] + 0.04), xytext=(i, v["scale"] + 0.20),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=ps.NAIVE, mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.plot(i, v["raw"], "o", ms=3.8, color=ps.NAIVE, mec=ps.WHITE, mew=0.3, zorder=3)
        ax.plot(i, v["scale"], "o", ms=3.8, color=ps.MOD, mec=ps.WHITE, mew=0.3, zorder=4)
        rows.append(dict(template=t, **{f"k3_{k}": x for k, x in v.items()}, **{f"k1_{k}": x for k, x in g2[t]["W2_k1"].items()}))
    ps.grid(ax, "y")
    ax.set_xlim(-0.7, len(ts) - 0.3)
    ax.set_xticks([])
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "50%", "100%"])
    ax.set_ylabel("Claims declaring a modification")
    ax.set_xlabel("7 templates")
    mx = max(g2[t]["W2_k3"]["raw"] for t in ts)
    ax.text(len(ts) - 1.55, mx, f"{100 * mx:.0f}%", fontsize=5.6, ha="right", va="center")
    F.key(x0 + 4.0, y0 + 7.6, [("dot", ps.NAIVE, "raw-scale test")], size=5.6)
    F.key(x0 + 4.0, y0 + 10.5, [("dot", ps.MOD, "with a log-scale reading")], size=5.6)
    SRC.add("b", pd.DataFrame(rows))


# ------------------------------------------------------------------------------------------------ c: power
def panel_c(F, x0, y0):
    ax = F.ax(x0 + 11.0, y0 + 13.5, 22.0, 30.0)
    g4 = G["G4"]
    rs, xs = ["0.25", "0.5", "1.0"], [0.25, 0.5, 1.0]
    R2 = np.array([[g4[t][r]["r2"] for r in rs] for t in sorted(g4)])
    MEp = np.array([[g4[t][r]["me"] for r in rs] for t in sorted(g4)])
    for row in R2:                                   # one line per claim template (v4b: lines restored)
        ax.plot(xs, row, color=ps.tint(ps.MOD, 0.55), lw=0.65, zorder=1, solid_capstyle="round")
    med = np.median(R2, axis=0)
    ax.plot(xs, med, "-o", color=ps.MOD, lw=1.3, ms=3.6, mec=ps.WHITE, mew=0.3, zorder=3)
    ax.plot(xs, np.median(MEp, axis=0), "-o", color=ps.ME, lw=1.3, ms=3.6, mec=ps.WHITE, mew=0.3, zorder=3, clip_on=False)
    ax.text(0.5 + 0.035, med[1] - 0.035, f"{100 * med[1]:.0f}%", fontsize=5.8, ha="left", va="top", color=ps.MOD, fontweight="bold")
    ps.grid(ax, "y")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0.25", "0.5", "1"])
    ax.set_xlim(0.18, 1.06)
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "50%", "100%"])
    ax.set_xlabel("Planted size, r")
    ax.set_ylabel("Claims detected")
    F.key(x0 + 4.0, y0 + 7.6, [("line", ps.ME, "main effect")], size=5.6)
    F.key(x0 + 4.0, y0 + 10.5, [("line", ps.MOD, "modification (thin: templates)")], size=5.6)
    SRC.add("c", pd.DataFrame([dict(template=t, r=r, r2=g4[t][r]["r2"], me=g4[t][r]["me"]) for t in sorted(g4) for r in rs]))


# ------------------------------------------------------------------------------------------------ d: equivalence
def panel_d(F, x0, y0):
    ax = F.ax(x0 + 10.0, y0 + 13.5, 17.0, 30.0)
    g5 = pd.DataFrame(G["G5"])
    g5 = g5[g5.world.isin(["EQ_+", "EQ_-"])]
    ts = sorted(g5.template.unique(), key=lambda t: g5[g5.template == t].supported_n.mean())
    for i, t in enumerate(ts):
        for w, dx, c in (("EQ_+", -0.19, ps.MOD), ("EQ_-", 0.19, ps.tint(ps.MOD, 0.50))):
            v = float(g5[(g5.template == t) & (g5.world == w)].supported_n.iloc[0])
            ax.bar(i + dx, v, width=0.36, color=c, lw=0, zorder=3)
    m = g5.supported_n.mean()
    ps.grid(ax, "y")
    ax.axhline(m, color=ps.INK, lw=0.8, zorder=4)
    ax.text(1.03, m, f"mean\n{100 * m:.1f}%", fontsize=5.6, ha="left", va="center", transform=ax.get_yaxis_transform(), linespacing=1.1)
    ax.set_xlim(-0.7, len(ts) - 0.3)
    ax.set_xticks([])
    ax.set_ylim(0, 0.105)
    ax.set_yticks([0, 0.05, 0.1])
    ax.set_yticklabels(["0", "5%", "10%"])
    ax.set_ylabel("Wrongly called ‘no modification’")
    ax.set_xlabel("14 claim templates")
    F.key(x0 + 4.0, y0 + 10.5, [("box", ps.MOD, "+0.15 s.d."), ("box", ps.tint(ps.MOD, 0.50), "−0.15 s.d.")], gap=2.0, size=5.6, plain=True)
    SRC.add("d", g5)


def main():
    F = ps.Fig(61.0)
    sc_ax = F.canvas(0.0, 0.0, 180.0, 5.6)
    sc.box(sc_ax, 0.0, 0.0, 180.0, 5.6, fc=sc.SOFT, ec="none", r=1.2, z=0)
    sc.txt(sc_ax, 2.2, 2.75, "Validation with simulated effects", size=6.8, bold=True, ha="left")
    sc.txt(sc_ax, 178.0, 2.75, "14 templates simulated on development data from 7,787 participants",
           size=5.8, ha="right", color=ps.INK2)
    r = 9.0
    xs = [3.0, 48.0, 93.0, 138.0]
    heads = [("a", "Subgroup contrasts", "planted: no interaction"),
             ("b", "Effect of scale", "planted: multiplicative effect"),
             ("c", "Template power", "planted: r × own main effect"),
             ("d", "Equivalence errors", "planted: ±0.15 s.d.")]
    for (letter, title, pl), x in zip(heads, xs):
        F.label(letter, x, r, title, sub=pl)
    panel_a(F, xs[0], r)
    panel_b(F, xs[1], r)
    panel_c(F, xs[2], r)
    panel_d(F, xs[3], r)
    ps.save(F, "SuppFig1")
    SRC.save()


if __name__ == "__main__":
    main()
