#!/usr/bin/env python3
"""Supplementary Fig 3 (Supplementary Fig 4 until 2026-12-17) (Supplementary Fig 2 until 2026-12-13) | Selection on significance in the source studies (plan MX-2,
provenance/posthoc_MX_mechanism_20261202.txt; results/posthoc/MX_ens/mx.json). An analytic normal model on claim-level
values: the source sample size from the claim list, the pooled main effect from the confirmation results, r* = 0.29.
a, power of each source study to detect a modification of the implied size; b, the average size of the modifications
that reach significance, relative to the main effect, for three true sizes."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle4 as ps  # noqa: E402

ps.apply()
MX = json.load(open(HERE.parents[1] / "results/posthoc/MX_ens/mx.json"))["mx2"]
SRC = ps.Source("SuppFig3")
Z = stats.norm.isf(0.025)


def panel_a(F, x0, y0):
    ax = F.ax(x0 + 14.0, y0 + 11.0, 68.0, 34.0)
    P = pd.DataFrame(MX["points"])
    ax.axhspan(0, 0.025, color=ps.G5, lw=0, zorder=0)
    rng = np.random.default_rng(1)
    for two, mk in ((True, "o"), (False, "D")):
        d = P[P.two == two]
        ax.plot(d.n * np.exp(rng.uniform(-0.04, 0.04, len(d))), d.power, mk, ms=2.6 if mk == "o" else 2.2, mfc=ps.tint(ps.MOD, 0.15),
                mec=ps.WHITE, mew=0.25, alpha=0.9, zorder=3)
    # typical claim: median main effect among claims with a positive main effect, two equal groups
    me = float(np.median(P.me[P.me > 0]))
    ng = np.exp(np.linspace(np.log(20), np.log(40000), 200))
    pw = [stats.norm.sf(Z - 0.289 * me / (2 / math.sqrt(n))) for n in ng]
    ax.plot(ng, pw, color=ps.INK, lw=1.0, zorder=4)
    mp, mn = MX["models"]["rstar"]["median_power"], MX["median_n"]
    ax.axvline(mn, color=ps.G2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.text(22, 0.80, f"median study: {int(np.floor(mn + 0.5))} participants", fontsize=5.6, ha="left", va="center", color=ps.INK2)
    ax.set_xscale("log")
    ax.set_xlim(18, 50000)
    ax.set_xticks([30, 100, 300, 1000, 3000, 10000, 30000])
    ax.set_xticklabels(["30", "100", "300", "1,000", "3,000", "10,000", "30,000"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ps.grid(ax, "y")
    ax.set_xlabel("Participants in the source study")
    ax.set_ylabel("Power to detect\n0.29 × the main effect", linespacing=1.1)
    F.key(x0 + 14.0, y0 + 7.4, [("dot", ps.tint(ps.MOD, 0.15), "two groups"), ("D", ps.tint(ps.MOD, 0.15), "continuous modifier"),
                                 ("line", ps.INK, "typical claim, equal groups"), ("box", ps.G5, "no modification (2.5%)")], gap=2.4, size=5.6,
          plain=True)
    ax.text(22, 0.91, f"median power {100 * mp:.1f}%", fontsize=6.4, fontweight="bold", color=ps.MOD, ha="left", va="center")
    SRC.add("a", P[["n", "two", "me", "power"]].rename(columns={"two": "two_group_modifier", "me": "main_effect"}))


def panel_b(F, x0, y0):
    ax = F.ax(x0 + 14.0, y0 + 11.0, 52.0, 34.0)
    M = MX["models"]
    items = [("zero", "none", ps.G2), ("rstar", "0.29 ×\n(implied)", ps.MOD), ("one", "1 ×\n(main-effect-sized)", ps.tint(ps.MOD, 0.5))]
    for i, (k, lab, c) in enumerate(items):
        v = M[k]["rho"]
        ax.bar(i, v, width=0.62, color=c, lw=0, zorder=2)
        ax.text(i, v + 0.05, f"{v:.1f}×", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=ps.INK)
    ax.axhline(1.0, color=ps.INK, lw=0.7, ls=(0, (3, 2)), zorder=3)
    ax.text(2.42, 1.0, "as large as\nthe main effect", fontsize=5.6, ha="left", va="center", color=ps.INK2, linespacing=1.1)
    ax.set_xticks(range(3))
    ax.set_xticklabels([x[1] for x in items], linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_xlim(-0.55, 2.4)
    ax.set_ylim(0, 2.0)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_yticklabels(["0", "0.5", "1", "1.5", "2"])
    ps.grid(ax, "y")
    ax.set_xlabel("True size of the modifications (× main effect)")
    ax.set_ylabel("Significant estimate, simulated\n(× main effect)", linespacing=1.1)
    SRC.add("b", pd.DataFrame([dict(true_size=k, significant_estimate_over_main_effect=M[k]["rho"], median_power=M[k]["median_power"],
                                    claims=M[k]["n_rho"]) for k, _, _ in items]))


def main():
    F = ps.Fig(60.0)
    F.label("a", 0.0, 0.0, "Modeled power at the source sample sizes",
            sub=f"{MX['n_claims']} claims with a numeric outcome and a stated sample size")
    panel_a(F, 0.0, 0.0)
    F.label("b", 100.0, 0.0, "Expected size after significance selection",
            sub="ratio to the main effect under three assumed sizes")
    panel_b(F, 100.0, 0.0)
    ps.save(F, "SuppFig3")
    SRC.save()


if __name__ == "__main__":
    main()
