#!/usr/bin/env python3
"""Supplementary Fig 2 (Supplementary Fig 1 until 2026-12-13; Nature Communications has no Extended Data) | The implied relative size r* recovers planted truths, where the raw replication rate does not.
Development data only (simulated literatures of the 276 testable claims, 200 per scenario).
  a  r* (median, IQR) vs the planted size; literatures in which claims share participants; joint-option power simulation
     (results/methods/pc_step1.json)
  b  raw replication rate and c  r*, when the sample is halved (results/methods/m12_results.json: H50 vs POWER) or the
     outcome is measured with reliability 0.7 / 0.5 (results/methods/m2own_results.json)"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle4 as ps  # noqa: E402

ps.apply()
R = ps.P4 / "results/methods"
PC = json.load(open(R / "pc_step1.json"))
M1 = json.load(open(R / "m12_results.json"))
M2 = json.load(open(R / "m2own_results.json"))["M2"]
SRC = ps.Source("SuppFig2")


def panel_a(F):
    ax = F.ax(14.0, 10.0, 62.0, 34.0)
    sc = [("H0", "None", 0.0), ("H50", "0.5", 0.5), ("H100", "1", 1.0), ("MIX", "Mixture", None), ("HET", "Spread", None)]
    rows = []
    for i, (k, lab, tgt) in enumerate(sc):
        d = PC[k]
        t = d["target"]
        ps.oracle(ax, i, t if k != "H0" else 0.0, half=0.28)
        if k == "H0":
            ax.annotate("", xy=(i, 0.1), xytext=(i, 0.25), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=ps.MOD, mutation_scale=6))
            ps.pt(ax, i, 0.25, c=ps.MOD, ms=3.6)
            ax.text(i + 0.18, 0.27, "below 0.25 in\nall literatures", fontsize=5.6, va="bottom", linespacing=1.1)
        else:
            ps.pt(ax, i, d["median"], d["iqr"][0], d["iqr"][1], c=ps.MOD, ms=3.6)
        rows.append(dict(scenario=k, label=lab, target=t, median_rstar=d["median"], iqr_lo=d["iqr"][0], iqr_hi=d["iqr"][1],
                         share_below_grid=d["share_below_grid"], ci_coverage=d["coverage_B"], mean_replications=d["mean_R"]))
    ps.cats(ax, [s[1] for s in sc], axis="x")
    ax.set_ylim(-0.02, 1.12)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_ylabel("Implied size r*")
    ax.set_xlabel("Planted size of the modifications (× own main effect)")
    F.key(14.0, 7.4, [("dot", ps.MOD, "implied size r* (median, IQR)"), ("tick", ps.ORACLE, "planted size")], gap=2.4, size=5.6)
    SRC.add("a", pd.DataFrame(rows))


def conds():
    return [("Full", M1["H50"], "sample"), ("Half", M1["POWER"], "sample"),
            ("1.0", M2["clean_same"], "reliability"), ("0.7", M2["noise70own"], "reliability"), ("0.5", M2["noise50own"], "reliability")]


def panel_b(F):
    ax = F.ax(14.0, 10.0, 64.0, 34.0)
    rows = []
    shade = {"Full": (ps.STEEL, 0.0), "Half": (ps.STEEL, 0.45), "1.0": (ps.TEAL, 0.0), "0.7": (ps.TEAL, 0.35), "0.5": (ps.TEAL, 0.62)}
    for i, (lab, d, kind) in enumerate(conds()):
        x = i + (0.4 if kind == "reliability" else 0)
        ax.bar(x, d["raw_rate"], width=0.66, color=ps.tint(*shade[lab]), lw=0, zorder=2)
        ax.text(x, d["raw_rate"] + 0.004, f"{100 * d['raw_rate']:.0f}%" if d["raw_rate"] >= 0.02 else f"{100 * d['raw_rate']:.1f}%",
                ha="center", va="bottom", fontsize=5.6)
        rows.append(dict(condition=f"{kind} {lab}", raw_replication_rate=d["raw_rate"], mean_replications=d["mean_R"]))
    ax.set_xticks([0, 1, 2.4, 3.4, 4.4])
    ax.set_xticklabels([c[0] for c in conds()])
    ax.set_ylim(0, 0.17)
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    ax.set_yticklabels(["0", "5%", "10%", "15%"])
    ax.set_ylabel("Replication rate")
    ps.grid(ax, "y")
    ax.text(0.5, -0.2, "Sample", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.0)
    ax.text(3.4, -0.2, "Outcome reliability", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.0)
    SRC.add("a", pd.DataFrame(rows))


def panel_c(F):
    ax = F.ax(110.0, 10.0, 64.0, 34.0)
    rows = []
    for i, (lab, d, kind) in enumerate(conds()):
        x = i + (0.4 if kind == "reliability" else 0)
        ps.pt(ax, x, d["median"], d["iqr"][0], d["iqr"][1], c=ps.MOD, ms=3.4)
        rows.append(dict(condition=f"{kind} {lab}", median_rstar=d["median"], iqr_lo=d["iqr"][0], iqr_hi=d["iqr"][1], ci_coverage=d["coverage"]))
    ax.axhline(0.5, color=ps.ORACLE, lw=0.8, zorder=0)
    ax.set_xticks([0, 1, 2.4, 3.4, 4.4])
    ax.set_xticklabels([c[0] for c in conds()])
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_ylabel("Implied size r*")
    ax.text(0.5, 0.55, "planted 0.5", fontsize=5.6, ha="center", va="bottom")
    ax.text(0.5, -0.2, "Sample", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.0)
    ax.text(3.4, -0.2, "Outcome reliability", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.0)
    SRC.add("b", pd.DataFrame(rows))


def main():
    F = ps.Fig(58.0)
    # 2026-12-02: the former panel a (r* against the planted size) is a main-text panel (Fig. 2c since 2026-12-13); panel_a() is kept unused
    F.label("a", 0.0, 0.0, "Replication rates in simulations", sub="planted size 0.5 throughout; 200 simulated literatures per condition")
    panel_b(F)
    F.label("b", 96.0, 0.0, "Implied size stays near 0.5", sub="same literatures as a")
    panel_c(F)
    ps.save(F, "SuppFig2")
    SRC.save()


if __name__ == "__main__":
    main()
