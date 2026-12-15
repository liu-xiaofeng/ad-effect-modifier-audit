#!/usr/bin/env python3
"""Fig 4 | a (new 2026-12-14, plan MG-2): the sealed verdicts of the claimed modification by modifier family (281 paired
claims; results/posthoc/MG/mg.json), ordered by the share bounded small. b (2026-12-02): the claim types tested most often, one row per DISTINCT TEST: claims whose readings compile
into the same test (identical pooled estimates) are drawn once, with the number of claims that point to it. Selection rule as plan CX-2 (claim list only):
every (exposure, outcome, modifier family) type with at least three tested claims from at least two abstracts.
Data: results/posthoc/CX_ens/cx_claims.json (aggregates of existing claim-level estimates)."""
import json
import sys
from pathlib import Path

import pandas as pd
from matplotlib.patches import Rectangle

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle4 as ps  # noqa: E402
import claimtypes_layout as S2  # noqa: E402  (labels, titles and layout of the claim types)

ps.apply()
CX = S2.CX          # the 17 types grouped by modifier family, in the family order of Fig. 1b (see claimtypes_layout.py)
SRC = ps.Source("Fig4")
XL = (-0.75, 0.75)
PITCH, HEAD, GAP = 2.75, 3.2, 1.5
MG2 = json.load(open(ps.P4 / "results/posthoc/MG/mg.json"))["MG-2"]["ensemble"]
FAMN = {"sex": "Sex", "apoe4": "APOE ε4", "amyloid": "Amyloid status", "clinical_stage": "Clinical stage", "age": "Age",
        "race_ethnicity": "Race / ethnicity", "education_reserve": "Education / reserve"}
VERD = (("replicated", "replicated", ps.MOD), ("bounded_small", "bounded small", ps.tint(ps.MOD, 0.6)), ("inconclusive", "inconclusive", ps.G4))
PA_PITCH, PA_TOP = 3.3, 12.6          # panel a: row pitch and the offset of its first row below the panel label (mm)
PA = PA_TOP + PA_PITCH * len(MG2) + 6.0   # height of panel a


def panel_a(F, x0, y0):
    """Verdicts of the claimed modification by modifier family (ensemble, the 281 paired claims), as shares of each family
    with the counts in the segments; ordered by the share bounded small. Colors of the verdicts as in Fig. 3a."""
    fams = sorted(MG2, key=lambda f: (-MG2[f]["bounded_small"] / MG2[f]["n"], f))
    n = len(fams)
    assert sum(MG2[f]["n"] for f in fams) == 281
    ax = F.ax(x0 + 37.0, y0 + PA_TOP, 118.0, PA_PITCH * n)
    ax.set_xlim(0, 1)
    ax.set_ylim(n - 0.5, -0.5)
    ax.axis("off")
    rows = []
    for i, f in enumerate(fams):
        d, left = MG2[f], 0.0
        for k, lab, col in VERD:
            w = d[k] / d["n"]
            if w > 0:
                ax.barh(i, w, left=left, height=0.74, color=col, edgecolor=ps.WHITE, linewidth=0.6, zorder=2)
                if w >= 0.022:
                    ax.text(left + w / 2, i, f"{d[k]}", ha="center", va="center", fontsize=5.6, color=ps.on(col), fontweight="bold", zorder=3)
            left += w
            rows.append(dict(family=FAMN[f], verdict=lab, claims=d[k], n=d["n"], share=w))
        ax.add_patch(Rectangle((-37.0 / 118.0, i - 0.33), 1.5 / 118.0, 0.66, fc=ps.FAMC[f], ec="none", clip_on=False, zorder=3))
        ax.text(-34.6 / 118.0, i, FAMN[f], fontsize=5.8, fontweight="bold", ha="left", va="center", color=ps.INK, clip_on=False)
        ax.text(1.0 + 1.6 / 118.0, i, f"{100 * d['bounded_small'] / d['n']:.0f}%", fontsize=5.6, ha="left", va="center", color=ps.INK,
                fontweight="bold", clip_on=False)
        ax.text(1.0 + 12.0 / 118.0, i, f"of {d['n']}", fontsize=5.6, ha="left", va="center", color=ps.INK2, clip_on=False)
    ax.text(1.0 + 1.6 / 118.0, -1.05, "bounded small", fontsize=5.4, ha="left", va="center", color=ps.INK2, clip_on=False)
    F.key(x0 + 37.0, y0 + 9.0, [("box", c, lab) for _, lab, c in VERD], gap=2.6, size=5.6, plain=True)
    SRC.add("a", pd.DataFrame(rows))


def tests(t):
    """Group the claims of a type into distinct tests (identical pooled estimates of both readings), in claim order."""
    out = {}
    for c in t["claims"]:
        k = (json.dumps(c["me"]), json.dumps(c["r2"]))
        out.setdefault(k, []).append(c)
    return list(out.values())


def height(types):
    return sum(HEAD + PITCH * len(tests(t)) + GAP for t in types) + S2.FGAP * S2.fam_breaks(types)


def column(F, x0, y0, types, H, first):
    ax = F.ax(x0 + 37.0, y0, 47.0, H)
    ax.set_ylim(H, 0)
    ax.set_xlim(*XL)
    ax.axvspan(-0.15, 0.15, color=ps.G5, lw=0, zorder=0)
    ax.axvline(0, color=ps.G2, lw=0.5, zorder=1)
    tr = ax.get_yaxis_transform()
    y, out = 0.0, []
    prev = None
    for t in types:
        fam = t["type"][2]
        if prev is not None and fam != prev:
            y += S2.FGAP
        prev = fam
        ax.add_patch(Rectangle((-37.0 / 47.0, y + 0.45), 1.5 / 47.0, 2.2, transform=tr, fc=ps.FAMC[fam], ec="none", clip_on=False, zorder=3))
        ax.text(-34.6 / 47.0, y + 1.55, S2.title(t["type"]), transform=tr, fontsize=5.8, fontweight="bold", ha="left", va="center",
                zorder=5, bbox=dict(fc=ps.WHITE, ec="none", pad=0.5))      # the band and the zero line do not run through a title
        y += HEAD
        for k, cs in enumerate(tests(t)):
            c = cs[0]
            yy = y + PITCH * (k + 0.5)
            if k % 2 == 0:
                ax.axhspan(yy - PITCH / 2, yy + PITCH / 2, color=ps.ZEBRA, lw=0, zorder=0, xmin=-37.0 / 47.0, clip_on=False)
            labs = list(dict.fromkeys(S2.group(x, fam).replace("APOE ε4 ", "ε4 ") for x in cs))   # one spelling per group
            pre = labs[0].split(" ")[0] + " "
            if len(labs) > 1 and all(x.startswith(pre) and len(x) > len(pre) for x in labs):   # "ε4 carriers / homozygotes"
                labs = [labs[0]] + [x[len(pre):] for x in labs[1:]]
            lab = " / ".join(labs)
            lab = lab if len(lab) <= 27 else lab[:26].rstrip() + "…"
            ax.text(-1.2 / 47.0, yy, lab, transform=tr, fontsize=5.4, ha="right", va="center", color=ps.INK)
            if len(cs) > 1:
                ax.text(XL[1] - 0.02, yy, f"×{len(cs)}", fontsize=5.2, ha="right", va="center", color=ps.INK2)
            if not c["me"] or not c["r2"]:
                ax.text(0.0, yy, "no pooled estimate", fontsize=5.2, ha="center", va="center", color=ps.INK2, zorder=5,
                        bbox=dict(fc=ps.ZEBRA if k % 2 == 0 else ps.WHITE, ec="none", pad=0.5))
            for key, col, ver, dy in (("me", ps.ME, c["v_me"], -0.42), ("r2", ps.MOD, "replicated" if c["replicated"] else c["v_r2"], 0.42)):
                if not c[key]:
                    continue
                b, lo, hi = c[key]
                ax.plot([max(lo, XL[0]), min(hi, XL[1])], [yy + dy] * 2, color=col, lw=0.9, solid_capstyle="butt", zorder=2)
                for cut, xe, mk in ((lo < XL[0], XL[0], "<"), (hi > XL[1], XL[1], ">")):     # an interval that runs past the axis
                    if cut:
                        ax.plot(xe, yy + dy, mk, ms=2.6, mfc=col, mec="none", zorder=3, clip_on=False)
                ax.plot(b, yy + dy, "o", ms=3.3, mfc=col if ver == "replicated" else ps.WHITE, mec=col, mew=0.8, zorder=3)
            out.append(dict(type=S2.title(t["type"]), stronger_in=lab, claims=len(cs), claim_ids=";".join(str(x.get("claim_id")) for x in cs),
                            pmids=";".join(str(x.get("pmid")) for x in cs), main_effect=(c["me"] or [None])[0],
                            me_lo90=(c["me"] or [None] * 3)[1], me_hi90=(c["me"] or [None] * 3)[2], verdict_me=c["v_me"],
                            modification=(c["r2"] or [None])[0], mod_lo90=(c["r2"] or [None] * 3)[1], mod_hi90=(c["r2"] or [None] * 3)[2],
                            verdict_modification="replicated" if c["replicated"] else c["v_r2"]))
        y += PITCH * len(tests(t)) + GAP
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_xticklabels(["−0.5", "0", "0.5"])
    ax.set_xlabel("Pooled estimate in the claimed direction (s.d.)")
    ax.text(-1.2 / 47.0, -1.6, "group named as stronger", transform=tr, fontsize=5.4, ha="right", va="center", color=ps.INK2)
    return out


def main():
    # two columns of similar height, cut between two modifier families
    A, B = S2.split(CX, height)
    H = max(height(A), height(B))
    F = ps.Fig(H + 26.0 + PA)
    F.label("a", 0.0, 0.0, "How often can the data bound the difference between groups?",
            sub="verdicts of the claimed modification by modifier family: the 281 claims tested beside their main effect")
    panel_a(F, 0.0, 0.0)
    n_claims = sum(len(t["claims"]) for t in CX)
    n_tests = sum(len(tests(t)) for t in CX)
    F.label("b", 0.0, PA, "Overall associations and interactions in frequently tested claims",
            sub=f"the {len(CX)} claim types tested at least three times: {n_claims} claims, {n_tests} distinct tests; one row per test, "
                "×k = claims that compile into it; grouped by modifier family")
    F.key(4.4, PA + 8.6, [("dot", ps.ME, "main effect"), ("dot", ps.MOD, "claimed modification"), ("dot", ps.INK, "discovered"),
                      ("open", ps.INK, "not discovered"), ("line", ps.G2, "90% CI"), ("box", ps.G4, "±0.15 s.d.")], gap=2.6, size=5.6)
    rows = column(F, 0.0, PA + 14.0, A, H, True) + column(F, 94.0, PA + 14.0, B, H, False)
    ps.save(F, "Fig4")
    SRC.add("b", pd.DataFrame(rows))
    SRC.save()


if __name__ == "__main__":
    main()
