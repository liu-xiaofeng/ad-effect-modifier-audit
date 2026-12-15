#!/usr/bin/env python3
"""Layout helper of Fig. 4 (make_fig4.py imports the labels, titles and layout from here). Run on its own it draws the earlier
stand-alone version of the figure (a Supplementary Fig. until 2026-12-02), saved as _claimtypes_standalone so that it cannot
overwrite a current figure. The claim types tested most often: every type (exposure, outcome, modifier family) with at
least three tested claims from at least two papers, each claim with the pooled estimates of its modification and of
its paired main effect. Display of existing claim-level estimates (plan CX-2,
provenance/posthoc_CX_cohort_examples_exposure_20261202.txt; results/posthoc/CX_ens/cx_claims.json). The rule that
selects the types uses the claim list only."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle4 as ps  # noqa: E402

ps.apply()
CX = json.load(open(HERE.parents[1] / "results/posthoc/CX_ens/cx_claims.json"))["cx2"]
# Types are grouped by modifier family, in the family order of Fig. 1b; within a family the order of the selection
# rule (most-tested first) is kept (the sort is stable). FGAP separates the families.
FAM_ORDER = ["amyloid", "apoe4", "sex", "clinical_stage", "age", "race_ethnicity", "education_reserve"]
CX = sorted(CX, key=lambda t: FAM_ORDER.index(t["type"][2]))
FGAP = 1.8


def fam_breaks(types):
    """Number of places in a column where the modifier family changes."""
    return sum(1 for a, b in zip(types, types[1:]) if a["type"][2] != b["type"][2])


def split(types, h):
    """Cut the list into two columns of similar height, never inside a family if a cut between families is as good."""
    hs = [h([x]) for x in types]
    cuts = [i for i in range(1, len(types)) if types[i - 1]["type"][2] != types[i]["type"][2]]
    cut = min(cuts, key=lambda i: abs(sum(hs[:i]) - sum(hs[i:])))
    return types[:cut], types[cut:]
SRC = ps.Source("_claimtypes_standalone")
NAME = {"tau_pet": "Tau PET", "fdg_pet": "FDG PET", "amyloid_pet": "Amyloid PET", "apoe4": "APOE ε4", "cog_domain": "cognitive domain",
        "cog_global": "global cognition", "vascular_metabolic": "Vascular or metabolic factor", "mri_hippocampus": "Hippocampal volume",
        "mri_wmh": "White-matter hyperintensities", "mri_structure_other": "Other structural MRI", "sex": "Sex", "age": "Age"}
BY = {"amyloid": "amyloid status", "sex": "sex", "apoe4": "APOE ε4", "clinical_stage": "clinical stage", "age": "age",
      "education_reserve": "education or reserve", "race_ethnicity": "race or ethnicity"}
MW = {"amyloid": "amyloid", "age": "age", "education_reserve": "education", "sex": "sex", "apoe4": "APOE ε4", "clinical_stage": "stage"}
XL = (-0.75, 0.75)
PITCH, HEAD, GAP = 2.75, 3.3, 2.1


def group(c, fam):
    s = str(c["stronger_in"] or "not stated").strip()
    s = re.sub(r"\bhigher M\b", f"higher {MW.get(fam, 'modifier')}", s)
    s = re.sub(r"\blower M\b", f"lower {MW.get(fam, 'modifier')}", s)
    s = {"females": "women", "males": "men"}.get(s.lower(), s)
    s = s.replace("ɛ", "ε").replace("APOE4", "APOE ε4").replace("APOE e4", "APOE ε4")
    s = re.sub(r"\s*\(.*?\)", "", s)
    s = {"CN": "cognitively normal", "low CR": "low cognitive reserve", "controls": "cognitively normal controls"}.get(s, s)
    s = re.sub(r"aMCI[- ]Aβ", "aMCI, Aβ", s)
    return s if len(s) <= 27 else s[:26].rstrip() + "…"


def title(t):
    x, y, fam = t
    yy = NAME.get(y, y)
    return f"{NAME.get(x, x)} → {yy[0].lower() + yy[1:] if not yy.startswith(('FDG', 'APOE')) else yy}, by {BY[fam]}"


def height(types):
    return sum(HEAD + PITCH * len(t["claims"]) + GAP for t in types) + FGAP * fam_breaks(types)


def column(F, x0, y0, types, H, first):
    ax = F.ax(x0 + 37.0, y0, 47.0, H)
    ax.set_ylim(H, 0)
    ax.set_xlim(*XL)
    ax.axvspan(-0.15, 0.15, color=ps.G5, lw=0, zorder=0)
    ax.axvline(0, color=ps.G2, lw=0.5, zorder=1)
    tr = ax.get_yaxis_transform()
    y = 0.0
    out = []
    prev = None
    for t in types:
        fam = t["type"][2]
        if prev is not None and fam != prev:
            y += FGAP
        prev = fam
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (-37.0 / 47.0, y + 0.45), 1.5 / 47.0, 2.2, transform=tr, fc=ps.FAMC[fam], ec="none", clip_on=False, zorder=3))
        ax.text(-34.6 / 47.0, y + 1.55, title(t["type"]), transform=tr, fontsize=5.8, fontweight="bold", ha="left", va="center")
        y += HEAD
        for k, c in enumerate(t["claims"]):
            yy = y + PITCH * (k + 0.5)
            if k % 2 == 0:
                ax.axhspan(yy - PITCH / 2, yy + PITCH / 2, color=ps.ZEBRA, lw=0, zorder=0, xmin=-37.0 / 47.0, clip_on=False)
            ax.text(-1.2 / 47.0, yy, group(c, fam), transform=tr, fontsize=5.4, ha="right", va="center", color=ps.INK)
            if not c["me"] or not c["r2"]:
                ax.text(0.0, yy, "no pooled estimate", fontsize=5.2, ha="center", va="center", color=ps.INK2)
            for key, col, ver, dy in (("me", ps.ME, c["v_me"], -0.42), ("r2", ps.MOD, "replicated" if c["replicated"] else c["v_r2"], 0.42)):
                if not c[key]:
                    continue
                b, lo, hi = c[key]
                ax.plot([max(lo, XL[0]), min(hi, XL[1])], [yy + dy] * 2, color=col, lw=0.9, solid_capstyle="butt", zorder=2)
                solid = ver == "replicated"
                ax.plot(b, yy + dy, "o", ms=3.3, mfc=col if solid else ps.WHITE, mec=col, mew=0.8, zorder=3)
            out.append(dict(claim_id=c.get("claim_id"), pmid=c.get("pmid"), type=title(t["type"]), stronger_in=group(c, fam), main_effect=(c["me"] or [None])[0],
                            me_lo90=(c["me"] or [None] * 3)[1], me_hi90=(c["me"] or [None] * 3)[2], verdict_me=c["v_me"],
                            modification=(c["r2"] or [None])[0], mod_lo90=(c["r2"] or [None] * 3)[1], mod_hi90=(c["r2"] or [None] * 3)[2],
                            verdict_modification="replicated" if c["replicated"] else c["v_r2"]))
        y += PITCH * len(t["claims"]) + GAP
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_xticklabels(["−0.5", "0", "0.5"])
    ax.set_xlabel("Pooled estimate in the claimed direction (s.d.)")
    ax.text(-1.2 / 47.0, -1.6, "group named as stronger", transform=tr, fontsize=5.4, ha="right", va="center", color=ps.INK2)
    return out


def main():
    A, B = split(CX, height)
    H = max(height(A), height(B))
    F = ps.Fig(H + 26.0)
    n_claims = sum(len(t["claims"]) for t in CX)
    F.label("", 0.0, 0.0, "Main effects of the most-tested claims are often detected; their modifications rarely replicate", dx=0.0,
            sub=f"all {len(CX)} claim types with at least three tested claims ({n_claims} claims); one row per claim, "
                "grouped by modifier family (color bars)")
    F.key(0.0, 8.6, [("dot", ps.ME, "main effect"), ("dot", ps.MOD, "claimed modification"), ("dot", ps.INK, "discovered"),
                      ("open", ps.INK, "not discovered"), ("line", ps.G2, "90% CI"), ("box", ps.G4, "±0.15 s.d.")], gap=2.6, size=5.6)
    rows = column(F, 0.0, 14.0, A, H, True) + column(F, 94.0, 14.0, B, H, False)
    ps.save(F, "_claimtypes_standalone")
    SRC.add("claims", pd.DataFrame(rows))
    SRC.save()


if __name__ == "__main__":
    main()
