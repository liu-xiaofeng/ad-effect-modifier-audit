#!/usr/bin/env python3
"""Fig 1 | Effect-modifier claims are common in AD imaging abstracts and can be typed and tested in cohorts their abstracts
did not name. v3 (2026-12-01, house style): panel a states the question and walks ONE claim through the study in three
steps (a paper claims a difference between groups -> ten other cohorts -> two tests on the same participants), with the
words of the claim color-matched to the fields of its record; b-e each carry one finding.
Main-text annotation = ensemble_v1 (addendum A3). Numbers from figdata.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.image as mpimg
from matplotlib.patches import Polygon, Rectangle

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle4 as ps  # noqa: E402
import schem4 as sc  # noqa: E402

ps.apply()
J = json.load(open(HERE / "figdata.json"))
F1 = J["fig1"]
AN = J["analysis"]["ensemble"]
SRC = ps.Source("Fig1")
FAM = {"sex": "Sex", "apoe4": "APOE ε4", "amyloid": "Amyloid status", "clinical_stage": "Clinical stage",
       "age": "Age", "race_ethnicity": "Race / ethnicity", "education_reserve": "Education / reserve", "other": "Other"}
# parts of a claim (panel a only): exposure, outcome, the group difference
C_X, C_Y, C_M = ps.tint(ps.AMBER, 0.45), ps.tint(ps.SKY, 0.45), ps.tint(ps.MOD, 0.62)


# ------------------------------------------------------------------------------------------------ a: one claim, three steps
def col_head(ax, x, y, n, text):
    sc.stepno(ax, x + 1.7, y, n, r=1.7)
    sc.txt(ax, x + 4.6, y - 0.05, text, size=7.0, bold=True, ha="left")


def big(ax, x, y, number, line1, line2=None, color=ps.INK):
    sc.txt(ax, x, y, number, size=11.0, bold=True, ha="left", color=color)
    xx = x + ps.tw(number, 11.0, True) + 1.4
    sc.txt(ax, xx, y + (1.5 if line2 else 0.0), line1, size=5.9, ha="left")
    if line2:
        sc.txt(ax, xx, y - 1.7, line2, size=5.6, ha="left", color=ps.INK2)


def slopes(ax, x, y, w, h, kind):
    """Mini plot of memory decline against amyloid. kind: 'claimed' (lines far apart), 'found' (close), 'main' (one line)."""
    sc.mini_axes(ax, x, y, w, h, lw=0.5)
    x0, x1 = x + 1.0, x + w - 0.6
    if kind == "main":
        # binary exposure (APOE e4 non-carriers, carriers): two jittered clusters around the line
        rng = np.random.default_rng(4)
        u = np.r_[rng.uniform(0.04, 0.20, 9), rng.uniform(0.80, 0.96, 9)]
        v = 0.14 + 0.60 * u + rng.normal(0, 0.085, u.size)
        ax.plot(x0 + u * (x1 - x0), y + 0.8 + np.clip(v, 0.03, 0.97) * (h - 1.6), "o", ms=1.5, mfc=ps.tint(ps.ME, 0.5), mec="none", zorder=3)
        ax.plot([x0, x1], [y + 0.8 + 0.17 * (h - 1.6), y + 0.8 + 0.74 * (h - 1.6)], color=ps.ME, lw=1.4, solid_capstyle="round", zorder=4)
        sc.txt(ax, x1, y + h * 0.20, "everyone", size=5.3, ha="right", color=ps.ME, bold=True)
        return
    top, low = (0.95, 0.34) if kind == "claimed" else (0.80, 0.60)
    ax.plot([x0, x1], [y + 1.0, y + 1.0 + top * (h - 1.8)], color=ps.MOD, lw=1.4, solid_capstyle="round", zorder=4)
    ax.plot([x0, x1], [y + 1.0, y + 1.0 + low * (h - 1.8)], color=ps.G2, lw=1.4, solid_capstyle="round", zorder=4)
    sc.txt(ax, x + w * 0.34, y + h * (0.84 if kind == "claimed" else 0.78), "women", size=5.3, color=ps.MOD, bold=True)
    sc.txt(ax, x1, y + h * (0.16 if kind == "claimed" else 0.30), "men", size=5.3, ha="right", color=ps.G1, bold=True)


def axis_names(ax, x, y, w, h):
    sc.txt(ax, x + w / 2, y - 1.5, "APOE ε4", size=5.1, color=ps.INK2)
    sc.txt(ax, x - 1.5, y + h / 2, "amyloid", size=5.1, color=ps.INK2, rotation=90)


def test_card(ax, x, y, w, h, color, title, question, kind):
    sc.container(ax, x, y, w, h, color, lw=1.0, f=0.93)
    ax.add_patch(Rectangle((x + 1.8, y + h - 3.9), 1.7, 1.7, fc=color, ec="none", zorder=5))
    sc.txt(ax, x + 4.4, y + h - 3.1, title, size=6.0, bold=True, ha="left")
    sc.txt(ax, x + 1.8, y + h - 6.6, question, size=5.5, ha="left", color=ps.INK2)
    px, py, pw, ph = x + 5.2, y + 4.4, w - 8.0, h - 14.6
    slopes(ax, px, py, pw, ph, kind)
    axis_names(ax, px, py, pw, ph)


USE_LOGOS = True                       # False: marker shapes in place of the logos (the code release has no logo files)
LOGOS = HERE / "assets" / "logos"      # trademarks of their owners; sources in assets/logos/SOURCES.txt
READERS = (("claude", "D", "Claude Opus 5.5"), ("qwen", "s", "Qwen3.8"), ("gemma", "^", "Gemma 4"))
TILE_H, TILE_FS = 4.4, 5.3
LOGO_IMS = []                          # the logo images, so that the vector files can embed them at full resolution


def tile_w(name):
    return 0.9 + (TILE_H - 1.0) + 0.9 + ps.tw(name, TILE_FS) + 1.7


def reader_tile(ax, x, y, key, marker, name):
    """One reader of the abstracts: a white pill with the logo of the model (or, without the file, the marker shape that
    stands for the model in panel e and Fig. 3g) and its name. Returns the x of the centre of the pill."""
    w, s = tile_w(name), TILE_H - 1.0
    sc.box(ax, x, y, w, TILE_H, fc=ps.WHITE, ec=ps.G2, lw=0.5, r=TILE_H / 2, z=5)
    f = LOGOS / f"{key}.png"
    if USE_LOGOS and f.exists():
        xl, yl = ax.get_xlim(), ax.get_ylim()
        LOGO_IMS.append(ax.imshow(mpimg.imread(f), extent=(x + 0.9, x + 0.9 + s, y + 0.5, y + 0.5 + s), aspect="auto",
                                  zorder=7, interpolation="antialiased"))
        ax.set_xlim(xl)
        ax.set_ylim(yl)
    else:
        ax.plot(x + 0.9 + s / 2, y + TILE_H / 2, marker, ms=3.4, mfc=ps.INK, mec="none", zorder=7)
    sc.txt(ax, x + 0.9 + s + 0.9, y + TILE_H / 2 - 0.05, name, size=TILE_FS, ha="left", z=8)
    return x + w / 2


def panel_a(F, y_top):
    """v5 (2026-12-08): the three actors of the audit are drawn as its three steps - language models read (the three
    models carry the marker shapes they have in panel e and in Fig. 3g), fixed code compiles the tests, and the two
    tests run on the same participants - with the human audit as a line below."""
    W, H = 180.0, 69.3
    REC = 18.0                                   # height of the record card (a header row and four fields)
    ax = F.canvas(0.0, y_top, W, H)
    yh, y1, y0 = H - 2.6, H - 6.4, 13.0          # column heads; top of the cards; bottom of the cards
    hc = y1 - y0
    # ---------------------------------------------------------------- 1 language models read the claim
    col_head(ax, 0.0, yh, 1, "Language models read the claim into a typed record")
    w1 = 39.0
    ya = y1 - 17.6                               # bottom of the abstract card
    for k in (2, 1):
        sc.card(ax, k * 0.9, ya + k * 0.8, w1 - 1.8, 16.0, ec=ps.G4, r=0.9, z=1)
    sc.card(ax, 0.0, ya, w1 - 1.8, 16.0, ec=ps.G1, lw=0.6, r=0.9, z=2)
    sc.txt(ax, 2.0, y1 - 3.6, "Abstract", size=5.3, ha="left", color=ps.INK2)
    ax.plot([11.5, 33.5], [y1 - 3.6] * 2, color=ps.G4, lw=0.9, solid_capstyle="butt", zorder=3)
    yl = y1 - 7.6
    sc.marked(ax, 2.0, yl, [("“Inheritance of an ", None, False), ("APOE4 allele", C_X, True)])
    sc.marked(ax, 2.0, yl - 3.6, [("was associated with higher", None, False)])
    sc.marked(ax, 2.0, yl - 7.2, [("amyloid burden", C_Y, True), (" only in women", C_M, True), (".”", None, False)])
    # the readers: three language models read the abstract in parallel. Their pills are staggered (two above, one
    # below between them). For this abstract the three readings differed, so, as for every such abstract, it was read
    # again, blind: the three lines join, and one arrow leads to the ensemble record.
    yrec = y0 + REC                              # top of the record card
    wcard = w1 - 1.8
    (kc, mc, nc), (kq, mq, nq), (kg, mg, ng) = READERS
    x_c, x_g = 0.0, wcard - tile_w(ng)           # Claude at the left edge, Gemma at the right edge of the cards
    x_q = (tile_w(nc) + x_g) / 2 - tile_w(nq) / 2    # Qwen centred under the gap between them
    y_up = ya - 1.8 - TILE_H
    y_lo = y_up - 0.9 - TILE_H
    cxs = (reader_tile(ax, x_c, y_up, kc, mc, nc), reader_tile(ax, x_q, y_lo, kq, mq, nq),
           reader_tile(ax, x_g, y_up, kg, mg, ng))
    yj = yrec + 1.7                              # the join
    for cx_ in cxs:
        ax.plot([cx_, cx_], [ya - 0.35, yj], color=ps.G1, lw=0.6, solid_capstyle="round", zorder=3)
    ax.plot([cxs[0], cxs[2]], [yj, yj], color=ps.G1, lw=0.6, solid_capstyle="round", zorder=3)
    sc.arrow(ax, (cxs[1], yj), (cxs[1], yrec + 0.35), lw=0.6, color=ps.G1, ms=4.5)
    # the same claim as a typed record: the fields carry the colors of the words above
    sc.card(ax, 0.0, y0, wcard, REC, ec=ps.G1, lw=0.6, r=0.9, z=2)
    sc.txt(ax, 2.0, y0 + REC - 2.3, "Ensemble record", size=5.3, bold=True, ha="left")
    sc.txt(ax, wcard - 1.6, y0 + REC - 2.3, "read again, blind", size=5.3, ha="right", color=ps.INK2)
    ax.plot([1.4, wcard - 1.4], [y0 + REC - 4.3] * 2, color=ps.G4, lw=0.5, zorder=3)
    rows = [("exposure", "APOE ε4", C_X), ("outcome", "amyloid PET", C_Y), ("differs by", "sex", C_M), ("stronger in", "women", C_M)]
    for i, (k, v, c) in enumerate(rows):
        yy = y0 + 14.6 - 2.3 - i * 3.3
        sc.txt(ax, 2.0, yy, k, size=5.4, ha="left", color=ps.INK2)
        wv = ps.tw(v, 5.4, True) + 2.2
        sc.fpill(ax, w1 - 3.6 - wv, yy - 1.45, wv, 2.9, v, c, size=5.4, color=ps.INK)
    # what the claim says, drawn
    xp, wp = w1 + 1.4, 25.6
    sc.container(ax, xp, yrec, wp, y1 - yrec, ps.MOD, lw=1.0, f=0.93)
    sc.txt(ax, xp + 1.8, y1 - 3.1, "Implied comparison", size=6.0, bold=True, ha="left")
    sc.txt(ax, xp + 1.8, y1 - 6.6, "stronger in women", size=5.5, ha="left", color=ps.INK2)
    slopes(ax, xp + 5.2, yrec + 4.4, wp - 7.6, y1 - yrec - 14.6, "claimed")
    axis_names(ax, xp + 5.2, yrec + 4.4, wp - 7.6, y1 - yrec - 14.6)
    t3, tn = F1["T3"]["interaction_reported"]["n"], F1["abstracts"]["corpus"]
    sc.txt(ax, xp, y0 + 12.0, f"{t3:,}", size=11.0, bold=True, ha="left", color=ps.MOD)
    sc.txt(ax, xp, y0 + 6.6, "such claims", size=5.9, ha="left")
    sc.txt(ax, xp, y0 + 3.4, f"in {tn:,} abstracts", size=5.6, ha="left", color=ps.INK2)
    x1e = xp + wp
    # ---------------------------------------------------------------- 2 fixed code compiles the tests
    xb, wb = x1e + 5.4, 33.6
    col_head(ax, xb, yh, 2, "Fixed code compiles tests")
    sc.harrow(ax, x1e + 0.9, xb - 0.9, y0 + hc * 0.62)
    coh = [("ADNI", None), ("ADNI-DoD", ps.SAND), ("A4/LEARN", ps.AMBER), ("AIBL", ps.OLIVE), ("HABS", ps.CORAL), ("HABS-HD", ps.ROSE),
           ("MCSA", ps.VIOLET), ("OASIS-3", ps.SKY), ("U.S. POINTER", ps.MINT), ("SCAN", ps.STEEL)]
    pw_, ph_ = (wb - 1.6) / 2, 4.6
    gy = (hc - REC - 5 * ph_) / 4
    for i, (c, col) in enumerate(coh):
        cx = xb + (i % 2) * (pw_ + 1.6)
        cy_ = y1 - ph_ - (i // 2) * (ph_ + gy)
        if col is None:        # the cohort named in the abstract is not used for this claim
            sc.box(ax, cx, cy_, pw_, ph_, fc=ps.WHITE, ec=ps.G2, lw=0.6, r=ph_ / 2, z=3, ls=(0, (2, 1.4)))
            sc.txt(ax, cx + pw_ / 2, cy_ + ph_ / 2 - 0.05, c, size=5.8, color=ps.G2, bold=True)
            ax.plot([cx + 3.0, cx + pw_ - 3.0], [cy_ + ph_ / 2] * 2, color=ps.G1, lw=0.7, zorder=7)
        else:
            sc.fpill(ax, cx, cy_, pw_, ph_, c, ps.tint(col, 0.30), size=5.8, color=ps.INK)
    sc.txt(ax, xb, y0 + 12.0, "6,589", size=11.0, bold=True, ha="left")
    sc.txt(ax, xb + ps.tw("6,589", 11.0, True) + 1.4, y0 + 11.8, "participants", size=5.9, ha="left")
    sc.txt(ax, xb, y0 + 6.6, "Cohorts named in the abstract", size=5.6, ha="left", color=ps.INK2)
    sc.txt(ax, xb, y0 + 3.4, "are left out; if none, ADNI is.", size=5.6, ha="left", color=ps.INK2)
    sc.txt(ax, xb, y0 + 0.2, "Tests built on 7,787 others (8 cohorts)", size=5.6, ha="left", color=ps.INK2)
    # ---------------------------------------------------------------- 3 two tests on the same participants
    xc = xb + wb + 5.4
    col_head(ax, xc, yh, 3, "Two tests on the same participants")
    sc.harrow(ax, xb + wb + 0.9, xc - 0.9, y0 + hc * 0.62)
    wc = (W - 0.7 - xc - 2.4) / 2
    hcard = hc - REC
    test_card(ax, xc, y1 - hcard, wc, hcard, ps.MOD, "The claimed difference", "Is the link stronger in women?", "found")
    test_card(ax, xc + wc + 2.4, y1 - hcard, wc, hcard, ps.ME, "Its own main effect", "Is APOE ε4 linked to amyloid?", "main")
    # read-out: the size of the differences
    sc.txt(ax, xc, y0 + 11.8, "Read-out: how large are the differences?", size=5.9, bold=True, ha="left")
    rx0, rx1, ry = xc + 1.0, W - 14.6, y0 + 5.8
    ax.plot([rx0, rx1], [ry, ry], color=ps.INK, lw=0.7, zorder=4)
    for f in (0, 0.25, 0.5, 0.75, 1.0):
        ax.plot([rx0 + f * (rx1 - rx0)] * 2, [ry, ry + (1.5 if f in (0, 1.0) else 0.9)], color=ps.INK, lw=0.6, zorder=4)
    px = rx0 + 0.3 * (rx1 - rx0)
    ax.add_patch(Polygon([[px, ry + 0.5], [px - 1.25, ry + 3.0], [px + 1.25, ry + 3.0]], closed=True, fc=ps.MOD, ec="none", zorder=5))
    sc.txt(ax, rx0, ry - 2.2, "none", size=5.4, ha="left", color=ps.INK2)
    sc.txt(ax, rx1, ry - 2.2, "as large as the main effect", size=5.4, ha="right", color=ps.INK2)
    sc.txt(ax, rx1 + 1.6, ry + 0.6, "implied", size=5.4, ha="left", color=ps.MOD, bold=True)
    sc.txt(ax, rx1 + 1.6, ry - 2.0, "size", size=5.4, ha="left", color=ps.MOD, bold=True)
    # ---------------------------------------------------------------- what the study adds, and who checks the reading
    sc.box(ax, 0.0, 0.0, W, 10.6, fc=sc.SOFT, ec="none", r=1.4, z=0)
    sc.txt(ax, 2.4, 7.6, "What this study adds", size=6.5, bold=True, ha="left")
    items = [(ps.INK, "a literature’s claims, read by language models"), (ps.ME, "each claim beside its own main effect"),
             (ps.MOD, "the magnitude of group differences")]
    xx = 30.0
    for c, s in items:
        ax.add_patch(Rectangle((xx, 6.75), 1.7, 1.7, fc=c, ec="none", zorder=5))
        sc.txt(ax, xx + 2.7, 7.6, s, size=5.9, ha="left")
        xx += 2.7 + ps.tw(s, 5.9) + 6.2
    sc.txt(ax, 2.4, 3.1, "People audit", size=6.5, bold=True, ha="left")
    sc.txt(ax, 30.0, 3.1, "annotators coded 120 abstracts (e) and judged the 281 compiled tests against their abstracts: "
                          "13 strict, 172 related, 96 not a test", size=5.9, ha="left")
    return H - 9.0



def pct(k, n):
    """percentage of a count, rounded half up from the exact ratio (not from a rounded share)"""
    from decimal import ROUND_HALF_UP, Decimal
    return int(Decimal(100 * k / n).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

# ------------------------------------------------------------------------------------------------ b: how common
def panel_b(F, x0, y0):
    t1 = F1["T1"]
    axp = F.ax(x0 + 20.2, y0 + 8.4, 66.8, 3.6)
    axp.barh(0, t1["p"], height=1.0, color=ps.MOD, edgecolor="none")
    axp.barh(0, 1 - t1["p"], left=t1["p"], height=1.0, color=ps.G4, edgecolor="none")
    axp.set_xlim(0, 1)
    axp.set_ylim(-0.5, 0.5)
    axp.axis("off")
    axp.text(t1["p"] / 2, 0, f"{pct(t1['k'], t1['n'])}% make such a claim", ha="center", va="center", fontsize=5.8, color=ps.WHITE,
             fontweight="bold")
    axp.text(1.0 - 0.012, 0, f"{t1['n']:,} abstracts", ha="right", va="center", fontsize=5.6, color=ps.INK)
    F.text(x0 + 18.8, y0 + 10.2, "Abstracts", fontsize=6.0, ha="right", va="center")
    ax = F.ax(x0 + 20.2, y0 + 14.6, 66.8, 24.0)
    T6 = F1["T6"]
    mod = {f: T6[f]["M-sub"] + T6[f]["M-cont"] + T6[f]["U-nodirection"] for f in T6}
    nul = {f: T6[f]["M-null"] for f in T6}
    order = sorted([f for f in T6 if f != "other"], key=lambda f: -(mod[f] + nul[f])) + ["other"]
    rows = []
    for i, f in enumerate(order):
        ax.barh(i, mod[f], height=0.74, color=ps.FAMC[f], edgecolor="none", zorder=2)
        ax.barh(i, nul[f], left=mod[f], height=0.74, color=ps.tint(ps.FAMC[f], 0.62), edgecolor=ps.WHITE, linewidth=0.5, zorder=2)
        ax.text(mod[f] + nul[f] + 9, i, f"{mod[f] + nul[f]}", va="center", ha="left", fontsize=5.6)
        rows.append(dict(family=f, claimed_modification=mod[f], claimed_no_modification=nul[f]))
    ps.cats(ax, [FAM[f] for f in order], axis="y", pad=0.55)
    ps.grid(ax, "x")
    ax.set_xlim(0, 620)
    ax.set_xticks([0, 200, 400, 600])
    ax.set_xlabel("Claims")
    F.key(x0 + 55.0, y0 + 28.0, [("box", ps.G1, "effect differs (full color)")], size=5.8, plain=True)
    F.key(x0 + 55.0, y0 + 31.2, [("box", ps.G4, "effect does not differ (pale)")], size=5.8, plain=True)
    assert sum(mod.values()) == F1["T3"]["interaction_reported"]["n"] and sum(nul.values()) == F1["T3null"]["null_test"]["n"]
    SRC.add("b", pd.DataFrame(rows))
    SRC.add("b_abstracts", pd.DataFrame([t1]))


# ------------------------------------------------------------------------------------------------ c: evidence
def seg_bar(ax, y, parts, height=0.62, bold=False):
    """100% stacked bar. parts = [(share, color, label inside)]. Returns the left edges."""
    left, edges = 0.0, []
    for p, c, lab in parts:
        ax.barh(y, p, left=left, height=height, color=c, edgecolor=ps.WHITE, linewidth=0.7)
        if lab:
            ax.text(left + p / 2, y, lab, ha="center", va="center", fontsize=5.8, color=ps.on(c), fontweight="bold" if bold else "normal")
        edges.append((left, left + p))
        left += p
    return edges


def panel_c(F, x0, y0):
    ax = F.ax(x0 + 2.0, y0 + 5.0, 82.0, 35.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(3.15, -2.0)
    ax.axis("off")
    T3, tn, t2 = F1["T3"], F1["T3null"], F1["T2"]
    keys = [("interaction_reported", ps.EVC["interaction_reported"], "interaction test\nreported"),
            ("interaction_methods_only", ps.EVC["interaction_methods_only"], "test mentioned,\nno result"),
            ("subgroup_contrast", ps.EVC["subgroup_contrast"], "subgroup\ncontrast"), ("comparative_unspecified", ps.EVC["comparative_unspecified"], "not\nstated")]
    n = T3["interaction_reported"]["n"]
    ax.text(0, -1.72, f"Claims that an effect differs (n = {n:,})", ha="left", va="center", fontsize=6.0, fontweight="bold")
    e = seg_bar(ax, 0, [(T3[k]["p"], c, f"{pct(T3[k]['k'], T3[k]['n'])}%") for k, c, _ in keys], bold=True)
    for (a, b), (_, _, lab) in zip(e, keys):
        ax.text((a + b) / 2, -0.44, lab, ha="center", va="bottom", fontsize=5.6, linespacing=1.05)
    a, b = e[1][0], e[3][1]
    yb = 0.48
    ax.plot([a + 0.004, a + 0.004, b - 0.004, b - 0.004], [yb, yb + 0.13, yb + 0.13, yb], color=ps.INK, lw=0.6, clip_on=False)
    ax.text((a + b) / 2, yb + 0.22, f"{pct(T3['interaction_reported']['n'] - T3['interaction_reported']['k'], T3['interaction_reported']['n'])}% do not report an interaction test result", ha="center",
            va="top", fontsize=5.8)
    ax.text(0, 1.72, f"Claims that an effect does not differ (n = {tn['null_test']['n']})", ha="left", va="center", fontsize=6.0,
            fontweight="bold")
    e2 = seg_bar(ax, 2.78, [(tn["null_test"]["p"], ps.EVC["interaction_reported"], f"{pct(tn['null_test']['k'], tn['null_test']['n'])}%"),
                            (tn["null_similar"]["p"], ps.G4, f"{pct(tn['null_similar']['k'], tn['null_similar']['n'])}%")], height=0.56, bold=True)
    ax.text(e2[0][1] / 2, 2.36, "cite a test", ha="center", va="bottom", fontsize=5.6)
    ax.text((e2[1][0] + e2[1][1]) / 2, 2.36, "say only that the effects were ‘similar’", ha="center", va="bottom", fontsize=5.6)
    SRC.add("c", pd.DataFrame([dict(evidence=k, **T3[k]) for k, _, _ in keys] + [dict(evidence="no modification: " + k, **v) for k, v in tn.items()]
                              + [dict(evidence="stronger group not stated", **t2)]))


# ------------------------------------------------------------------------------------------------ d: from claims to tests
def ribbon(ax, xa0, xa1, ya, xb0, xb1, yb, fc, alpha=0.6, z=1):
    """Flow band from the segment [xa0, xa1] at height ya down to [xb0, xb1] at height yb (smooth sides)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MP
    ym = (ya + yb) / 2
    verts = [(xa0, ya), (xa0, ym), (xb0, ym), (xb0, yb), (xb1, yb), (xb1, ym), (xa1, ym), (xa1, ya), (xa0, ya)]
    codes = [MP.MOVETO, MP.CURVE4, MP.CURVE4, MP.CURVE4, MP.LINETO, MP.CURVE4, MP.CURVE4, MP.CURVE4, MP.CLOSEPOLY]
    ax.add_patch(PathPatch(MP(verts, codes), fc=fc, ec="none", alpha=alpha, zorder=z))


def panel_d(F, x0, y0):
    """v4: a flow. Top, the 1,804 claims by modifier family (family hues of panel b); each family splits into the claims
    that could be tested in a cohort the abstract did not name (left block) and those that could not (right block).
    Bottom, what the 427 testable claims are."""
    W, H = 90.0, 35.0
    WD = 86.0                                          # width of the flow: its right edge is that of panel b
    ax = F.canvas(x0 + 1.0, y0 + 2.9, W, H)
    T4, T5 = F1["T4"], F1["T5"]
    allp = T4["all 7 families"]
    fams = sorted([f for f in T4 if f != "all 7 families"], key=lambda f: -T4[f]["n"])
    gap = 1.6
    u = (WD - gap) / allp["n"]                       # mm per claim
    yt0, yt1, yb0, yb1 = 26.6, 30.0, 12.4, 15.8        # top bar and middle bar (bottom, top)
    xt = 0.0                                           # running left edge, top bar
    xk, xn = 0.0, allp["k"] * u + gap                  # running left edges of the testable and not-testable blocks
    ax.add_patch(Rectangle((xn, yb0), (allp["n"] - allp["k"]) * u, yb1 - yb0, fc=ps.G4, ec="none", zorder=3))
    short = {"clinical_stage": "Stage", "education_reserve": "Education", "race_ethnicity": "Race / ethnicity"}
    for f in fams:
        n, k, c = T4[f]["n"], T4[f]["k"], ps.FAMC[f]
        w = n * u
        ax.add_patch(Rectangle((xt, yt0), w, yt1 - yt0, fc=c, ec=ps.WHITE, lw=0.6, zorder=4))
        ribbon(ax, xt, xt + k * u, yt0, xk, xk + k * u, yb1, c, alpha=0.62, z=2)
        ribbon(ax, xt + k * u, xt + w, yt0, xn, xn + (n - k) * u, yb1, ps.tint(c, 0.55), alpha=0.50, z=1)
        ax.add_patch(Rectangle((xk, yb0), k * u, yb1 - yb0, fc=c, ec=ps.WHITE, lw=0.4, zorder=4))
        name = FAM[f]
        for cand in (name, short.get(f, name)):
            if ps.tw(cand, 5.6, True) + 1.2 <= w:
                sc.txt(ax, xt + w / 2, (yt0 + yt1) / 2 - 0.05, cand, size=5.6, bold=True, color=ps.on(c))
                break
        else:                                          # too narrow: label above the bar with a short leader
            xc = xt + w / 2
            ax.plot([xc, xc], [yt1, yt1 + 1.0], color=c, lw=0.6, zorder=4)
            right = f == fams[-1]
            sc.txt(ax, xc + (-0.6 if right else 0.6), yt1 + 2.1, short.get(f, name), size=5.4, ha="left" if right else "right", color=ps.INK)
        xt, xk, xn = xt + w, xk + k * u, xn + (n - k) * u
    wk = allp["k"] * u
    sc.txt(ax, wk + gap + (allp["n"] - allp["k"]) * u / 2, (yb0 + yb1) / 2 - 0.05,
           f"{T5['no_column']['n']:,} not testable: {100 * T5['no_column']['p']:.0f}% need a measure no cohort has", size=5.6)
    sc.txt(ax, 0.0, yb0 - 1.5, f"{allp['k']} testable in a cohort the abstract did not name ({100 * allp['p']:.0f}%)", size=5.8, bold=True, ha="left")
    # what the testable claims are
    vr, vn = AN["V_R2"], AN["V_M-null"]
    n_pair, n_mod, n_null = AN["E3"]["O"]["n"], vr["replicated"]["n"], vn["inconclusive"]["n"]
    assert n_mod + n_null == allp["k"]
    y30, y31, tot = 3.4, 6.8, float(allp["k"])
    ax.add_patch(Polygon([[0, yb0 - 3.0], [wk, yb0 - 3.0], [WD, y31], [0, y31]], closed=True, fc=ps.G5, ec="none", zorder=0))
    xx = 0.0
    for nn, c, lab in ((n_pair, ps.MOD, f"{n_pair}"), (n_mod - n_pair, ps.tint(ps.MOD, 0.55), ""), (n_null, ps.G2, f"{n_null}")):
        w = WD * nn / tot
        ax.add_patch(Rectangle((xx, y30), w, y31 - y30, fc=c, ec=ps.WHITE, lw=0.6, zorder=4))
        if lab:
            sc.txt(ax, xx + w / 2, (y30 + y31) / 2 - 0.05, lab, size=5.8, bold=True, color=ps.on(c))
        xx += w
    sc.txt(ax, 0.0, y30 - 1.6, "claims of a difference, each beside its own main effect", size=5.8, bold=True, ha="left", color=ps.MOD)
    sc.txt(ax, WD, y30 - 1.6, "claims of no difference", size=5.8, ha="right")
    rest = sum(v["k"] for k, v in T5.items() if k != "no_column")
    SRC.add("d", pd.DataFrame([dict(step="claims in seven families", n=allp["n"]), dict(step="testable", n=allp["k"]),
                               dict(step="not testable", n=T5["no_column"]["n"]), dict(step="not testable: no matching measure", n=T5["no_column"]["k"]),
                               dict(step="not testable: other reasons", n=rest), dict(step="claimed modifications, paired", n=n_pair),
                               dict(step="claimed modifications, unpaired", n=n_mod - n_pair), dict(step="claims of no modification", n=n_null)]))
    SRC.add("d_reasons", pd.DataFrame([dict(reason=k, **v) for k, v in T5.items()]))
    SRC.add("d_by_family", pd.DataFrame([dict(family=f, **v) for f, v in F1["T4"].items()]))


# ------------------------------------------------------------------------------------------------ e: agreement with humans
def panel_e(F, x0, y0):
    """v6 (2026-12-11, plans NF and HR2): two human references. Filled marker, the first reference (consensus of S.L. and
    Y.G., unweighted kappa); open marker, the second (consensus of F.Z. and X.Y., design-weighted kappa, stratified
    bootstrap CI). The three further models (Qwen4, plan NM; Gemini 4 Carbon and GPT 6.2 Sol, plan NF) sit below a rule."""
    K, K2 = F1["kappa"], F1["kappa2"]
    # 2026-12-14: the three models of the design in the order of panel a, after their ensemble; no single model is labeled
    srcs = [("humans", "Human vs human", "*"), ("ensemble", "Ensemble (main text)", "o"), ("relay", "Claude Opus 5.5", "D"),
            ("gemma", "Gemma 4", "^"), ("q38", "Qwen3.8", "s"), ("q4", "Qwen4", "v"), ("gem4", "Gemini 4 Carbon", "p"),
            ("gpt6", "GPT 6.2 Sol", "h")]
    kk = {"q38": "qwen"}
    ys = [0, 1.35, 2.35, 3.35, 4.35, 6.05, 7.05, 8.05]
    SEP, OFF = 5.2, 0.2
    rows = []
    for j, (metric, title) in enumerate((("modification_all", "Any effect-modifier claim"), ("testable_all", "Any testable claim"))):
        ax = F.ax(x0 + 25.0 + j * 30.5, y0 + 11.0, 28.5, 25.0)
        ps.bands(ax, ys[1:], half=0.5)
        for (s, lab, m), yy in zip(srcs, ys):
            c = ps.G1 if s == "humans" else ps.INK
            for ref, KK, dy, filled in ((1, K, -OFF, True), (2, K2, OFF, False)):
                v = KK[kk.get(s, s)][metric]
                ps.pt(ax, v[0], yy + dy, max(v[1], -0.05), v[2], c=c, m=m, filled=filled, horiz=True, lw=0.6,
                      ms=(4.6 if filled else 4.0) if m == "*" else (3.5 if filled else 2.8))
                rows.append(dict(annotation=lab, reference=ref, metric=metric, kappa=v[0], lo=v[1], hi=v[2]))
        ax.axhline(SEP, color=ps.G2, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
        ax.set_xlim(-0.08, 1.05)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_ylim(ys[-1] + 0.6, -0.6)
        ax.set_yticks(ys)
        ax.set_yticklabels([lab for _, lab, _ in srcs] if j == 0 else [])
        if j == 0:
            ax.get_yticklabels()[0].set_color(ps.G1)
            ax.get_yticklabels()[0].set_fontweight("bold")
            ax.text(-0.02, SEP, "further models", transform=ax.get_yaxis_transform(), fontsize=5.0, ha="right",
                    va="center", color=ps.INK2, style="italic", bbox=dict(fc=ps.WHITE, ec="none", pad=0.3), clip_on=False)
        ax.tick_params(axis="y", length=0, pad=2.5)
        ax.set_title(title, fontsize=5.8, pad=2.5, fontweight="bold")
        ax.set_xlabel("Cohen’s κ")
    F.key(x0 + 4.0, y0 + 7.4, [("o", ps.INK, "reference 1"), ("open", ps.INK, "reference 2 (weighted)")], gap=2.2, size=5.6, plain=True)
    SRC.add("e", pd.DataFrame(rows))


def main():
    F = ps.Fig(172.2)
    F.label("a", 0.0, 0.0, "Do claimed differences between groups hold up in other cohorts?",
            sub="Three models read 2,567 Alzheimer’s disease imaging abstracts. This example pairs a claimed interaction with its overall association.")
    panel_a(F, 7.6)
    r1, r2 = 81.2, 128.7
    F.label("b", 0.0, r1, "About half of the prescreened abstracts make an effect-modifier claim", sub="2,521 claims, by the modifier named")
    panel_b(F, 0.0, r1)
    F.label("c", 94.0, r1, "How abstracts describe group differences", sub="among 1,952 claims of a difference, as coded from abstracts")
    panel_c(F, 94.0, r1 + 3.0)
    F.label("d", 0.0, r2, "23.7% of eligible claims yielded a cohort test", sub="1,804 claims that name the stronger group or claim no difference, by modifier family")
    panel_d(F, 0.0, r2 + 3.4)
    F.label("e", 94.0, r2, "Language models against two human references", sub="each the consensus of two human annotators on 60 abstracts")
    panel_e(F, 94.0, r2)
    ps.save(F, "Fig1")
    if LOGO_IMS:      # pdf and svg again, with the logos embedded at their native resolution (not resampled to 150 dpi)
        for im in LOGO_IMS:
            im.set_interpolation("none")
        F.fig.savefig(ps.OUT / "Fig1.pdf")
        F.fig.savefig(ps.OUT / "Fig1.svg")
    SRC.save()


if __name__ == "__main__":
    main()
