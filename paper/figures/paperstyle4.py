"""paperstyle4 (2026-11-21): Nature-style system for the P4 figures. Typography, layout, QA and export are copied from
an earlier style (paperstyle v3, read-only source); only the color semantics are P4's own.

ONE RULE FOR COLOR - it encodes WHAT IS BEING TESTED, in every figure:
    red    #E64B35  the claimed effect MODIFICATION (the difference between groups; interaction, R2)
    cobalt #2D6CDF  the PAIRED MAIN EFFECT from the same abstract (ME)
    violet #7B55B0  NH Black participants        orange #EE8A2E  Hispanic participants
    grays           NH White participants (reference), context, non-tested categories
v3 (2026-12-01): hues of the authors' house style (NPG red, saturated blue, the violet
and orange of its tracer families; slate inks, light grid and bands; bold panel headings with gray sub-headings; key
text in the color of its series). Until v2 the hues were the Wong palette (#D55E00, #0072B2, #882255, #009E73).
CVD check (Machado 2009, OKLab dE x100): red / cobalt 26 or more; gray / violet / orange 12.6 or more, with marker shape
as a second code for the groups.
Annotation SOURCES are never a color: marker shapes (o ensemble = main text, s Qwen3.8,
D Claude Opus 5.5, ^ Gemma) + direct labels.
All markers are filled. Panel headings state the finding; values are labeled directly on the marks.

Geometry: 180 mm wide, laid out in mm from the top-left (Fig.ax / Fig.canvas / Fig.label). Type: Nimbus Sans 5-7 pt,
panel letters 8 pt bold lower case; axes 0.5 pt; no grid. Export pdf (TrueType 42) + svg + tiff 600 dpi + png; QA on
every save (>= 5 pt, no overlaps, inside page); source data per panel -> source_data/FigN.xlsx."""
import sys
from pathlib import Path

import numpy as np

P4 = Path(__file__).resolve().parents[2]          # .../main
OUT = Path(__file__).resolve().parent
MM = 1 / 25.4

# v4 (2026-12-02): jewel palette. Fresher, multi-hue fills in place of the NPG red / gray of v3; the meaning of each
# color is unchanged (coral = the claimed modification, blue = its paired main effect, violet / orange = groups).
# v4m (2026-12-06, at the authors' request: muted, same hues): every hue below is the v4 hue with its
# chroma lowered in OKLCh (MUTE_K = 0.72, lightness and hue kept), so white text on fills keeps its contrast. Three
# deliberate exceptions, from the color-vision check in _palette_check.py: the violet of R1 / NH Black is muted less
# and darkened a little (it stays apart from the main-effect blue and from the APOE e4 lilac); the age sky is muted less
# and darkened a little, and 'other' is a lighter neutral (age and other were too close once muted).
V4 = dict(MOD="#EF5B5B", ME="#2F7FE6", VIOLET_G="#8B5FD6", HISP_G="#F7941D")
MUTE_K = 0.72


def _lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _oklab(h):
    A = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                  [0.0883024619, 0.2817188376, 0.6299787005]])
    B = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                  [0.0259040371, 0.7827717662, -0.8086757660]])
    return B @ np.cbrt(A @ _lin(h))


def mute(h, k=None, dl=0.0):
    """The same hue with chroma x k (OKLCh) and lightness + dl; neutral colors (chroma < 0.03) are returned unchanged."""
    k = MUTE_K if k is None else k
    L, a, b = _oklab(h)
    if np.hypot(a, b) < 0.03:
        return h
    L, a, b = L + dl, a * k, b * k
    l_, m_, s_ = (L + 0.3963377774 * a + 0.2158037573 * b, L - 0.1055613458 * a - 0.0638541728 * b,
                  L - 0.0894841775 * a - 1.2914855480 * b)
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    rgb = np.clip([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                   -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                   -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s], 0, 1)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(v * 255)):02X}" for v in np.clip(srgb, 0, 1))


MOD, ME = mute(V4["MOD"]), mute(V4["ME"])
_VIOLET_G = mute(V4["VIOLET_G"], 0.78, -0.05)          # R1 / common practice (Fig 2, 3a; Supp Fig 1) and NH Black (Supp Fig 3)
BLACK_G, HISP_G = _VIOLET_G, mute(V4["HISP_G"])
INK, INK2 = "#1A2233", "#5C6675"
G1, G2, G3, G4, G5 = "#5C6675", "#8D96A3", "#B8BEC8", "#DCE0E6", "#F2F4F7"
WHITE_G = G2
WHITE = "#FFFFFF"
ORACLE = "#1F2328"
# accents for things that are NOT what is tested (parts of a claim, cohorts)
AMBER, VIOLET, SKY, OLIVE, ROSE, TEAL, CORAL, SAND, STEEL, MINT = (mute(c) for c in (
    "#F5B83D", "#A78BEB", "#3FB6E8", "#9CC253", "#EE6FA8", "#12A594", "#F8A06B", "#C8A982", "#6E7FD9", "#7ED6B5"))
# v4: one hue per MODIFIER FAMILY, the same in every figure (Fig 1b, 1d, Fig 3c, 3e, Fig 4, Supp Fig 4), and one ramp
# for the EVIDENCE offered in an abstract (teal, strong -> pale; gray = not stated). v4 family hues were chosen by a
# color-vision search; families are also labeled directly wherever they appear.
FAMC = {"sex": mute("#EE6FA8"), "apoe4": mute("#9B7BEA"), "amyloid": mute("#F5B83D"), "clinical_stage": mute("#3B55B8"),
        "age": mute("#5CC8F0", 0.85, -0.04), "race_ethnicity": mute("#C4571F"), "education_reserve": mute("#2F8F6B"),
        "other": "#C9CED5"}
EVC = {"interaction_reported": mute("#0E8F80"), "interaction_methods_only": mute("#63C7B2"),
       "subgroup_contrast": mute("#A9E0D3"), "comparative_unspecified": "#DCE0E6"}
ZEBRA = "#F5F6F9"   # alternate-row band
GRID = "#E7EAEE"    # light grid on value axes
T_TITLE, T_SUB = 7.0, 5.6   # bold panel heading and gray sub-heading
KEYCOL = None       # set below: colors whose key text is printed in the color itself
GROUP = {"NH_White": ("NH White", WHITE_G), "NH_Black": ("NH Black", BLACK_G), "Hispanic": ("Hispanic", HISP_G)}
SOURCE = {"ensemble": ("Ensemble (main text)", "o"), "q38": ("Qwen3.8", "s"), "relay": ("Claude Opus 5.5", "D"),
          "gemma": ("Gemma 4", "^"), "q4": ("Qwen4 (after unsealing)", "v"), "human": ("Human consensus", "*")}
NAIVE = _VIOLET_G   # common practice that the instrument replaces (subgroup contrast, raw-scale test) and R1
KEYCOL = (MOD, ME, BLACK_G, HISP_G, NAIVE)


def tint(c, f):
    """Mix color c with white: f = 0 -> c, f = 1 -> white."""
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c))
    return mc.to_hex(r + (1 - r) * f)


def apply():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
        "mathtext.bf": "Nimbus Sans:bold",
        "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "legend.fontsize": 6.0, "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.0,
        "legend.labelspacing": 0.3, "legend.handlelength": 1.2,
        "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.0, "lines.markersize": 4.2, "patch.linewidth": 0.5, "hatch.linewidth": 0.4,
        "figure.facecolor": WHITE, "axes.facecolor": "none", "savefig.facecolor": WHITE,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 150,
    })


# ---------------------------------------------------------------------------------------------------- layout in mm
class Fig:
    """A figure laid out in millimetres from the TOP-LEFT corner."""

    def __init__(self, h_mm, w_mm=180.0):
        import matplotlib.pyplot as plt
        self.w, self.h = float(w_mm), float(h_mm)
        self.fig = plt.figure(figsize=(self.w * MM, self.h * MM))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def canvas(self, x, y, w, h):
        """Drawing surface in mm (origin bottom-left of the canvas, y up), for schematics and legends."""
        a = self.ax(x, y, w, h)
        a.set_xlim(0, w)
        a.set_ylim(0, h)
        a.set_aspect("equal")
        a.set_axis_off()
        return a

    def label(self, letter, x, y, title=None, dx=4.4, sub=None):
        """Panel letter (8 pt bold) at (x, y) mm from the top-left, a bold heading on the same line (7 pt: the finding of the
        panel) and an optional gray sub-heading below it (5.6 pt: the setting, or how to read the panel)."""
        self.fig.text(x / self.w, 1 - y / self.h, letter, fontsize=8, fontweight="bold", ha="left", va="top", color=INK)
        if title:
            self.fig.text((x + dx) / self.w, 1 - (y + 0.22) / self.h, title, fontsize=T_TITLE, fontweight="bold", ha="left", va="top",
                          color=INK)
        if sub:
            self.fig.text((x + dx) / self.w, 1 - (y + 3.55) / self.h, sub, fontsize=T_SUB, ha="left", va="top", color=INK2)

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", 6.0)
        kw.setdefault("ha", "left")
        kw.setdefault("va", "top")
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def key(self, x, y, items, gap=3.0, size=6.0, plain=False):
        """One-line key. items = [(kind, color, label)], kind in {'dot', 'open', 'line', 'dash', 'tick', 'box', marker char}.
        The label is printed in the color of its series (house style) unless plain=True."""
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        a = self.canvas(x, y - 1.6, self.w - x, 3.2)
        fp = FontProperties(family="Nimbus Sans", size=size)
        cx = 0.0
        for kind, col, lab in items:
            if kind in ("line", "dash", "tick"):
                a.plot([cx, cx + 3.2], [1.6, 1.6], color=col, lw=1.3 if kind != "dash" else 0.6,
                       ls="-" if kind != "dash" else (0, (3, 2)), solid_capstyle="butt")
                cx += 4.0
            elif kind == "box":
                a.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle((cx, 0.7), 2.2, 1.8, fc=col, ec="none"))
                cx += 3.0
            else:
                mk = "o" if kind in ("dot", "open") else kind.strip("_")
                hollow = kind == "open" or kind.endswith("_")
                a.plot(cx + 1.0, 1.6, mk, ms=4.4, mfc=WHITE if hollow else col, mec=col, mew=0.8 if hollow else 0.0)
                cx += 2.7
            if not lab:                     # P4: an unlabelled swatch sits directly before the next item
                cx += 0.4
                continue
            a.text(cx, 1.55, lab, fontsize=size, va="center", ha="left", color=col if (col in KEYCOL and not plain) else INK)
            cx += TextPath((0, 0), lab, prop=fp).get_extents().width * 0.3528 + gap
        return a


def tw(s, size=6.0, bold=False):
    """Width of a text string in mm at the given size (Nimbus Sans)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    fp = FontProperties(family="Nimbus Sans", size=size, weight="bold" if bold else "normal")
    return TextPath((0, 0), s, prop=fp).get_extents().width * 0.3528


def on(c):
    """Ink color for text placed ON a fill of color c (white on dark fills, ink on light ones)."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)
    return WHITE if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK


# ---------------------------------------------------------------------------------------------------- marks
def pt(ax, x, y, lo=None, hi=None, c=INK, m="o", filled=True, ms=3.6, lw=0.8, z=3, horiz=False, alpha=1.0):
    """Point estimate with a CI line (no caps). horiz=True: value on the x axis. v3: marks 15% larger, lines 25% heavier."""
    ms, lw = ms * 1.15, lw * 1.25
    if lo is not None and hi is not None:
        if horiz:
            ax.plot([lo, hi], [y, y], color=c, lw=lw, solid_capstyle="round", zorder=z - 1, alpha=alpha)
        else:
            ax.plot([x, x], [lo, hi], color=c, lw=lw, solid_capstyle="round", zorder=z - 1, alpha=alpha)
    px, py = (x, y)
    if filled:
        ax.plot(px, py, m, ms=ms, mfc=c, mec=WHITE, mew=0.4, zorder=z, alpha=alpha)
    else:
        ax.plot(px, py, m, ms=ms, mfc=WHITE, mec=c, mew=0.8, zorder=z, alpha=alpha)


def oracle(ax, x, y, half=0.3, horiz=False, lw=1.0, z=4):
    if horiz:
        ax.plot([x, x], [y - half, y + half], color=ORACLE, lw=lw, solid_capstyle="butt", zorder=z)
    else:
        ax.plot([x - half, x + half], [y, y], color=ORACLE, lw=lw, solid_capstyle="butt", zorder=z)


def nominal(ax, v=0.10, horiz=False, **kw):
    kw = {"color": G2, "lw": 0.5, "ls": (0, (3, 2)), "zorder": 0, **kw}
    return ax.axvline(v, **kw) if horiz else ax.axhline(v, **kw)


def grid(ax, axis="y"):
    """Light grid on a value axis (house style)."""
    ax.grid(axis=axis, color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def bands(ax, ys, half=0.5, axis="y"):
    """Alternate-row bands behind category rows at positions ys."""
    for k, y in enumerate(ys):
        if k % 2 == 0:
            (ax.axhspan if axis == "y" else ax.axvspan)(y - half, y + half, color=ZEBRA, lw=0, zorder=0)


def unit(ax, axis="y", ticks=(0, 0.5, 1.0), lim=(-0.03, 1.03)):
    """Proportion axis 0-1 with sparse ticks and a light grid."""
    grid(ax, axis)
    if axis == "y":
        ax.set_ylim(*lim)
        ax.set_yticks(list(ticks))
        ax.set_yticklabels([f"{t:g}" for t in ticks])
    else:
        ax.set_xlim(*lim)
        ax.set_xticks(list(ticks))
        ax.set_xticklabels([f"{t:g}" for t in ticks])


def cats(ax, labels, pad=0.6, axis="x", **kw):
    n = len(labels)
    if axis == "x":
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, **kw)
        ax.set_xlim(-pad, n - 1 + pad)
        ax.tick_params(axis="x", length=0, pad=2.5)
    else:
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, **kw)
        ax.set_ylim(n - 1 + pad, -pad)
        ax.tick_params(axis="y", length=0, pad=2.5)


def cp(k, n):
    from scipy import stats
    if not n:
        return (np.nan, np.nan)
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


# ---------------------------------------------------------------------------------------------------- QA + export
def qa(F, stem, max_h=225.0):
    """Checks at final size: no glyph < 5 pt, no text outside the page, no overlapping text boxes. Returns issue list."""
    import matplotlib.text as mtext
    fig = F.fig
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    issues = []
    if abs(F.w - 180) > 0.5 or F.h > max_h:
        issues.append(f"size {F.w:.0f} x {F.h:.0f} mm (need 180 wide, <= {max_h:.0f} high)")
    T = []
    for t in fig.findobj(mtext.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        if t.get_fontsize() < 5.0:
            issues.append(f"font {t.get_fontsize():.1f} pt < 5: {s[:30]!r}")
        if "$" in s and ("_" in s or "^" in s):
            issues.append(f"mathtext sub/superscript (< 5 pt glyphs): {s[:30]!r}")
        try:
            bb = t.get_window_extent(r)
        except Exception:  # noqa: BLE001
            continue
        if bb.width < 1 or bb.height < 1:
            continue
        T.append((s, bb))
    W, H = fig.bbox.width, fig.bbox.height
    for s, bb in T:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            issues.append(f"text outside page: {s[:40]!r}")
    pad = 0.6 * fig.dpi / 72
    for i in range(len(T)):
        a = T[i][1]
        for j in range(i + 1, len(T)):
            b = T[j][1]
            if a.x0 + pad < b.x1 and b.x0 + pad < a.x1 and a.y0 + pad < b.y1 and b.y0 + pad < a.y1:
                issues.append(f"text overlap: {T[i][0][:28]!r} x {T[j][0][:28]!r}")
    print(f"[QA {stem}] {F.w:.0f} x {F.h:.0f} mm, {len(T)} text items: " + ("OK" if not issues else f"{len(issues)} issue(s)"))
    for x in issues[:25]:
        print("   -", x)
    return issues


def save(F, stem, out=None, final=True):
    out = Path(out or OUT)
    issues = qa(F, stem)
    F.fig.savefig(out / f"{stem}.pdf")
    F.fig.savefig(out / f"{stem}.png", dpi=300)
    if final:
        F.fig.savefig(out / f"{stem}.svg")
        F.fig.savefig(out / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    return issues


class Source:
    """Source data: one sheet per panel -> source_data/<stem>.xlsx (csv per panel if openpyxl is unavailable)."""

    def __init__(self, stem):
        self.stem, self.sheets = stem, {}

    def add(self, panel, df):
        self.sheets[panel] = df.copy() if panel not in self.sheets else __import__("pandas").concat([self.sheets[panel], df])

    def save(self):
        import pandas as pd
        d = OUT / "source_data"
        d.mkdir(exist_ok=True)
        sys.path.insert(0, str(P4 / "paper/_pylib"))
        try:
            with pd.ExcelWriter(d / f"{self.stem}.xlsx") as xw:
                for k, v in self.sheets.items():
                    v.to_excel(xw, sheet_name=str(k)[:31], index=False)
        except Exception as e:  # noqa: BLE001
            for k, v in self.sheets.items():
                v.to_csv(d / f"{self.stem}_{k}.csv", index=False)
            print("source data as csv:", type(e).__name__)


def pfmt(p, K=None):
    """Permutation P for a figure label: three decimals below 0.1 (the floor 1/(K+1) = 0.005 shows as 'P = 0.005'),
    two decimals above."""
    return f"P = {p:.3f}" if p < 0.0995 else f"P = {p:.2f}"