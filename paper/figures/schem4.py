"""schem4: vector schematic primitives for the P4 figures (copied from an earlier schem.py, primitives only;
its panel functions are NOT copied). Drawn at final size in mm (y up)."""
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import paperstyle4 as ps


def box(ax, x, y, w, h, fc=ps.WHITE, ec=ps.INK, lw=0.5, r=1.0, z=1, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=6.0, bold=False, ha="center", va="center", color=ps.INK, z=6, **kw):
    return ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", ha=ha, va=va, color=color, zorder=z, **kw)


def arrow(ax, p0, p1, lw=0.6, color=ps.INK, rad=0.0, ms=5, z=3, ls="-", style="-|>"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)
    return a


CHIP = "#EBEBEB"


def header(ax, x, H, text, w=None, size=6.5):
    """Column header of a schematic: bold text, left-aligned, in a light-gray rounded chip at the top of a canvas of height H."""
    if w is None:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        fp = FontProperties(family="Nimbus Sans", weight="bold", size=size)
        w = TextPath((0, 0), text, prop=fp).get_extents().width * 0.3528 + 2.2
    box(ax, x, H - 3.45, w, 3.2, fc=CHIP, ec="none", r=0.8, z=1)
    txt(ax, x + 1.0, H - 1.9, text, size=size, bold=True, ha="left")


def chip(ax, cx, cy, text="LLM", color=ps.INK, w=8.0, h=4.4, size=5.8, fc=ps.WHITE):
    box(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=color, lw=0.8, r=h / 2, z=4)
    txt(ax, cx, cy - 0.05, text, size=size, bold=True, z=6)


def testcard(ax, x, y, w=6.0, h=7.0, color=ps.INK, z=4, n=3, fc=ps.WHITE, show_p=True):
    """A small 'analysis' card: a few code-like lines and a p-value slot."""
    box(ax, x, y, w, h, fc=fc, ec=color, lw=0.6, r=0.7, z=z)
    for i in range(n):
        yy = y + h - 1.4 - i * 1.25
        ax.plot([x + 0.9, x + w - (1.0 if i % 2 == 0 else 2.2)], [yy, yy], color=ps.G3, lw=0.7, solid_capstyle="butt", zorder=z + 1)
    if show_p:
        txt(ax, x + w / 2, y + 1.25, "p", size=5.2, z=z + 2, style="italic")


def mini_scatter(ax, x, y, s, rho, seed, color=ps.G1, n=18):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    v = rho * u + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    u, v = np.clip(u, -1.7, 1.7), np.clip(v, -1.7, 1.7)
    ax.plot([x, x, x + s], [y + s, y, y], color=ps.INK, lw=0.4, zorder=3)
    ax.plot(x + s * (0.52 + u / 4.2), y + s * (0.52 + v / 4.2), "o", ms=1.3, mfc=color, mec="none", zorder=4)


def dag(ax, x, y, s=1.0):
    """Z -> X, Z -> Y, no X -> Y edge: 'X is associated with Y independently of Z' is false by construction."""
    P = {"Z": (x + 7.0 * s, y + 9.4 * s), "X": (x + 1.8 * s, y + 1.8 * s), "Y": (x + 12.2 * s, y + 1.8 * s)}
    rr = 1.75 * s
    for k, (cx, cy) in P.items():
        ax.add_patch(Circle((cx, cy), rr, fc=ps.WHITE, ec=ps.INK, lw=0.5, zorder=4))
        txt(ax, cx, cy - 0.05, k, size=5.6, style="italic", z=6)
    for a, b in (("Z", "X"), ("Z", "Y")):
        (x0, y0), (x1, y1) = P[a], P[b]
        d = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        arrow(ax, (x0 + rr * ux, y0 + rr * uy), (x1 - (rr + 0.2) * ux, y1 - (rr + 0.2) * uy), lw=0.5, ms=4)
    (x0, y0), (x1, y1) = P["X"], P["Y"]
    ax.plot([x0 + rr, x1 - rr], [y0, y1], color=ps.G2, lw=0.5, ls=(0, (2, 1.5)), zorder=3)
    cx = (x0 + x1) / 2
    for dx in (-1, 1):
        ax.plot([cx - 0.8, cx + 0.8], [y0 - 0.8 * dx, y0 + 0.8 * dx], color=ps.INK, lw=0.7, zorder=5)


def _brain_xy(n=240):
    th = np.linspace(0, 2 * np.pi, n)
    x = 0.80 * np.cos(th) * (1 + 0.035 * np.cos(2 * th))
    y = 1.00 * np.sin(th)
    y = y - 0.13 * np.exp(-(x / 0.09) ** 2) * np.sign(y) * (np.abs(y) > 0.6)
    return x, y


def brain(ax, x, y, w, blur=0.0, labels=False):
    """Stylized axial slice (synthetic). A hot spot is planted in target region k; with blur it spills into neighbor j."""
    import matplotlib as mpl
    bx, by = _brain_xy()
    sx = w / 1.66
    cx, cy = x + w / 2, y + sx * 1.0
    outer = Polygon(np.c_[cx + bx * sx, cy + by * sx], closed=True, fc="#E4E4E4", ec=ps.G1, lw=0.5, zorder=2)
    ax.add_patch(outer)
    ax.add_patch(Polygon(np.c_[cx + bx * sx * 0.80, cy + by * sx * 0.82], closed=True, fc="#F5F5F5", ec="none", zorder=2))
    for sgn in (-1, 1):
        ax.add_patch(Ellipse((cx + sgn * 0.11 * sx, cy + 0.02 * sx), 0.10 * sx, 0.42 * sx, angle=-sgn * 12, fc=ps.G4, ec="none", zorder=2))
    n = 90
    yy, xx = np.mgrid[-1.05:1.05:n * 1j, -0.87:0.87:n * 1j]
    k, j = (0.58, 0.18), (0.52, -0.38)
    sig = 0.11 + blur
    amp = 1.0 if not blur else 0.8
    I = amp * np.exp(-(((xx - k[0]) / sig) ** 2 + ((yy - k[1]) / (sig * 1.25)) ** 2))
    rgba = mpl.colormaps["YlOrRd"](0.25 + 0.75 * np.clip(I, 0, 1))
    rgba[..., 3] = np.clip(I * 1.6, 0, 1)
    im = ax.imshow(rgba, extent=(cx - 0.87 * sx, cx + 0.87 * sx, cy - 1.05 * sx, cy + 1.05 * sx), origin="lower", zorder=3,
                   interpolation="bilinear")
    im.set_clip_path(outer)
    for (px, py), ls in ((k, "-"), (j, (0, (1.5, 1.2)))):
        ax.add_patch(Ellipse((cx + px * sx, cy + py * sx), 0.30 * sx, 0.40 * sx, fc="none", ec=ps.INK, lw=0.45, ls=ls, zorder=5))
    if labels:
        txt(ax, cx + 0.93 * sx, cy + 0.20 * sx, "k", size=5.2, style="italic", ha="left")
        txt(ax, cx + 0.88 * sx, cy - 0.42 * sx, "j", size=5.2, style="italic", ha="left")
    return cx, cy, sx


def step(ax, x, y, n, r=1.6):
    ax.add_patch(Circle((x, y), r, fc=ps.INK, ec="none", zorder=6))
    txt(ax, x, y - 0.05, str(n), size=5.8, bold=True, color=ps.WHITE, z=7)


def lane(ax, x, y, w, h, color, title, sub=None):
    box(ax, x, y, w, h, fc=ps.tint(color, 0.93), ec=color, lw=0.7, r=1.2)
    ax.add_patch(Rectangle((x + 1.6, y + h - 3.55), 1.5, 1.5, fc=color, ec="none", zorder=5))
    txt(ax, x + 4.0, y + h - 2.8, title, size=6.0, bold=True, ha="left")
    if sub:
        txt(ax, x + w - 1.6, y + h - 2.8, sub, size=5.3, ha="right")


# =========================================================================================================== Fig 1a
def paper_icon(ax, x, y, w=7.0, h=9.0, n=3):
    for k in range(n):
        xx, yy = x + k * 1.1, y + k * 0.9
        ax.add_patch(Rectangle((xx, yy), w, h, fc=ps.WHITE, ec=ps.INK, lw=0.5, zorder=3 + k))
        if k == n - 1:
            for i in range(5):
                ly = yy + h - 1.5 - i * 1.4
                ax.plot([xx + 1.0, xx + w - (1.0 if i % 3 else 2.4)], [ly, ly], color=ps.G3, lw=0.6, zorder=3 + k)


def person(ax, cx, cy, s=1.0, color=ps.INK):
    ax.add_patch(Circle((cx, cy + 2.3 * s), 1.15 * s, fc=ps.WHITE, ec=color, lw=0.6, zorder=5))
    th = np.linspace(0, np.pi, 30)
    ax.plot(cx + 2.1 * s * np.cos(th), cy - 1.6 * s + 2.6 * s * np.sin(th), color=color, lw=0.6, zorder=5)
    ax.plot([cx - 2.1 * s, cx + 2.1 * s], [cy - 1.6 * s] * 2, color=color, lw=0.6, zorder=5)


def check(ax, cx, cy, s=1.0, color=ps.INK):
    ax.plot([cx - 0.9 * s, cx - 0.2 * s, cx + 1.1 * s], [cy, cy - 0.8 * s, cy + 0.9 * s], color=color, lw=0.9, zorder=7,
            solid_capstyle="round", solid_joinstyle="round")


def pill(ax, x, y, w, h, text, fc=ps.WHITE, ec=ps.INK, size=5.3, lw=0.5, bold=False):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=h / 2, z=4)
    txt(ax, x + w / 2, y + h / 2 - 0.05, text, size=size, bold=bold)





# =========================================================================================================== v2 (2026-11-25)
SOFT = "#F4F5F7"          # neutral lane / card tint (= BAND of the house style)
EDGE = "#B5BAC1"          # card outline


def card(ax, x, y, w, h, fc=ps.WHITE, ec=EDGE, lw=0.5, r=1.2, z=1):
    return box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=r, z=z)


def stepno(ax, x, y, n, r=1.55, fc=ps.INK):
    ax.add_patch(Circle((x, y), r, fc=fc, ec="none", zorder=6))
    txt(ax, x, y - 0.06, str(n), size=5.6, bold=True, color=ps.WHITE, z=7)


def page(ax, x, y, w, h, ec=ps.G2, fc=ps.WHITE, lw=0.45, z=3, lines=0, hl=None, fold=0.0):
    """A page: rectangle with optional gray text lines and one highlighted line (hl = (index, color))."""
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))
    for i in range(lines):
        ly = y + h - (i + 1) * h / (lines + 1)
        c, wd = (ps.G3, 0.5)
        if hl and i == hl[0]:
            c, wd = hl[1], 0.9
        ax.plot([x + 0.18 * w, x + (0.82 if i % 2 == 0 else 0.62) * w], [ly, ly], color=c, lw=wd, solid_capstyle="butt", zorder=z + 1)


def mini_axes(ax, x, y, w, h, lw=0.4, color=ps.INK, z=3):
    ax.plot([x, x, x + w], [y + h, y, y], color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter", zorder=z)


def tick_mark(ax, cx, cy, s=1.0, color=ps.INK, lw=0.9, z=7):
    ax.plot([cx - 0.9 * s, cx - 0.25 * s, cx + 1.0 * s], [cy, cy - 0.75 * s, cy + 0.85 * s], color=color, lw=lw, zorder=z,
            solid_capstyle="round", solid_joinstyle="round")


def cross_mark(ax, cx, cy, s=1.0, color=ps.INK, lw=0.9, z=7):
    for d in (-1, 1):
        ax.plot([cx - 0.75 * s, cx + 0.75 * s], [cy - 0.75 * s * d, cy + 0.75 * s * d], color=color, lw=lw, zorder=z,
                solid_capstyle="round")



# =========================================================================================================== v3 (2026-12-01)
def container(ax, x, y, w, h, color, lw=1.0, r=1.4, f=0.90, z=1):
    """House-style block: saturated outline, pale fill of the same hue."""
    return box(ax, x, y, w, h, fc=ps.tint(color, f), ec=color, lw=lw, r=r, z=z)


def fpill(ax, x, y, w, h, text, fc, size=5.6, bold=True, color=None, z=4, ec="none", lw=0.0):
    """Filled pill with centered text (white on dark fills, ink on light ones)."""
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=h / 2, z=z)
    txt(ax, x + w / 2, y + h / 2 - 0.05, text, size=size, bold=bold, color=color or ps.on(fc), z=z + 2)


def marked(ax, x, y, segs, size=5.6, z=6, pad=0.45, h=2.9):
    """One line of text starting at x (left), centered on y. segs = [(text, highlight color or None, bold)].
    A highlighted segment gets a rounded marker stroke behind it. Leading and trailing spaces of a segment are kept as
    measured gaps. Returns the x position after the line."""
    for s, hl, bold in segs:
        sp = ps.tw("a a", size, bold) - ps.tw("aa", size, bold)
        core = s.strip(" ")
        x += (len(s) - len(s.lstrip(" "))) * sp
        w = ps.tw(core, size, bold)
        if hl:
            x += pad
            box(ax, x - pad, y - h / 2, w + 2 * pad, h, fc=hl, ec="none", r=0.6, z=z - 1)
        txt(ax, x, y - 0.05, core, size=size, bold=bold, ha="left", z=z)
        x += w + (pad if hl else 0.0) + (len(s) - len(s.rstrip(" "))) * sp
    return x


def harrow(ax, x0, x1, y, color=None, lw=0.8, ms=6.0):
    """Block-to-block arrow."""
    return arrow(ax, (x0, y), (x1, y), lw=lw, color=color or ps.G1, ms=ms)
