"""Muted (Morandi-like) version of the v4 palette: same hue, lower chroma in OKLCh; prints old -> new and CVD distances.
usage: python -B _palette_check.py [k] [swatch.png]"""
import sys
import itertools
import numpy as np
import _cvd_check as cv

def to_oklab(h):
    return cv.oklab(cv.lin(h))

def from_oklab(lab):
    L, a, b = lab
    l_, m_, s_ = (L + 0.3963377774 * a + 0.2158037573 * b, L - 0.1055613458 * a - 0.0638541728 * b,
                  L - 0.0894841775 * a - 1.2914855480 * b)
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    rgb = np.array([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s])
    rgb = np.clip(rgb, 0, 1)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(v * 255)):02X}" for v in np.clip(srgb, 0, 1))

def mute(h, k, dl=0.0):
    L, a, b = to_oklab(h)
    return from_oklab((L + dl, a * k, b * k))

if __name__ == "__main__":
    import paperstyle4 as ps
    k = float(sys.argv[1]) if len(sys.argv) > 1 else 0.72
    core = {"MOD": ps.MOD, "ME": ps.ME, "NAIVE/R1": ps.NAIVE, "BLACK_G": ps.BLACK_G, "HISP_G": ps.HISP_G, "WHITE_G": ps.WHITE_G}
    fam = {f: c for f, c in ps.FAMC.items()}
    evc = dict(ps.EVC)
    acc = dict(AMBER=ps.AMBER, VIOLET=ps.VIOLET, SKY=ps.SKY, OLIVE=ps.OLIVE, ROSE=ps.ROSE, TEAL=ps.TEAL, CORAL=ps.CORAL,
               SAND=ps.SAND, STEEL=ps.STEEL, MINT=ps.MINT)
    def show(name, d, chroma=True):
        print(f"== {name}")
        for n, c in d.items():
            L, a, b = to_oklab(c)
            C = np.hypot(a, b)
            m = mute(c, k) if C > 0.03 else c
            L2, a2, b2 = to_oklab(m)
            print(f"  {n:22s} {c} -> {m}   L {L:.2f}  C {C:.3f} -> {np.hypot(a2, b2):.3f}")
    for nm, d in (("core", core), ("families", fam), ("evidence", evc), ("accents", acc)):
        show(nm, d)
    def mins(d, label):
        new = {n: (mute(c, k) if np.hypot(*to_oklab(c)[1:]) > 0.03 else c) for n, c in d.items()}
        worst = []
        for (n1, c1), (n2, c2) in itertools.combinations(new.items(), 2):
            e = cv.dE(c1, c2)
            worst.append((min(e["deut"], e["prot"], e["trit"]), e["norm"], n1, n2))
        worst.sort()
        print(f"-- {label}: worst CVD pairs (min over deut/prot/trit, normal)")
        for w in worst[:4]:
            print(f"   {w[2]} / {w[3]}: CVD {w[0]:.1f}, normal {w[1]:.1f}")
    mins(fam, "families (k=%.2f)" % k)
    mins({f: c for f, c in fam.items()} | {"MOD": ps.MOD, "ME": ps.ME, "R1": ps.NAIVE}, "families + MOD/ME/R1")
    mins({"MOD": ps.MOD, "ME": ps.ME, "R1": ps.NAIVE, "gray": ps.G3}, "core readings")
    mins({"W": ps.WHITE_G, "B": ps.BLACK_G, "H": ps.HISP_G}, "groups")
    mins(evc, "evidence ramp")
