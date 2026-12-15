"""OKLab distance x100 between color pairs, normal vision and Machado (2009) deuteranopia / protanopia / tritanopia."""
import numpy as np
M = {"deut": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
     "prot": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
     "trit": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}
def lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def oklab(l):
    l = np.clip(l, 0, 1)
    A = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
    B = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
    return B @ np.cbrt(A @ l)
def dE(a, b):
    out = {"norm": 100 * np.linalg.norm(oklab(lin(a)) - oklab(lin(b)))}
    for k, m in M.items():
        out[k] = 100 * np.linalg.norm(oklab(np.array(m) @ lin(a)) - oklab(np.array(m) @ lin(b)))
    return out
P = {"red": "#E06A5F", "red_deep": "#B5413A", "red_light": "#F2B3AC", "blue": "#3E7DC4", "blue_light": "#A9C8EA", "sky": "#62AEDB",
     "teal": "#47A596", "teal_light": "#A6D6CD", "lilac": "#7884B4", "lilac_deep": "#484878", "lilac_light": "#B4C0E4",
     "rose": "#D26E96", "rose_deep": "#A8406A", "rose_light": "#EDB8CC", "ink": "#24304A", "resid": "#ECEFF4"}
if __name__ == "__main__":
  pairs = [("red", "blue"), ("red", "sky"), ("red", "teal"), ("blue", "sky"), ("blue", "teal"), ("sky", "teal"), ("red_light", "blue_light"),
         ("red_light", "teal_light"), ("red_deep", "lilac_deep"), ("red", "lilac"), ("lilac", "rose"), ("lilac_deep", "rose_deep"),
         ("lilac_light", "rose_light"), ("ink", "lilac_deep"), ("ink", "rose_deep"), ("red_light", "resid"), ("teal_light", "resid"),
         ("blue_light", "resid"), ("lilac_light", "resid"), ("red", "red_light"), ("blue", "blue_light")]
  for a, b in pairs:
      d = dE(P[a], P[b])
      print(f"{a:11s} vs {b:11s} " + "  ".join(f"{k} {v:5.1f}" for k, v in d.items()) + ("   <-- low" if min(d.values()) < 8 else ""))
