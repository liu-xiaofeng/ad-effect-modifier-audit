#!/usr/bin/env python3
"""Fig 3 statistics (phase B): from per-chunk one-sided p-values to claim-level e-values and e-BH discoveries.
No data are read here; the functions take p-values and chunk sizes.

  chunk e-value      two candidates (choose in simulation, then freeze):
                     'kappa'  e = kappa * p^(kappa - 1), kappa = 0.5 (Vovk-Shafer calibrator; needs only a valid p)
                     'mixLR'  z = Phi^-1(1 - p); e = mean_d exp(d sqrt(n) z - d^2 n / 2) over a fixed grid of
                              standardised effects d (likelihood ratio of N(d sqrt(n), 1) vs N(0, 1), averaged;
                              an e-value whenever p is a valid one-sided p-value, because z is then N(0,1) or
                              stochastically smaller under the null)
  reading e-value    product over the chunks the reading is tested in (different people -> independent under the
                     null -> the product is an e-value; a test martingale in any pre-fixed chunk order)
  claim e-value      minimum over its admissible readings (valid for the null 'at least one reading is false', i.e. the
                     claim is discovered only if it holds under every admissible reading)
  e-BH               reject the k* largest e-values, k* = max{k : e_(k) >= m / (q k)}; FDR <= q under any dependence
"""
from __future__ import annotations

import numpy as np
from scipy import stats

KAPPA = 0.5
D_GRID = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.5])


def e_kappa(p):
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    return KAPPA * p ** (KAPPA - 1.0)


def e_mixlr(p, n, grid=D_GRID):
    p = np.clip(np.asarray(p, float), 1e-300, 1 - 1e-16)
    z = stats.norm.isf(p)
    n = np.asarray(n, float)
    t = np.multiply.outer(np.sqrt(n), grid)                       # (..., grid)
    with np.errstate(over="ignore"):
        e = np.exp(t * z[..., None] - t ** 2 / 2)
    return np.minimum(e.mean(axis=-1), 1e300)


def chunk_e(p, n, kind):
    return e_kappa(p) if kind == "kappa" else e_mixlr(p, n)


def ebh(e, q=0.10):
    """Boolean mask of e-BH discoveries."""
    e = np.asarray(e, float)
    m = len(e)
    order = np.argsort(-e)
    es = e[order]
    k = np.arange(1, m + 1)
    ok = es >= m / (q * k)
    rej = np.zeros(m, bool)
    if ok.any():
        kstar = int(np.max(np.nonzero(ok)[0])) + 1
        rej[order[:kstar]] = True
    return rej
