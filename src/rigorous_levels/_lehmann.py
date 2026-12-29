# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels/_lehmann.py — two-sided eigenvalue bounds from trial vectors and ONE inertia count.

The Lehmann–Maehly idea (docs/PROOF.md, "Bounds from trial vectors"), for a self-adjoint H with discrete spectrum:
given integer trial vectors U (finite support, any vectors), HU with the FULL operator, and a σ with at most
p = (number of trial vectors) eigenvalues of H below it,

  - #{λ < x} ≥ neg(⟨U,HU⟩ − x⟨U,U⟩)                                               (Rayleigh–Ritz, upper bounds);
  - #{λ ≤ x} ≤ p − neg(⟨HU,HU⟩ − (x + σ)⟨U,HU⟩ + xσ⟨U,U⟩) for x < σ               (lower bounds),

neg = number of negative eigenvalues. The three Gram matrices are exact integers; only the inertia of a p × p matrix
is taken in Arb. The float eigenvectors choose U and the points; a bad vector widens the interval or gives none."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rigorous_levels.guaranteed_intervals import PREC_MAX, PREC_MIN
from rigorous_levels.hyperfine_molecule import _count_below_banded

BITS = 62               # a unit float vector becomes int64 multiples of 2^-62


def integers(X: np.ndarray) -> np.ndarray:
    """Unit float vectors (entries of modulus ≤ 1 up to rounding) as Python integers, scale 2^BITS."""
    return np.rint(np.asarray(X, dtype=float) * 2.0 ** BITS).astype(np.int64).astype(object)


def common_denominator(values: Sequence[Fraction]) -> int:
    return math.lcm(*(v.denominator for v in values))


def choose_sigma(E: Sequence[float], k: int) -> Tuple[int, Fraction]:
    """(p, σ): p ≥ k in the float levels E with the widest gap E[p] − E[p − 1], σ in the middle of it."""
    p = max(range(k, len(E)), key=lambda q: E[q] - E[q - 1])
    return p, Fraction(float(E[p - 1])) + (Fraction(float(E[p])) - Fraction(float(E[p - 1]))) / 2


def negatives(fl, M: List[List[int]]) -> Optional[int]:
    """Number of negative eigenvalues of a symmetric integer matrix (LDLᵀ in Arb), None if not certain."""
    n = len(M)
    p = PREC_MIN
    old = fl.ctx.prec
    try:
        while p <= PREC_MAX:
            fl.ctx.prec = p
            off = {(i, j): fl.arb(M[i][j]) for i in range(n) for j in range(i)}
            c = _count_below_banded(fl, [fl.arb(M[i][i]) for i in range(n)], off, n - 1, fl.arb(0))
            if c is not None:
                return c
            p *= 2
    finally:
        fl.ctx.prec = old
    return None


def _grid(x: Fraction, e: int, up: bool) -> Fraction:
    q = x * 2 ** e
    return Fraction(math.ceil(q) if up else math.floor(q), 2 ** e)


def enclose(fl, U: np.ndarray, HU: np.ndarray, S: int, sigma: Fraction, k: int, width: Fraction,
            check=None) -> Optional[Tuple[List[Fraction], List[Fraction]]]:
    """[low_j, high_j] ∋ λ_j(H) for j < k. HU = S·H·U in integers, on the same sites (rows, orthonormal) as U. The
    caller has PROVEN #{λ(H) < σ} ≤ U.shape[1].
    None if some level gets no bound within 200 doublings of the half-width width/4; wider than `width` where the
    vectors do not resolve the level."""
    G, A1, A2 = U.T.dot(U), U.T.dot(HU), HU.T.dot(HU)
    p = U.shape[1]
    if not all(G[j, j] > 0 for j in range(p)):
        return None

    def above(x: Fraction) -> Optional[int]:       # neg(A1 − xSG), scaled by the denominator of x
        a, b = x.numerator * S, x.denominator
        return negatives(fl, (b * A1 - a * G).tolist())

    def below(x: Fraction) -> Optional[int]:       # neg(A2 − (x + σ)SA1 + xσS²G), scaled by a positive integer
        s, q = x + sigma, x * sigma
        d = math.lcm(s.denominator, q.denominator)
        return negatives(fl, (d * A2 - int(s * d) * S * A1 + int(q * d) * S * S * G).tolist())

    def proven(x: Fraction, j: int, up: bool) -> bool:         # up: λ_j < x; else λ_j > x
        if check is not None:
            check()
        if not up and not x < sigma:          # the lower bound is proven only below σ. No call gets here with x ≥ σ and
            return False                      # a count that would pass (PROOF.md, "The guard x < σ"): kept all the same
        c = above(x) if up else below(x)
        return c is not None and c >= (j + 1 if up else p - j)

    low, high = [], []
    e0 = max(0, math.ceil(32 / width).bit_length())             # grid step ≤ width/32
    for j in range(k):
        est = Fraction(A1[j, j], S * G[j, j])
        ends: Dict[bool, Fraction] = {}
        for up in (True, False):
            t = width / 4
            for i in range(200):
                x = _grid(est + t if up else est - t, max(0, e0 - i), up)
                if proven(x, j, up):
                    ends[up] = x
                    break
                t *= 2
            else:
                return None
        lo, hi = ends[False], ends[True]
        while hi - lo > width:                                  # a mixed pair of vectors: bisect with the same bounds
            m = _grid((lo + hi) / 2, e0, True)
            if proven(m, j, False):
                lo = m
            elif proven(m, j, True):
                hi = m
            else:
                break
        low.append(lo)
        high.append(hi)
    return low, high
