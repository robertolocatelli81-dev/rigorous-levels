# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels/coupled_rotors.py — GUARANTEED levels of two charge-basis rotors (transmons) coupled by their charges:

    H = Σ_{i=1,2} [ 4E_Ci(n_i − n_gi)² + Σ_m c_im cos(mφ_i) ] + g n₁ n₂

and the static ZZ shift E₁₁ − E₁₀ − E₀₁ + E₀₀ of its dressed levels as an interval. The coupling is on n₁n₂, as in
scqubits' `HilbertSpace([q1, q2]).add_interaction(g=g, op1=q1.n_operator, op2=q2.n_operator)` with the untruncated n;
truncation of both charge bases is in the proof (docs/PROOF.md, "Two coupled rotors"). In the product charge basis
the coupling is diagonal: one block decoupling and one inertia count bound the number of low levels, and the bounds
from trial vectors (_lehmann.py) enclose each of them. This package is not an external validator."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np

from rigorous_levels import _lehmann as L
from rigorous_levels.coupled_resonator import CoupledIntervals, _float_below, _gap
from rigorous_levels.guaranteed_intervals import (GUARANTEED, PREC_MAX, PREC_MIN, WIDE, OutOfDomain,
                                                  _choose_alpha, _deadline_check, _decimal, _finite, _flint,
                                                  _refuse_overflow, check_domain)
from rigorous_levels.hyperfine_molecule import _count_below_banded

__all__ = ["guaranteed_two_rotor_levels", "guaranteed_zz", "ZZ", "TwoRotorLevel", "OutOfDomain"]

K_MAX = 40              # largest number of joint levels
DIM_MAX = 6000          # largest inner block (2N₁ + 1)(2N₂ + 1)
BARE = 18               # bare levels per rotor in the float estimate (no bound uses it)


@dataclass(frozen=True)
class TwoRotorLevel:
    """The joint level whose eigenvector v has |⟨b_i ⊗ b_j, v⟩|² > ½ (b_i, b_j the TRUE bare eigenvectors)."""
    index: int                  # position in the joint spectrum (ascending, from 0)
    low: Fraction
    high: Fraction
    overlap_low: float          # proven lower bound of |⟨b_i ⊗ b_j, v⟩|


@dataclass(frozen=True)
class ZZ:
    """low ≤ E₁₁ − E₁₀ − E₀₁ + E₀₀ ≤ high, for the four dressed levels in `levels`, each label proven."""
    low: Fraction
    high: Fraction
    levels: Dict[Tuple[int, int], TwoRotorLevel]
    seconds: float


def _check(r1, r2, g, k, width, deadline):
    check_domain(r1, 1)
    check_domain(r2, 1)
    if isinstance(g, bool) or not isinstance(g, float) or not _finite(g):
        raise OutOfDomain("g: expected a finite float")
    if not Fraction(g) ** 2 < 64 * Fraction(r1.E_C) * Fraction(r2.E_C):
        raise OutOfDomain("g² < 64·E_C1·E_C2 is required: beyond it the charging energy is not positive definite")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= K_MAX:
        raise OutOfDomain(f"k must be an integer between 1 and {K_MAX}")
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not _finite(width) or width <= 0:
        raise OutOfDomain("width must be a finite number > 0")
    if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
                                 or not _finite(deadline) or deadline < 0):
        raise OutOfDomain("deadline: expected a finite number >= 0 or None")


def _halves(r) -> Dict[int, Fraction]:
    return {m: Fraction(c) / 2 for m, c in r.cosines if c != 0.0}


def _bare(r, N: int, m: int) -> Tuple[np.ndarray, np.ndarray]:
    """Float eigenpairs of one rotor on |n| ≤ N (LAPACK; only trial vectors and points come from them)."""
    from scipy.linalg import eigh
    dim = 2 * N + 1
    A = np.zeros((dim, dim))
    A[np.arange(dim), np.arange(dim)] = [4 * r.E_C * (n - r.n_g) ** 2 for n in range(-N, N + 1)]
    for h, c in r.cosines:
        if h < dim:
            i = np.arange(dim - h)
            A[i, i + h] = A[i + h, i] = c / 2
    return eigh(A, subset_by_index=[0, min(m, dim) - 1])


def _outside(r, s, g: Fraction, N: int) -> Optional[Fraction]:
    """min of the quadratic form over |n_r| ≥ N + 1 and any real n_s, or None if it is not at n_r = ±(N + 1).
    With a = 4E_C: min over n_s of a_s(n_s − n_gs)² + g n_r n_s = g n_r n_gs − g²n_r²/(4a_s)."""
    a, b, x0, y0 = 4 * Fraction(r.E_C), 4 * Fraction(s.E_C), Fraction(r.n_g), Fraction(s.n_g)

    def f(x):
        return a * (x - x0) ** 2 + g * x * y0 - g * g * x * x / (4 * b)
    curve = a - g * g / (4 * b)                             # > 0 by _check
    if abs(2 * a * x0 - g * y0) > 2 * curve * (N + 1):      # vertex of f beyond the cut
        return None
    return min(f(Fraction(N + 1)), f(Fraction(-N - 1)))


def _l_out(o1: Fraction, o2: Fraction, s1: Fraction, s2: Fraction, a1: Fraction, a2: Fraction) -> Fraction:
    """Proven lower bound of H_O′ (docs/PROOF.md): o_i from _outside, s_i = Σ_m |c_im|/2, a_i the Young weights."""
    return min(o1 - s1 * (1 + max(Fraction(1), 1 / a1)) - 2 * s2, o2 - s2 * (1 + max(Fraction(1), 1 / a2)) - 2 * s1)


def _quad(r1, r2, g: Fraction, x: int, y: int) -> Fraction:
    """The diagonal of H at n₁ = x, n₂ = y."""
    return (4 * Fraction(r1.E_C) * (x - Fraction(r1.n_g)) ** 2 + 4 * Fraction(r2.E_C) * (y - Fraction(r2.n_g)) ** 2
            + g * x * y)


def _inner(r1, r2, g: Fraction, N1: int, N2: int, a1: Fraction, a2: Fraction):
    """H_I′ as (diagonal, {(i, j): entry} for j < i, half-bandwidth): H on the box, the diagonal lowered by a_i|c|/2 for
    each partner outside along axis i. The shorter axis runs inside (smaller half-bandwidth)."""
    swap = N1 < N2
    (ro, No, ao), (ri, Ni, ai) = ((r2, N2, a2), (r1, N1, a1)) if swap else ((r1, N1, a1), (r2, N2, a2))
    ho, hi, w = _halves(ro), _halves(ri), 2 * Ni + 1
    diag: List[Fraction] = []
    off: Dict[Tuple[int, int], Fraction] = {}
    for x in range(-No, No + 1):
        for y in range(-Ni, Ni + 1):
            i = len(diag)
            d = _quad(ro, ri, g, x, y)
            for m, b in ho.items():
                d -= ao * abs(b) * ((x + m > No) + (x - m < -No))
                if x - m >= -No:
                    off[(i, i - m * w)] = b
            for m, b in hi.items():
                d -= ai * abs(b) * ((y + m > Ni) + (y - m < -Ni))
                if y - m >= -Ni:
                    off[(i, i - m)] = b
            diag.append(d)
    return diag, off, max([m * w for m in ho] + list(hi) + [1])


@dataclass
class _Joint:
    low: List[Fraction]
    high: List[Fraction]
    cuts: Tuple[int, int]
    prec: int
    sigma: Fraction
    X: np.ndarray               # float trial vectors, (2N₁+1)·(2N₂+1) rows
    U: np.ndarray               # the same as integers, on the wider box, one column per level
    HU: np.ndarray              # S·H·U
    S: int


def _attempt(fl, r1, r2, g: Fraction, k: int, width: Fraction, N1: int, N2: int, dl):
    """A _Joint at the cuts (N1, N2), or the cuts to try next."""
    check = _deadline_check(dl)
    (E1, B1), (E2, B2) = _bare(r1, N1, BARE), _bare(r2, N2, BARE)
    q1 = B1.T @ (np.arange(-N1, N1 + 1)[:, None] * B1)
    q2 = B2.T @ (np.arange(-N2, N2 + 1)[:, None] * B2)
    bigger = (N1 * 3 // 2 + 1, N2 * 3 // 2 + 1)
    dim = len(E1) * len(E2)
    if dim < k + 1:
        return bigger
    E, C = np.linalg.eigh(np.diag(np.add.outer(E1, E2).ravel()) + float(g) * np.kron(q1, q2))
    p, sigma = L.choose_sigma(E[:min(k + 6, dim)], k)
    # at most p eigenvalues of H below σ
    h1, h2 = _halves(r1), _halves(r2)
    s1, s2 = sum(map(abs, h1.values())), sum(map(abs, h2.values()))
    o1, o2 = _outside(r1, r2, g, N1), _outside(r2, r1, g, N2)
    m1 = None if o1 is None else o1 - 2 * s1 - 2 * s2 - sigma
    m2 = None if o2 is None else o2 - 2 * s1 - 2 * s2 - sigma
    if m1 is None or m2 is None or m1 <= 0 or m2 <= 0:
        return (bigger[0] if m1 is None or m1 <= 0 else N1, bigger[1] if m2 is None or m2 <= 0 else N2)
    a1, a2 = _choose_alpha(s1, m1), _choose_alpha(s2, m2)
    if not (a1 > 0 and a2 > 0):
        return bigger
    if not _l_out(o1, o2, s1, s2, a1, a2) > sigma:
        return bigger

    diag, off, band = _inner(r1, r2, g, N1, N2, a1, a2)
    prec, c, old = PREC_MIN, None, fl.ctx.prec
    try:
        while c is None and prec <= PREC_MAX:
            if check is not None:
                check()
            fl.ctx.prec = prec

            def ball(v):
                return fl.arb(fl.fmpq(v.numerator, v.denominator))
            c = _count_below_banded(fl, [ball(d) for d in diag], {ij: ball(b) for ij, b in off.items()}, band, ball(sigma),
                                    check)
            prec *= 2
    finally:
        fl.ctx.prec = old
    if c is None or c > p:
        return bigger
    # trial vectors and H on them, exactly
    X = np.kron(B1, B2) @ C[:, :p]
    M1, M2 = max(h1, default=0), max(h2, default=0)
    W1, W2 = 2 * (N1 + M1) + 1, 2 * (N2 + M2) + 1
    wide = [_quad(r1, r2, g, x, y) for x in range(-N1 - M1, N1 + M1 + 1) for y in range(-N2 - M2, N2 + M2 + 1)]
    S = L.common_denominator([*wide, *h1.values(), *h2.values()])
    U = np.zeros((W1, W2, p), dtype=object)
    U[M1:W1 - M1, M2:W2 - M2] = L.integers(X).reshape(2 * N1 + 1, 2 * N2 + 1, p)
    HU = np.array([int(d * S) for d in wide], dtype=object).reshape(W1, W2, 1) * U
    for m, b in h1.items():
        HU[m:] += int(b * S) * U[:-m]
        HU[:-m] += int(b * S) * U[m:]
    for m, b in h2.items():
        HU[:, m:] += int(b * S) * U[:, :-m]
        HU[:, :-m] += int(b * S) * U[:, m:]
    U, HU = U.reshape(W1 * W2, p), HU.reshape(W1 * W2, p)
    ends = L.enclose(fl, U, HU, S, sigma, k, width, check=check)
    if ends is None:
        return bigger
    return _Joint(*ends, (N1, N2), prec // 2, sigma, X, U, HU, S)


def _joint(r1, r2, g: float, k: int, width: float, dl) -> _Joint:
    fl = _flint()
    cuts = []
    for r in (r1, r2):
        U = math.fsum(abs(c) for _, c in r.cosines)
        cuts.append(int(math.ceil(abs(r.n_g))) + max(6, int(5 * math.sqrt(math.sqrt(max(U, r.E_C) / r.E_C)))))
    N1, N2 = cuts
    best = None
    while (2 * N1 + 1) * (2 * N2 + 1) <= DIM_MAX:
        got = _attempt(fl, r1, r2, Fraction(g), k, Fraction(width), N1, N2, dl)
        if isinstance(got, _Joint):
            best = got
            if max(b - a for a, b in zip(got.low, got.high)) <= Fraction(width):
                return got
            got = (N1 * 3 // 2 + 1, N2 * 3 // 2 + 1)
        N1, N2 = got
    if best is not None:
        return best
    raise OutOfDomain(f"no charge basis with (2N1 + 1)(2N2 + 1) ≤ {DIM_MAX} proves these levels (next cuts {N1}, {N2})")


@_refuse_overflow
def guaranteed_two_rotor_levels(r1, r2, g: float, k: int = 8, width: float = 1e-9, *,
                                deadline: Optional[float] = None) -> CoupledIntervals:
    """The k lowest eigenvalues of H (joint spectrum) as guaranteed intervals; `width` absolute (unit of E_C). In the
    result `N` and `K` are the charge cuts of the first and of the second rotor, `L_out` is the σ of the proof.
    OutOfDomain with the reason if no basis within DIM_MAX proves the levels."""
    _check(r1, r2, g, k, width, deadline)
    t0 = time.perf_counter()
    J = _joint(r1, r2, g, k, width, None if deadline is None else t0 + float(deadline))
    strings = tuple((_decimal(a, False), _decimal(b, True)) for a, b in zip(J.low, J.high))
    larg = max(b - a for a, b in zip(J.low, J.high))
    return CoupledIntervals(tuple(J.low), tuple(J.high), strings, float(_decimal(larg, True)),
                            GUARANTEED if larg <= Fraction(width) else WIDE, *J.cuts, J.prec, float(J.sigma),
                            round(time.perf_counter() - t0, 3))


def _bare_vectors(r, m: int, deadline):
    """[(ψ_j, ‖b_j − ψ_j/‖ψ_j‖‖ bound)] for j < m: integer trial vectors {n: int} and their distance from the TRUE
    eigenvectors (docs/PROOF.md, matrix elements: residual over gap, s(1 + s²))."""
    from rigorous_levels.guaranteed_intervals import guaranteed_levels
    from rigorous_levels.matrix_elements import _apply_H, _norm2, _sqrt_upper
    iv = guaranteed_levels(r, m + 1, 1e-10 * max(1.0, r.E_C), method="lehmann", deadline=deadline)
    _, B = _bare(r, iv.N, m)
    out = []
    for j in range(m):
        v = {n - iv.N: Fraction(int(x)) for n, x in enumerate(L.integers(B[:, j])) if x}
        lam = (iv.low[j] + iv.high[j]) / 2
        res = _apply_H(r, v)
        for n, x in v.items():
            res[n] -= lam * x
        d = _gap(iv, j, lam)
        s = _sqrt_upper(_norm2(res) / _norm2(v)) / d if d > 0 else Fraction(1)
        if s >= 1:
            raise OutOfDomain(f"bare level {j}: not separated, no eigenvector bound")
        out.append((v, s * (1 + s * s)))
    return out


@_refuse_overflow
def guaranteed_zz(r1, r2, g: float, width: float = 1e-9, *, k: int = 12, deadline: Optional[float] = None) -> ZZ:
    """The static ZZ shift E₁₁ − E₁₀ − E₀₁ + E₀₀ as an interval no wider than 4·`width` (unit of E_C), E_ij being the
    joint level whose eigenvector overlaps the bare product b_i ⊗ b_j by more than 1/√2: proven, so unique. A label
    that is not proven (a mixed level: resonant qubits) is OutOfDomain with the reason, never a guess. The four levels
    must be among the k lowest."""
    _check(r1, r2, g, k, width, deadline)
    if k < 5:
        raise OutOfDomain("k must be at least 5 (four labels and the level above them)")
    fl = _flint()
    t0 = time.perf_counter()
    dl = None if deadline is None else t0 + float(deadline)
    bare1, bare2 = _bare_vectors(r1, 2, deadline), _bare_vectors(r2, 2, deadline)
    J = _joint(r1, r2, g, k, width, dl)
    if max(b - a for a, b in zip(J.low, J.high)) > Fraction(width):
        raise OutOfDomain(f"the joint levels are not enclosed within width {width}")
    N1, N2 = J.cuts
    M1, M2 = max(_halves(r1), default=0), max(_halves(r2), default=0)
    W2 = 2 * (N2 + M2) + 1
    levels: Dict[Tuple[int, int], TwoRotorLevel] = {}
    half = fl.arb(fl.fmpq(1, 2))

    def ball(x: Fraction):
        return fl.arb(fl.fmpq(x.numerator, x.denominator))
    for i in (0, 1):
        for j in (0, 1):
            (b1, e1), (b2, e2) = bare1[i], bare2[j]
            prod = np.zeros(len(J.U), dtype=object)
            for n, x in b1.items():
                for m, y in b2.items():
                    if abs(n) <= N1 and abs(m) <= N2:       # outside, the joint trial vectors are zero
                        prod[(n + N1 + M1) * W2 + m + N2 + M2] = int(x) * int(y)
            dots = [int(prod.dot(J.U[:, c])) for c in range(k)]
            idx = max(range(k), key=lambda c: abs(dots[c]))
            if idx > k - 2:
                raise OutOfDomain(f"label {(i, j)}: the level above it is not enclosed (raise k)")
            u, hu = J.U[:, idx], J.HU[:, idx]
            lam = (J.low[idx] + J.high[idx]) / 2
            norm = int(u.dot(u))
            residual = lam.denominator * hu - (lam.numerator * J.S) * u
            res2 = Fraction(int(residual.dot(residual)), (J.S * lam.denominator) ** 2 * norm)
            d = _gap(J, idx, lam)
            s = ball(res2).sqrt() / ball(d) if d > 0 else fl.arb(1)
            if not s < 1:
                raise OutOfDomain(f"label {(i, j)}: joint level {idx} not separated, no eigenvector bound")
            n2 = norm * int(sum(x * x for x in b1.values())) * int(sum(y * y for y in b2.values()))
            overlap = ball(Fraction(dots[idx] ** 2, n2)).sqrt() - ball(e1 + e2) - s * (1 + s * s)
            if not (overlap > 0 and overlap * overlap > half):
                raise OutOfDomain(f"label {(i, j)}: overlap {math.sqrt(dots[idx] ** 2 / n2):.6f} not proven above "
                                  f"1/√2 (mixed level)")
            levels[(i, j)] = TwoRotorLevel(idx, J.low[idx], J.high[idx], _float_below(fl, overlap))
    a, b, c, d = (levels[x] for x in ((1, 1), (1, 0), (0, 1), (0, 0)))
    return ZZ(a.low - b.high - c.high + d.low, a.high - b.low - c.low + d.high, levels,
              round(time.perf_counter() - t0, 3))
