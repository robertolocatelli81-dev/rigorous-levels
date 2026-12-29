# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels.guaranteed_intervals — rotor levels as GUARANTEED intervals [low, high].

    H = 4 E_C (n − n_g)² + Σ_m c_m cos(mφ)        (same H as rigorous_levels.rotor_spectrum, cosines only, 1 ≤ m ≤ 24)

For j < k:   λ_j(H_N′) ≤ λ_j(H) ≤ λ_j(H_N)

  - H_N is the compression of H to the charges |n| ≤ N. The upper bound comes from Rayleigh–Ritz
    (Teschl, Mathematical Methods in Quantum Mechanics, Theorem 4.12(i)).
  - H_N′ is H_N with the diagonal lowered by α·|c_m|/2 on the sites coupled outside I. Since H ≥ H_N′ ⊕ H_O′
    as forms (2bxy ≥ −|b|(αx² + y²/α)), Teschl's Corollary 4.11 gives the lower bound, provided
    H_O′ ≥ L_out > λ_{k−1}(H_N′), with L_out = 4E_C(N+1−|n_g|)² − Σ_m (|c_m|/2)(1 + max(1, 1/α)).
  - The eigenvalues of H_N and H_N′ are counted with Sylvester's law of inertia: banded A − xI = L D Lᵀ, computed
    with Arb balls (python-flint). A pivot of uncertain sign raises the precision or moves the point: a count that
    is not proven is never used.

Full argument and sources: docs/PROOF.md. python-flint is optional: if it is missing, the error `ArbMissing` gives
the reason and no number is returned. Names: this module was `intervallo_garantito` in 0.2.0 (deprecated aliases).

What it does NOT say: that H describes a device. The interval contains the true value of THIS H. Correctness rests
on Arb/FLINT and on this code. This package is not an external validator.
"""
from __future__ import annotations

import contextvars
import math
import time
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rigorous_levels._compat import add_field_aliases, deprecated_function
from rigorous_levels._deterministic import band_eigenvector, band_lowest

K_MAX = 20            # largest number of levels
M_MAX = 24            # largest harmonic m (raised from 8 to 24 on 2026-11-09)
N_LIMIT = 4000       # largest basis: dim = 2·N_LIMIT + 1
PREC_MIN, PREC_MAX = 128, 1024
DIGITS = 24            # significant digits of the decimal strings, rounded outwards
GUARANTEED, WIDE = "GUARANTEED", "WIDE"   # states (0.2.0: GARANTITO, LARGO)


class ArbMissing(RuntimeError):
    """python-flint is not installed: no interval."""


class OutOfDomain(ValueError):
    """Input outside the domain where the theorem is applied here (reason in the message)."""


class DeadlineExceeded(RuntimeError):
    """The deadline given by the caller has passed."""


def _finite(x) -> bool:
    """math.isfinite without the OverflowError of an int beyond float64 (10**400)."""
    try:
        return math.isfinite(float(x))
    except OverflowError:
        return False


def _flint():
    try:
        import flint
    except ImportError as e:
        raise ArbMissing(f"python-flint is not installed ({e}): no guaranteed interval") from None
    return flint


@dataclass(frozen=True)
class Intervals:
    """k intervals [low, high] that contain λ_j(H), as exact fractions and as decimal strings."""

    low: Tuple[Fraction, ...]
    high: Tuple[Fraction, ...]
    strings: Tuple[Tuple[str, str], ...]
    max_width: float     # max_j (high − low), rounded up to 24 digits, then converted to float
    state: str               # GUARANTEED: max_width ≤ target; WIDE: valid intervals, but wider
    N: int
    prec: int
    alpha: float
    seconds: float

    def contains(self, j: int, value) -> bool:
        v = Fraction(value) if not isinstance(value, str) else Fraction(Decimal(value))
        return self.low[j] <= v <= self.high[j]

    def transition(self, i: int, j: int) -> Tuple[Fraction, Fraction]:
        """Guaranteed E_j − E_i: [low_j − high_i, high_j − low_i]."""
        return self.low[j] - self.high[i], self.high[j] - self.low[i]


# ── domain ──────────────────────────────────────────────────────────────────
def check_domain(r, k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= K_MAX:
        raise OutOfDomain(f"k must be an integer between 1 and {K_MAX}")
    # The theorem needs E_C > 0 and distinct integer harmonics 1 ≤ m: the Rotor constructor guarantees it, any other
    # object with the same attributes does not (m = 0, a repeated m or E_C < 0 gave false intervals before 2026-11-08).
    from rigorous_levels.rotor_spectrum import Rotor
    if not isinstance(r, Rotor):
        raise OutOfDomain(f"expected a Rotor, got {type(r).__name__}")
    ms = [m for m, _ in r.cosines]
    if (any(isinstance(m, bool) or not isinstance(m, int) or m < 1 for m in ms) or len(set(ms)) != len(ms)
            or not (isinstance(r.E_C, float) and r.E_C > 0)):
        raise OutOfDomain("altered Rotor: E_C > 0 and distinct integer harmonics >= 1 are required")
    if any(s != 0.0 for _, s in r.sines):
        raise OutOfDomain("sin(mφ) terms: the matrix is complex, no interval is implemented")
    for m, _ in r.cosines:
        if m > M_MAX:
            raise OutOfDomain(f"harmonic {m} beyond the limit {M_MAX}")
    for x in (r.E_C, r.n_g, *(c for _, c in r.cosines)):
        if not math.isfinite(x):
            raise OutOfDomain("parameter not finite")


# ── inertia count in Arb ───────────────────────────────────────────────
def _count_below(arb, diag: Sequence, bande: Dict[int, object], x) -> Optional[int]:
    """Number of eigenvalues < x of the symmetric banded matrix (diag, constant bands), or None if a pivot
    has an uncertain sign. A − xI = L D Lᵀ without pivoting; if every D_i has a certain sign, the factorization
    really exists and (Sylvester) the D_i < 0 are the eigenvalues below x."""
    w = max(bande, default=0)
    n = len(diag)
    D: List = []
    L: List[Dict[int, object]] = []      # L[i][j] for i − w ≤ j < i
    negativi = 0
    for i in range(n):
        Li: Dict[int, object] = {}
        for j in range(max(0, i - w), i):
            s = bande.get(i - j)
            s = arb(0) if s is None else s
            Lj = L[j]
            for t in range(max(0, i - w), j):
                lit = Li.get(t)
                ljt = Lj.get(t)
                if lit is not None and ljt is not None:
                    s = s - lit * ljt * D[t]
            if s != 0 or not s.is_exact():
                Li[j] = s / D[j]
        d = diag[i] - x
        for t, lit in Li.items():
            d = d - lit * lit * D[t]
        if d < 0:
            negativi += 1
        elif not d > 0:
            return None
        D.append(d)
        L.append(Li)
    return negativi


# ── matrices in exact form (Fraction) ───────────────────────────────────────
def _matrix(r, N: int, alpha: Optional[Fraction]):
    """Diagonal and bands of H_N (alpha None) or of H_N′ (lowered by α|b| where a coupling leaves I).
    All in Fraction: the float64 inputs are exact numbers."""
    EC, ng = Fraction(r.E_C), Fraction(r.n_g)
    bande = {m: Fraction(c) / 2 for m, c in r.cosines if c != 0.0}
    diag = []
    for n in range(-N, N + 1):
        d = 4 * EC * (n - ng) ** 2
        if alpha is not None:
            for m, b in bande.items():
                for s in (m, -m):
                    if abs(n + s) > N:
                        d -= alpha * abs(b)
        diag.append(d)
    return diag, bande


def _choose_alpha(mezzo: Fraction, margine: Fraction) -> Fraction:
    """α > 0 such that Σ(|c_m|/2)/α ≈ margin/2 (exact dyadic). It affects only the width, not the validity:
    the validity is decided by the check L_out > λ_{k−1}(H_N′)."""
    if mezzo == 0:
        return Fraction(1)
    return Fraction(float(mezzo / (margine / 2)))


def _l_out(r, N: int, alpha: Fraction) -> Fraction:
    """Proven lower bound of H_O′ (docs/PROOF.md, step (b)): min_{|n|>N} 4E_C(n−n_g)² minus, for each harmonic,
    |c_m|/2 from the partner outside and |c_m|/(2α) (or |c_m|/2 if α > 1) from the partner inside. Needs N ≥ |n_g|."""
    absng = abs(Fraction(r.n_g))
    if N < absng:
        raise OutOfDomain("N < |n_g|: the minimum of the diagonal outside the basis is not at N+1")
    mezzo = sum(abs(Fraction(c)) / 2 for _, c in r.cosines if c != 0.0)
    return 4 * Fraction(r.E_C) * (N + 1 - absng) ** 2 - mezzo * (1 + max(Fraction(1), 1 / alpha))


def _arb_from_fraction(flint, f: Fraction):
    arb = flint.arb
    return arb(f.numerator) / arb(f.denominator)


def _float_bands(diag, bande) -> Tuple[List[float], Dict[int, List[float]]]:
    n = len(diag)
    return [float(d) for d in diag], {m: [float(b)] * (n - m) for m, b in bande.items() if m < n}


# Absolute time.perf_counter() deadline of the public call in progress, read by the float estimators (pure Python
# since 0.3.0: without a check they ran for minutes past `deadline`). A context variable keeps the private signatures.
_ESTIMATE_DEADLINE: "contextvars.ContextVar[Optional[float]]" = contextvars.ContextVar("rigorous_levels_estimate_deadline",
                                                                                     default=None)


def _deadline_check(deadline: Optional[float]):
    """None, or a function raising DeadlineExceeded once time.perf_counter() passes `deadline` (absolute)."""
    if deadline is None:
        return None

    def check():
        if time.perf_counter() > deadline:
            raise DeadlineExceeded("deadline exceeded during the float estimates")
    return check


def _estimate_check():
    return _deadline_check(_ESTIMATE_DEADLINE.get())


def _float_estimates(diag, bande, k: int) -> np.ndarray:
    """The k lowest eigenvalues of the band matrix, in floats that are the same on every machine (_deterministic:
    no BLAS/LAPACK; the array only holds them). Only to choose points: they enter no bound."""
    d, b = _float_bands(diag, bande)
    return np.array(band_lowest(d, b, k, _estimate_check()))


def _first_order_shift(diag_su, diag_giu, bande, k: int) -> float:
    """max_j Σ_i v_j(i)² (d_i − d_i′), with v_j float eigenvectors of H_N (inverse iteration at the k lowest
    estimates, _deterministic): estimate of λ_j(H_N) − λ_j(H_N′) without subtracting two large eigenvalues. Only for
    the filter: it enters no bound."""
    d, b = _float_bands(diag_su, bande)
    dd = [float(a - c) for a, c in zip(diag_su, diag_giu)]
    best = 0.0
    check = _estimate_check()
    for lam in band_lowest(d, b, k, check):
        v = band_eigenvector(d, b, lam, check=check)
        x = math.fsum(vi * vi * di for vi, di in zip(v, dd) if di != 0.0)
        if x > best:
            best = x
    return best


def _predicted_cell(g: Fraction, j: int, delta0: Fraction, target: Fraction, conta):
    """METHOD "predicted": the cell the bisection below would reach, walked with the float estimate g in place of
    the counts, then proven by 4 counts (both ends of the first bracket and of the final cell). None when a count
    disagrees with the walk or is uncertain: the caller then bisects with counts. A proven cell [a, b) holds λ_j, and
    every cell above it on the walk holds it too, so when the bisection meets no uncertain count it takes the same
    cells: the ends are the same (measured in bench/speed_20261219.py; `prec` may be lower, fewer points counted)."""
    a, b = g - delta0, g + delta0
    if not 0 <= conta(a) <= j or conta(b) < j + 1:
        return None
    while b - a > target:
        m = _halve(a, b)
        if g >= m:                        # predicted count(m) ≤ j, i.e. λ_j ≥ m
            a = m
        else:
            b = m
    if not 0 <= conta(a) <= j or conta(b) < j + 1:
        return None
    return a, b


def _enclose(flint, diag, bande, k: int, target: Fraction, prec: int, deadline, method: str = "bisect"):
    """For j < k, exact (a_j, b_j) with #eigenvalues<a_j ≤ j and #eigenvalues<b_j ≥ j+1, hence a_j ≤ λ_j < b_j."""
    cache: Dict[int, tuple] = {}
    norma = max(abs(float(d)) for d in diag) + 2 * math.fsum(abs(float(b)) for b in bande.values())
    stime = _float_estimates(diag, bande, k)
    delta0 = Fraction(max(1e3 * 2.2e-16 * len(diag) * max(norma, 1.0), 1e-9))
    low, high = [], []
    pmax = prec

    def conta(x: Fraction) -> int:
        nonlocal pmax
        c, p = _count_arb(flint, diag, bande, cache, x, prec, deadline)
        pmax = max(pmax, p)
        return c

    for j in range(k):
        g = Fraction(float(stime[j]))
        if method == "predicted":
            pmax_before = pmax
            cell = _predicted_cell(g, j, delta0, target, conta)
            if cell is not None:
                low.append(cell[0])
                high.append(cell[1])
                continue
            pmax = pmax_before                # the counts of a failed walk prove nothing kept
        d = delta0
        a = g - d
        while True:
            c = conta(a)
            if 0 <= c <= j:
                break
            d *= 4
            a = g - d
        d = delta0
        b = g + d
        while True:
            c = conta(b)
            if c >= j + 1:
                break
            d *= 4
            b = g + d
        while b - a > target:
            m = _halve(a, b)
            c = conta(m)
            if c < 0:                     # uncertain sign even at PREC_MAX: move the point, never guess
                m = a + (b - a) * 3 / 8
                m = _round_dyadic(m, a, b)
                c = conta(m)
                if c < 0:
                    break
            if c <= j:
                a = m
            else:
                b = m
        low.append(a)
        high.append(b)
    return low, high, pmax


def _halve(a: Fraction, b: Fraction) -> Fraction:
    return _round_dyadic((a + b) / 2, a, b)


def _round_dyadic(m: Fraction, a: Fraction, b: Fraction) -> Fraction:
    """A short dyadic near m inside (a, b): keeps the conversions to Arb exact."""
    larg = b - a
    if larg <= 0:                         # 0.5.2 looped for ever here; no caller reaches it (b > a in every bisection)
        raise ValueError("_round_dyadic: an empty interval")
    # the smallest e >= 0 with 2^-e <= larg/8, i.e. num·2^e >= 8·den; computed from the bit lengths, then
    # stepped as before (0.5.2 stepped from e = 0 with a Fraction per step: 0.7 ms a call, a third of a transmon point)
    num, den8 = larg.numerator, 8 * larg.denominator
    e = max(0, den8.bit_length() - num.bit_length() - 1)
    while num << e < den8:
        e += 1
    q = Fraction(m.numerator * 2 ** e // m.denominator, 2 ** e)
    return q if a < q < b else m


def _count_arb(flint, diag, bande, cache: Dict, x: Fraction, prec: int, deadline) -> Tuple[int, int]:
    """Proven count at x. The entries are converted to Arb balls at the current precision (cached per precision);
    if a pivot has an uncertain sign the precision doubles up to PREC_MAX. Returns (count or −1, precision)."""
    p = prec
    while p <= PREC_MAX:
        if deadline is not None and time.perf_counter() > deadline:
            raise DeadlineExceeded("deadline exceeded during a count")
        old = flint.ctx.prec
        flint.ctx.prec = p
        try:
            if p not in cache:
                cache[p] = ([_arb_from_fraction(flint, d) for d in diag],
                            {m: _arb_from_fraction(flint, b) for m, b in bande.items()})
            diag_a, bande_a = cache[p]
            c = _count_below(flint.arb, diag_a, bande_a, _arb_from_fraction(flint, x))
        finally:
            flint.ctx.prec = old
        if c is not None:
            return c, p
        p *= 2
    return -1, p


def _decimal(f: Fraction, verso_alto: bool) -> str:
    ctx = Context(prec=DIGITS, rounding=ROUND_CEILING if verso_alto else ROUND_FLOOR)
    v = ctx.divide(Decimal(f.numerator), Decimal(f.denominator))
    return format(v, "e") if v != 0 else "0"


def _refuse_overflow(fn):
    """Public entry points: an OverflowError from a float conversion of an extreme input (1e308, 5e-324, ...) is a
    refusal with the reason (OutOfDomain), never a crash (NEMESIS 0.3.0: E_C = 1e308 crashed guaranteed_levels)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except OverflowError as e:
            raise OutOfDomain(f"a parameter or an intermediate value is beyond the float64 range ({e})") from None
    return wrapper


METHODS = ("bisect", "predicted", "lehmann")


def _lehmann_attempt(flint, r, N: int, k: int, width: Fraction, prec: int, deadline):
    """METHOD "lehmann": (low, high, precision, α) at the cut N, or None (the basis must grow). One proven count on
    H_N′ shows that at most p levels lie below σ; _lehmann.enclose does the rest with the full H on p trial vectors."""
    from scipy.linalg import LinAlgError, eig_banded
    from rigorous_levels import _lehmann as L
    diag, bande = _matrix(r, N, None)
    dim = len(diag)
    if dim < k + 1:
        return None
    w = max((m for m in bande if m < dim), default=0)
    A = np.zeros((w + 1, dim))
    A[0] = [float(d) for d in diag]
    for m, b in bande.items():
        if m < dim:
            A[m, :dim - m] = float(b)
    try:
        E, X = eig_banded(A, lower=True, select="i", select_range=(0, min(k + 3, dim) - 1))
    except (LinAlgError, ValueError):                 # ValueError: an entry beyond float64
        return None
    p, sigma = L.choose_sigma(E, k)
    halves = sum(abs(b) for b in bande.values())
    margin = 4 * Fraction(r.E_C) * (N + 1 - abs(Fraction(r.n_g))) ** 2 - 2 * halves - sigma
    if margin <= 0:
        return None
    alpha = _choose_alpha(halves, margin)
    if alpha <= 0 or not _l_out(r, N, alpha) > sigma:
        return None
    c, used = _count_arb(flint, _matrix(r, N, alpha)[0], bande, {}, sigma, prec, deadline)
    if not 0 <= c <= p:
        return None
    M = max(bande, default=0)                         # H maps the sites |n| ≤ N into |n| ≤ N + M
    wide = _matrix(r, N + M, None)[0]
    S = L.common_denominator([*wide, *bande.values()])
    U = np.zeros((dim + 2 * M, p), dtype=object)
    U[M:M + dim] = L.integers(X[:, :p])
    HU = np.array([int(d * S) for d in wide], dtype=object)[:, None] * U
    for m, b in bande.items():
        HU[m:] += int(b * S) * U[:-m]
        HU[:-m] += int(b * S) * U[m:]
    ends = L.enclose(flint, U, HU, S, sigma, k, width, check=_deadline_check(deadline))
    return None if ends is None else (*ends, used, alpha)


@_refuse_overflow
def guaranteed_levels(r, k: int = 6, width: float = 1e-12, *, deadline: Optional[float] = None,
                      N_initial: Optional[int] = None, N_limit: int = N_LIMIT, prec: int = PREC_MIN,
                      method: str = "bisect") -> Intervals:
    """First k levels of H as guaranteed intervals. `width` is the target width (GHz, or the unit of E_C);
    `deadline` is a time in seconds after which DeadlineExceeded is raised (cooperative check). `method`
    "lehmann" (opt-in, 2026-12-29) takes float eigenvectors from LAPACK, proves one count and bounds every level from
    the exact Gram matrices of the vectors (docs/PROOF.md, "Bounds from trial vectors"): the same guarantee, ends that
    may differ between machines in the last digits; `max_width` is usually about half of `width`.
    "predicted" (opt-in, 2026-12-19) walks the bisection with the float estimates and proves only its ends: the
    same guarantee and, when the bisection meets no uncertain count, the same ends, with fewer counts; `prec` may be
    lower than with "bisect" (the default, whose results records compare)."""
    tok = _ESTIMATE_DEADLINE.set(time.perf_counter() + float(deadline)
                                 if isinstance(deadline, (int, float)) and not isinstance(deadline, bool)
                                 and _finite(deadline) and deadline >= 0 else None)
    try:
        return _guaranteed_levels(r, k, width, deadline=deadline, N_initial=N_initial, N_limit=N_limit, prec=prec,
                                  method=method)
    finally:
        _ESTIMATE_DEADLINE.reset(tok)


def _finish(low, high, width: Fraction, N: int, prec: int, alpha, t0: float) -> Intervals:
    """The result of proven ends: decimal strings rounded outwards, and the fractions of those strings."""
    if any(lo > hi for lo, hi in zip(low, high)):
        raise RuntimeError("empty interval: violation of the theorem or a defect of this code")  # pragma: no cover
    strings = tuple((_decimal(lo, False), _decimal(hi, True)) for lo, hi in zip(low, high))
    bassi_s = tuple(Fraction(Decimal(s[0])) for s in strings)
    alti_s = tuple(Fraction(Decimal(s[1])) for s in strings)
    larg = max(h - l for l, h in zip(bassi_s, alti_s))
    return Intervals(bassi_s, alti_s, strings, float(_decimal(larg, True)), GUARANTEED if larg <= width else WIDE,
                     N, prec, float(alpha), time.perf_counter() - t0)


def _guaranteed_levels(r, k, width, *, deadline, N_initial, N_limit, prec, method="bisect") -> Intervals:
    check_domain(r, k)
    if not isinstance(method, str) or method not in METHODS:
        raise OutOfDomain(f"method: expected one of {METHODS}")
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not _finite(width) or width <= 0:
        raise OutOfDomain("width must be a finite number > 0")
    for name, v, minimo in (("N_initial", N_initial, 0), ("N_limit", N_limit, 1), ("prec", prec, 2)):
        if v is None and name == "N_initial":
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < minimo:
            raise OutOfDomain(f"{name}: expected an integer >= {minimo}")
    if prec > PREC_MAX:
        raise OutOfDomain(f"prec beyond {PREC_MAX}")
    if N_limit > N_LIMIT or (N_initial is not None and N_initial > N_LIMIT):
        raise OutOfDomain(f"N_limit, N_initial: at most {N_LIMIT}")
    if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
                                 or not _finite(deadline) or deadline < 0):
        raise OutOfDomain("deadline: expected a finite number >= 0 or None")
    flint = _flint()
    t0 = time.perf_counter()
    deadline = None if deadline is None else t0 + float(deadline)
    U = math.fsum(abs(c) for _, c in r.cosines)
    absng = abs(Fraction(r.n_g))
    if N_initial is None:
        N = int(math.ceil(abs(r.n_g))) + max(12, int(6 * math.sqrt(math.sqrt(max(U, r.E_C) / r.E_C)) * math.sqrt(k + 1)))
    else:
        N = int(N_initial)
    N = max(N, int(math.ceil(abs(r.n_g))), (k + 1) // 2)
    obiettivo = Fraction(width)
    ultimo = None
    incerto = False            # a count kept an uncertain sign even at PREC_MAX
    while N <= N_limit:
        if deadline is not None and time.perf_counter() > deadline:
            raise DeadlineExceeded("deadline exceeded")
        if method == "lehmann":
            got = _lehmann_attempt(flint, r, N, k, obiettivo, prec, deadline)
            if got is not None:
                ultimo = _finish(got[0], got[1], obiettivo, N, got[2], got[3], t0)
                if ultimo.state == GUARANTEED:
                    return ultimo
            N *= 2
            continue
        diag_su, bande = _matrix(r, N, None)
        stime = _float_estimates(diag_su, bande, k)
        d_out = 4 * Fraction(r.E_C) * (N + 1 - absng) ** 2
        mezzo = sum(abs(b) for b in bande.values())          # Σ |c_m| / 2
        margine = d_out - 2 * mezzo - Fraction(float(stime[-1]))
        if margine <= 0:
            N *= 2
            continue
        alpha = _choose_alpha(mezzo, margine)
        if alpha <= 0:
            N *= 2
            continue
        diag_giu, _ = _matrix(r, N, alpha)
        # float filter (proves nothing): if H_N and H_N′ already differ by more than the target, the basis grows.
        # First-order estimate Σ_i v_j(i)² (d_i − d_i′), not the difference of two float eigenvalues: that one is
        # rounding noise (≈ 6e-8 at E_C = 1e6) and pushed N up to 2080, beyond 30 s.
        if N * 2 <= N_limit and _first_order_shift(diag_su, diag_giu, bande, k) > float(obiettivo) / 4:
            N *= 2
            continue
        L_out = _l_out(r, N, alpha)
        target = obiettivo / 8
        alti_b, high, p1 = _enclose(flint, diag_su, bande, k, target, prec, deadline, method)
        low, alti_giu, p2 = _enclose(flint, diag_giu, bande, k, target, prec, deadline, method)
        incerto = incerto or max(p1, p2) > PREC_MAX
        if not L_out > alti_giu[-1]:
            N *= 2
            continue
        ultimo = _finish(low, high, obiettivo, N, min(max(p1, p2), PREC_MAX), alpha, t0)
        if ultimo.state == GUARANTEED or N * 2 > N_limit:
            return ultimo
        N *= 2
    if ultimo is not None:
        return ultimo
    if incerto:
        raise OutOfDomain(f"counts with an uncertain sign even at {PREC_MAX} bits: the ends are too wide for the "
                          f"condition on L_out to hold with N ≤ {N_limit}")
    raise OutOfDomain(f"no basis N ≤ {N_limit} satisfies the condition on L_out")


def as_strings(iv: Intervals) -> List[List[str]]:
    return [list(s) for s in iv.strings]


# deprecated Italian field names of 0.2.0 (DeprecationWarning on use; removed in a later release)
add_field_aliases(Intervals, {"bassi": "low", "alti": "high", "stringhe": "strings", "larghezza_max": "max_width",
                              "stato": "state", "secondi": "seconds"})
Intervals.contiene = deprecated_function(Intervals.contains, "contiene")
Intervals.transizione = deprecated_function(Intervals.transition, "transizione")
