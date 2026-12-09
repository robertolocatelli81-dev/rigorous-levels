# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels/coupled_resonator.py — GUARANTEED levels of a charge-basis rotor (transmon) coupled to a resonator:

    H = 4E_C(n − n_g)² + Σ_m c_m cos(mφ) + Ω a†a + G n (a + a†)

the model of Willsch et al. (Nat. Phys. 20, 815 (2024); dataset doi:10.26165/JUELICH-DATA/LGRHUH, CC0), coupling on n
as in their code. The intervals contain the true eigenvalues of THIS H, truncation of both the charge and the photon
basis included (docs/PROOF.md, "Transmon coupled to a resonator"): Rayleigh–Ritz above; Young on the pairs that
cross the border, completion of the square εΩa†a + Gn(a + a†) ≥ −(G²/εΩ)n² and Gershgorin below; LDLᵀ counts in
Arb. This package is not an external validator."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from rigorous_levels._deterministic import band_eigenvector, band_lowest, dense_lowest
from rigorous_levels.guaranteed_intervals import (GUARANTEED, PREC_MAX, PREC_MIN, WIDE, DeadlineExceeded, OutOfDomain,
                                                 _decimal, _deadline_check, _round_dyadic, _finite, _flint,
                                                 _refuse_overflow, check_domain)
from rigorous_levels.hyperfine_molecule import _count_below_banded

__all__ = ["guaranteed_coupled_levels", "guaranteed_dressed_levels", "CoupledIntervals", "DressedLevel", "Refusal",
           "OutOfDomain"]

K_MAX = 64              # largest number of joint levels
DIM_MAX = 6000          # largest inner block (2N + 1)(K + 1)
EPS = Fraction(1, 8)    # share of Ωa†a used to complete the square (changes the width, never the validity)


@dataclass(frozen=True)
class CoupledIntervals:
    """k intervals [low_j, high_j] containing the j-th eigenvalue of H (joint spectrum, ascending)."""
    low: Tuple[Fraction, ...]
    high: Tuple[Fraction, ...]
    strings: Tuple[Tuple[str, str], ...]
    max_width: float
    state: str
    N: int
    K: int
    prec: int
    L_out: float
    seconds: float

    def transition(self, i: int, j: int) -> Tuple[Fraction, Fraction]:
        return self.low[j] - self.high[i], self.high[j] - self.low[i]


def _isqrt_up(n: int) -> int:
    r = math.isqrt(n)
    return r if r * r == n else r + 1


def _check(r, Omega, G, k):
    check_domain(r, 1)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= K_MAX:
        raise OutOfDomain(f"k must be an integer between 1 and {K_MAX}")
    for name, v in (("Omega", Omega), ("G", G)):
        if isinstance(v, bool) or not isinstance(v, float) or not _finite(v):
            raise OutOfDomain(f"{name}: expected a finite float")
    if not Omega > 0:
        raise OutOfDomain("Omega must be > 0")
    if not 4 * Fraction(r.E_C) > Fraction(G) ** 2 / (EPS * Fraction(Omega)):
        raise OutOfDomain(f"4E_C > {1 / EPS}G²/Ω is required (the domain of the lower bound, docs/PROOF.md)")


def _check_options(r, N, K, deadline):
    if N is not None and (isinstance(N, bool) or not isinstance(N, int) or N < abs(r.n_g)):
        raise OutOfDomain("N: expected an integer >= |n_g| or None")
    if K is not None and (isinstance(K, bool) or not isinstance(K, int) or K < 0):
        raise OutOfDomain("K: expected an integer >= 0 or None")
    if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
                                 or not _finite(deadline) or deadline < 0):
        raise OutOfDomain("deadline: expected a finite number >= 0 or None")


def _share(x: Fraction) -> Fraction:
    """A Young weight > 0 near x (any value > 0 is valid): 1 if the float of x is 0 or not finite."""
    try:
        f = float(x)
    except OverflowError:
        return Fraction(1)
    return Fraction(f) if f > 0 and _finite(f) else Fraction(1)


def _sites(N: int, K: int):
    """Index of (n, k) in the order (k, n): k(2N + 1) + n + N."""
    return [(n, kk) for kk in range(K + 1) for n in range(-N, N + 1)]


def _diagonals(r, Omega: Fraction, G: Fraction, N: int, K: int, alpha: Fraction, beta: Fraction):
    """Exact diagonal of H_IK and of H_IK′ (steps (a), (b)); the photon lowering β|G|√(K+1)|n| is bounded above with
    an integer square root, so the lowered diagonal stays a rational lower bound of the one in the proof."""
    EC, ng = Fraction(r.E_C), Fraction(r.n_g)
    halves = {m: abs(Fraction(c)) / 2 for m, c in r.cosines if c != 0.0}
    sq = _isqrt_up(K + 1)
    up, down = [], []
    for n, kk in _sites(N, K):
        d = 4 * EC * (n - ng) ** 2 + Omega * kk
        e = d
        for m, b in halves.items():
            for s in (m, -m):
                if abs(n + s) > N:
                    e -= alpha * b
        if kk == K:
            e -= beta * abs(G) * sq * abs(n)
        up.append(d)
        down.append(e)
    return up, down


def _off(fl, r, G: Fraction, N: int, K: int):
    """Off-diagonal entries {(i, j): Arb}, j < i, at the current precision."""
    w = 2 * N + 1
    out: Dict[Tuple[int, int], object] = {}
    cos = {m: Fraction(c) / 2 for m, c in r.cosines if c != 0.0}
    g = fl.arb(fl.fmpq(G.numerator, G.denominator))
    for kk in range(K + 1):
        base = kk * w
        for n in range(-N, N + 1):
            i = base + n + N
            for m, b in cos.items():
                if n - m >= -N:
                    out[(i, i - m)] = fl.arb(fl.fmpq(b.numerator, b.denominator))
            if kk > 0 and n != 0 and G != 0:
                out[(i, i - w)] = g * n * fl.arb(kk).sqrt()
    return out


def _estimates(r, Omega: float, G: float, N: int, K: int, k: int, M: int, check) -> List[float]:
    """Float estimates of the k lowest joint levels, the same on every machine (_deterministic, no BLAS): H in the
    basis {M lowest bare-rotor eigenvectors} ⊗ {Fock ≤ K}, as in the notebook of Willsch et al. They only choose the
    points of the exact counts; they enter no bound."""
    w = 2 * N + 1
    d = [4 * r.E_C * (n - r.n_g) ** 2 for n in range(-N, N + 1)]
    bands = {m: [c / 2] * (w - m) for m, c in r.cosines if c != 0.0 and m < w}
    M = min(M, w)
    E = band_lowest(d, bands, M, check)
    V = [band_eigenvector(d, bands, e, check=check) for e in E]
    nm = [[math.fsum(V[i][t] * (t - N) * V[j][t] for t in range(w)) for j in range(M)] for i in range(M)]
    dim = M * (K + 1)
    A = [[0.0] * dim for _ in range(dim)]
    for kk in range(K + 1):
        for i in range(M):
            A[kk * M + i][kk * M + i] = E[i] + Omega * kk
            if kk < K:
                s = G * math.sqrt(kk + 1)
                for j in range(M):
                    A[kk * M + i][(kk + 1) * M + j] = A[(kk + 1) * M + j][kk * M + i] = s * nm[i][j]
    return dense_lowest(A, min(k, dim), check)


def _l_out(r, Omega: Fraction, G: Fraction, N: int, K: int, alpha: Fraction, beta: Fraction) -> Optional[Fraction]:
    """Proven lower bound of H_O′ (docs/PROOF.md), or None if a requirement fails (4E_C ≤ γ or |n*| > N + 1)."""
    EC, ng = Fraction(r.E_C), Fraction(r.n_g)
    gamma = G * G / (EPS * Omega)
    a = 4 * EC - gamma
    if a <= 0:
        return None
    nstar = 4 * EC * ng / a
    if abs(nstar) > N + 1:
        return None

    def f(n):
        return 4 * EC * (n - ng) ** 2 - gamma * n * n
    fmin = -4 * EC * ng * ng * gamma / a
    halves = sum(abs(Fraction(c)) / 2 for _, c in r.cosines if c != 0.0)
    # |n| > N: one charge partner may be in I (Young, 1/α); k > K: both partners in O (Gershgorin only)
    region_a = min(f(N + 1), f(-N - 1)) - halves * (1 + max(Fraction(1), 1 / alpha))
    region_b = fmin + (1 - EPS) * Omega * (K + 1) - abs(G) * _isqrt_up(K + 1) * N / beta - 2 * halves
    return min(region_a, region_b)



class _Counter:
    """Proven count #{λ < x} of one exact band matrix; Arb entries cached per precision, precision raised up to
    PREC_MAX on an uncertain pivot; −1 if still uncertain (the caller moves the point, never guesses)."""

    def __init__(self, fl, r, G: Fraction, N: int, K: int, diag, dl):
        self.fl, self.r, self.G, self.N, self.K, self.diag, self.dl = fl, r, G, N, K, diag, dl
        self.cache: Dict[int, tuple] = {}
        self.pmax = PREC_MIN

    def __call__(self, x: Fraction) -> int:
        fl = self.fl
        p = PREC_MIN
        while p <= PREC_MAX:
            if self.dl is not None and time.perf_counter() > self.dl:
                raise DeadlineExceeded("deadline exceeded during a count")
            old = fl.ctx.prec
            fl.ctx.prec = p
            try:
                if p not in self.cache:
                    self.cache[p] = ([fl.arb(fl.fmpq(v.numerator, v.denominator)) for v in self.diag],
                                     _off(fl, self.r, self.G, self.N, self.K))
                da, off = self.cache[p]
                c = _count_below_banded(fl, da, off, 2 * self.N + 1, fl.arb(fl.fmpq(x.numerator, x.denominator)))
            finally:
                fl.ctx.prec = old
            if c is not None:
                self.pmax = max(self.pmax, p)
                return c
            p *= 2
        return -1


def _side(count, j: int, est: Fraction, target: Fraction, upper: bool) -> Optional[Fraction]:
    """upper: the end b of a bracket a < b with count(a) ≤ j < count(b), b − a ≤ target; else the end a."""
    def bracket(sign):
        d = target / 2
        for _ in range(200):
            x = est + sign * d
            c = count(x)
            if c >= 0 and ((c >= j + 1) if sign > 0 else (c <= j)):
                return x
            d *= 2
        return None
    a, b = bracket(-1), bracket(+1)
    if a is None or b is None:
        return None
    while b - a > target:
        m = _round_dyadic((a + b) / 2, a, b)
        c = count(m)
        if c < 0:
            m = _round_dyadic(a + (b - a) * 3 / 8, a, b)
            c = count(m)
            if c < 0:
                break
        if c <= j:
            a = m
        else:
            b = m
    return b if upper else a


@_refuse_overflow
def guaranteed_coupled_levels(r, Omega: float, G: float, k: int = 8, width: float = 1e-9, *,
                              N: Optional[int] = None, K: Optional[int] = None, M: int = 16,
                              deadline: Optional[float] = None) -> CoupledIntervals:
    """The k lowest eigenvalues of H (joint spectrum) as guaranteed intervals; `width` absolute (unit of E_C).
    OutOfDomain with the reason if no basis within DIM_MAX clears the bound outside it."""
    _check(r, Omega, G, k)
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not _finite(width) or width <= 0:
        raise OutOfDomain("width must be a finite number > 0")
    if isinstance(M, bool) or not isinstance(M, int) or M < 1:
        raise OutOfDomain("M: expected an integer >= 1")
    _check_options(r, N, K, deadline)
    fl = _flint()
    t0 = time.perf_counter()
    dl = None if deadline is None else t0 + float(deadline)
    chk = _deadline_check(dl)
    Om, Gf = Fraction(Omega), Fraction(G)
    target = Fraction(width) / 4
    halves = sum(abs(Fraction(c)) / 2 for _, c in r.cosines if c != 0.0)
    N = int(math.ceil(abs(r.n_g))) + 16 if N is None else N
    K = max(4, k // 2 + 4) if K is None else K
    best: Optional[CoupledIntervals] = None
    while (2 * N + 1) * (K + 1) <= DIM_MAX:
        est = _estimates(r, Omega, G, N, K, k, M, chk)
        if len(est) < k:
            K += 2
            continue
        top = Fraction(est[-1])
        gap_a = 4 * Fraction(r.E_C) * (N + 1 - abs(Fraction(r.n_g))) ** 2 - 2 * halves - top
        gap_b = (1 - EPS) * Om * (K + 1) - 2 * halves - top
        if gap_a <= 0 or gap_b <= 0:
            N, K = (N * 3 // 2 + 1, K) if gap_a <= 0 else (N, K * 3 // 2 + 1)
            continue
        # α, β: each outside correction takes about a quarter of its margin (width only, never validity)
        alpha = _share(halves / (gap_a / 4))
        wN = abs(Gf) * _isqrt_up(K + 1) * N
        beta = _share(wN / (gap_b / 4))
        L = _l_out(r, Om, Gf, N, K, alpha, beta)
        if L is None or not L > top:
            N, K = N * 3 // 2 + 1, K * 3 // 2 + 1
            continue
        up, down = _diagonals(r, Om, Gf, N, K, alpha, beta)
        cu, cd = _Counter(fl, r, Gf, N, K, up, dl), _Counter(fl, r, Gf, N, K, down, dl)
        low, high = [], []
        for j in range(k):
            e = Fraction(est[j])
            hi, lo = _side(cu, j, e, target, True), _side(cd, j, e, target, False)
            if hi is None or lo is None:
                raise OutOfDomain(f"level {j}: no proven count at N = {N}, K = {K}")
            low.append(lo)
            high.append(hi)
        if not L > high[-1]:
            N, K = N * 3 // 2 + 1, K * 3 // 2 + 1
            continue
        strings = tuple((_decimal(lo, False), _decimal(hi, True)) for lo, hi in zip(low, high))
        larg = max(h - l for l, h in zip(low, high))
        best = CoupledIntervals(tuple(low), tuple(high), strings, float(_decimal(larg, True)),
                                GUARANTEED if larg <= Fraction(width) else WIDE, N, K, max(cu.pmax, cd.pmax),
                                float(L), round(time.perf_counter() - t0, 3))
        if best.state == GUARANTEED:
            return best
        N, K = N * 3 // 2 + 1, K + 4
    if best is not None:
        return best
    raise OutOfDomain(f"no basis with (2N + 1)(K + 1) ≤ {DIM_MAX} clears the bound outside it (N = {N}, K = {K})")


# ── labels (k, j): docs/PROOF.md, "Labels of the dressed levels" ───────────────────────────────────────────────────
def _float_below(fl, x) -> float:
    """A double ≤ the lower end of the ball x. float() rounds to the nearest double: when the caller has raised
    flint's precision above 53 bits the nearest double can be above the proven bound (10 of 20 labels at 64, 128 and
    200 bits, NEMESIS 2026-12-09); at 53 bits the lower end is a double and nothing changes."""
    lo = x.lower()
    f = float(lo)
    return math.nextafter(f, -math.inf) if fl.arb(f) > lo else f


@dataclass(frozen=True)
class DressedLevel:
    """The joint eigenvalue whose eigenvector has |⟨b_j ⊗ k, v⟩|² > ½ (b_j the TRUE bare-rotor eigenvector): the
    argmax label of Willsch et al., proven unique."""
    photons: int
    transmon: int
    index: int                  # position in the joint spectrum (ascending, from 0)
    low: Fraction
    high: Fraction
    overlap_low: float          # proven lower bound of |⟨b_j ⊗ k, v⟩|


@dataclass(frozen=True)
class Refusal:
    """A label that is not proven, with the reason (a mixed level, a gap not separated, …): never a guessed label."""
    photons: int
    transmon: int
    reason: str


def _gap(iv, j: int, lam: Fraction) -> Fraction:
    """Distance from lam to the guaranteed enclosures of the levels j − 1 and j + 1 (≤ 0: not separated)."""
    return iv.low[j + 1] - lam if j == 0 else min(lam - iv.high[j - 1], iv.low[j + 1] - lam)


def _joint_vector(r, Omega: float, G: float, N: int, K: int, lam: float, check) -> Dict[Tuple[int, int], Fraction]:
    """Float eigenvector of H_IK for the estimate lam (inverse iteration, _deterministic), as exact Fractions."""
    w = 2 * N + 1
    dim = w * (K + 1)
    diag = [4 * r.E_C * ((i % w) - N - r.n_g) ** 2 + Omega * (i // w) for i in range(dim)]
    bands: Dict[int, List[float]] = {}
    for m, c in r.cosines:
        if c != 0.0 and m < w:
            bands[m] = [c / 2 if (i % w) + m < w else 0.0 for i in range(dim - m)]
    if G != 0.0:
        bands[w] = [G * ((i % w) - N) * math.sqrt(i // w + 1) for i in range(dim - w)]
    v = band_eigenvector(diag, bands, lam, check=check)
    return {((i % w) - N, i // w): Fraction(x) for i, x in enumerate(v) if x != 0.0}


def _joint_residual_norm(fl, r, Om: Fraction, G: Fraction, psi, lam: Fraction):
    """‖(H − lam)ψ‖ / ‖ψ‖ as an Arb ball, with the FULL operator (ψ has finite support; Hψ is finite)."""
    EC, ng = Fraction(r.E_C), Fraction(r.n_g)
    rat: Dict[Tuple[int, int], Fraction] = {}
    for (n, k), x in psi.items():
        rat[(n, k)] = rat.get((n, k), Fraction(0)) + (4 * EC * (n - ng) ** 2 + Om * k - lam) * x
        for m, c in r.cosines:
            b = Fraction(c) / 2
            if b:
                rat[(n + m, k)] = rat.get((n + m, k), Fraction(0)) + b * x
                rat[(n - m, k)] = rat.get((n - m, k), Fraction(0)) + b * x
    out = {key: fl.arb(fl.fmpq(v.numerator, v.denominator)) for key, v in rat.items()}
    g = fl.arb(fl.fmpq(G.numerator, G.denominator))
    for (n, k), x in psi.items():
        if n == 0 or G == 0:
            continue
        xa = fl.arb(fl.fmpq(x.numerator, x.denominator))
        for k2, s in ((k + 1, fl.arb(k + 1).sqrt()), (k - 1, fl.arb(k).sqrt())):
            if k2 < 0:
                continue
            out[(n, k2)] = out.get((n, k2), fl.arb(0)) + g * n * s * xa
    num = sum((v * v for v in out.values()), fl.arb(0))
    den = sum((x * x for x in psi.values()), Fraction(0))
    return (num / fl.arb(fl.fmpq(den.numerator, den.denominator))).sqrt()


@_refuse_overflow
def guaranteed_dressed_levels(r, Omega: float, G: float, labels, width: float = 1e-9, *,
                              deadline: Optional[float] = None, **kw) -> Dict[Tuple[int, int], "DressedLevel | Refusal"]:
    """For each label (photons, transmon level j): the joint level carrying it, with a proof that its eigenvector
    overlaps b_j ⊗ |photons⟩ by more than 1/√2 (so the label is the argmax one, and unique). A label that is not
    proven maps to a Refusal with the reason; never a guessed label."""
    from rigorous_levels.matrix_elements import _apply_H, _norm2, _sqrt_upper, _vectors
    from rigorous_levels.guaranteed_intervals import guaranteed_levels
    from rigorous_levels.guaranteed_intervals import K_MAX as BARE_K_MAX
    _check(r, Omega, G, 1)
    _check_options(r, kw.get("N"), kw.get("K"), deadline)
    try:
        labels = [tuple(x) for x in labels]
    except TypeError:
        labels = []
    if not labels or any(len(x) != 2 or any(isinstance(y, bool) or not isinstance(y, int) or y < 0 for y in x)
                         for x in labels):
        raise OutOfDomain("labels: expected pairs (photons, j) of integers >= 0")
    jmax = max(j for _, j in labels)
    if jmax + 2 > BARE_K_MAX:
        raise OutOfDomain(f"labels: transmon level j at most {BARE_K_MAX - 2}")
    est_k = kw.pop("k", min(K_MAX, 3 * (len(labels) + 2)))
    if isinstance(est_k, bool) or not isinstance(est_k, int) or not 2 <= est_k <= K_MAX:
        raise OutOfDomain(f"k must be an integer between 2 and {K_MAX} (a label needs the level above it)")
    fl = _flint()
    t0 = time.perf_counter()
    # bare rotor: true eigenvectors b_j within e_b of the float ones (matrix_elements argument)
    ib = guaranteed_levels(r, jmax + 2, 1e-12, deadline=deadline)
    bare = _vectors(r, ib.N, jmax + 2)
    e_bare = []
    for j in range(jmax + 1):
        lam = (ib.low[j] + ib.high[j]) / 2
        res = _apply_H(r, bare[j])
        for n, x in bare[j].items():
            res[n] -= lam * x
        eps = _sqrt_upper(_norm2(res) / _norm2(bare[j]))
        d = _gap(ib, j, lam)
        if d <= 0 or eps / d >= 1:
            raise OutOfDomain(f"bare level {j}: not separated, no eigenvector bound")
        s = eps / d
        e_bare.append(s * (1 + s * s))
    # joint levels: enough to hold every label and one above
    iv = guaranteed_coupled_levels(r, Omega, G, k=est_k, width=width, deadline=deadline, **kw)
    if iv.state != GUARANTEED:
        raise OutOfDomain(f"joint levels only {iv.state} at width {width}")
    chk = _deadline_check(None if deadline is None else t0 + float(deadline))
    Om, Gf = Fraction(Omega), Fraction(G)
    half = fl.arb(fl.fmpq(1, 2))
    out: Dict[Tuple[int, int], DressedLevel] = {}
    vecs: Dict[int, dict] = {}
    def one(ph, j):
        if ph > iv.K:
            raise OutOfDomain(f"label {(ph, j)}: {ph} photons are beyond the basis used (K = {iv.K}); raise K")
        best = None
        for idx in range(est_k - 1):
            lam = (iv.low[idx] + iv.high[idx]) / 2
            if idx not in vecs:
                vecs[idx] = _joint_vector(r, Omega, G, iv.N, iv.K, float(lam), chk)
            psi = vecs[idx]
            dot = sum(bare[j][n] * psi.get((n, ph), Fraction(0)) for n in bare[j])
            ov = abs(float(dot)) / math.sqrt(float(_norm2(bare[j])) * float(_norm2(psi)))
            if best is None or ov > best[0]:
                best = (ov, idx, dot)
        ov_f, idx, dot = best
        if idx + 1 >= est_k:
            raise OutOfDomain(f"label {(ph, j)}: the level above it is not enclosed (raise k)")
        psi = vecs[idx]
        lam = (iv.low[idx] + iv.high[idx]) / 2
        d = _gap(iv, idx, lam)
        if d <= 0:
            raise OutOfDomain(f"label {(ph, j)}: joint level {idx} not separated at width {width}")
        eps = _joint_residual_norm(fl, r, Om, Gf, psi, lam)
        s = eps / fl.arb(fl.fmpq(d.numerator, d.denominator))
        if not s < 1:
            raise OutOfDomain(f"label {(ph, j)}: residual over gap ≥ 1, no eigenvector bound")
        e_v = s * (1 + s * s)
        nb = _norm2(bare[j]) * _norm2(psi)
        ovl = fl.arb(fl.fmpq(abs(dot).numerator, abs(dot).denominator)) / fl.arb(fl.fmpq(nb.numerator, nb.denominator)).sqrt()
        e_b = fl.arb(fl.fmpq(e_bare[j].numerator, e_bare[j].denominator))
        lowb = ovl - e_b - e_v
        if not (lowb > 0 and lowb * lowb > half):
            raise OutOfDomain(f"label {(ph, j)}: overlap {ov_f:.6f} not proven above 1/√2 (mixed level)")
        return DressedLevel(ph, j, idx, iv.low[idx], iv.high[idx], _float_below(fl, lowb))

    for ph, j in labels:   # one refused label never hides the others
        try:
            out[(ph, j)] = one(ph, j)
        except OutOfDomain as e:
            out[(ph, j)] = Refusal(ph, j, str(e))
    return out
