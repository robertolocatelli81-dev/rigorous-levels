#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""Exact certificates (rational and Q(sqrt 2) arithmetic, no float in the check) for the linear-cluster witnesses
LC4 (eq. 5) and LC5 (eq. 6) of Li, Hu, Deng, Scarani, arXiv 2608.05271v1.

(1) Quantum value: for the fixed observables, the maximum over ALL states is lambda_max of the Bell operator W. It is
    proved exactly that lambda_max = L: L*I - W is positive semidefinite (exact LDL^T in Q(sqrt 2): a negative pivot
    fails, a zero pivot is allowed only with a zero row) and singular (one zero pivot), so L is an eigenvalue and none
    is larger. Control: (L - 1e-6)*I - W is not semidefinite.
(2) Bound of the hidden-influence models without signalling (HIC of Li et al.): the LP is solved in floats only to FIND
    the certificates; a rational feasible primal with value B (B is reached) and a rational feasible dual with value B
    (no model exceeds B) are then checked with fractions.
"""

import itertools
import sys
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog


class Q2:
    """a + b√2 con a, b razionali; segno esatto."""

    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = F(a), F(b)

    def __add__(s, o):
        o = o if isinstance(o, Q2) else Q2(o)
        return Q2(s.a + o.a, s.b + o.b)

    def __sub__(s, o):
        o = o if isinstance(o, Q2) else Q2(o)
        return Q2(s.a - o.a, s.b - o.b)

    def __mul__(s, o):
        o = o if isinstance(o, Q2) else Q2(o)
        return Q2(s.a * o.a + 2 * s.b * o.b, s.a * o.b + s.b * o.a)

    def inv(s):
        d = s.a * s.a - 2 * s.b * s.b
        assert d != 0
        return Q2(s.a / d, -s.b / d)

    def sign(s):
        if s.a == 0 and s.b == 0:
            return 0
        if s.a >= 0 and s.b >= 0:
            return 1
        if s.a <= 0 and s.b <= 0:
            return -1
        d = s.a * s.a - 2 * s.b * s.b  # segno di |a| − |b|√2
        return (1 if s.a > 0 else -1) * (1 if d > 0 else -1)


# operatori a una via, scritti come (parte razionale, parte in 1/√2 = √2/2)
I2 = [[1, 0], [0, 1]]
X = [[0, 1], [1, 0]]
Z = [[1, 0], [0, -1]]


def q2m(M, scale=Q2(1)):
    return [[scale * Q2(x) for x in r] for r in M]


H = Q2(0, F(1, 2))  # 1/√2
OPS = {
    "A": [q2m(X), q2m(Z)],
    "B": [q2m([[1, 1], [1, -1]], H), q2m([[1, -1], [-1, -1]], H)],
    "C": [q2m(Z), q2m(X)],
    "D": [q2m(X), q2m(Z)],
    "E": [q2m(Z), q2m(X)],
}
LC4 = [(1, "A0 B0"), (1, "A0 B1"), (1, "A1 B0 D0"), (-1, "A1 B1 D0"), (2, "C0 D0"), (2, "A0 C1 D1")]
LC5 = [
    (1, "A0 B0"),
    (1, "A0 B1"),
    (-1, "B0 D1"),
    (-1, "B1 D1"),
    (1, "B0 E1"),
    (1, "B1 E1"),
    (2, "A0 C1 D1"),
    (2, "A0 C1 E1"),
    (-2, "D1 E1"),
    (1, "A0 B0 D1 E1"),
    (1, "A0 B1 D1 E1"),
    (2, "A1 B0 D0 E0"),
    (-2, "A1 B1 D0 E0"),
    (4, "C0 D0 E0"),
]


def term(cf, s, parties):
    """Closed reading of one term: an integer coefficient and distinct parties of `parties`, each with setting 0 or 1."""
    if type(cf) is not int:
        raise ValueError(f"coefficient {cf!r}: an integer is required, the certificate is exact")
    t = {}
    for x in s.split():
        if len(x) != 2 or x[0] not in parties or x[1] not in "01" or x[0] in t:
            raise ValueError(f"term {s!r}: {x!r} is not a party of {parties!r} with setting 0 or 1, named once")
        t[x[0]] = int(x[1])
    return t


def kron(A, B):
    return [
        [A[i][j] * B[k][l] for j in range(len(A)) for l in range(len(B))] for i in range(len(A)) for k in range(len(B))
    ]


def bell_operator(terms, parties):
    d = 2 ** len(parties)
    W = [[Q2(0)] * d for _ in range(d)]
    for cf, s in terms:
        t = term(cf, s, parties)
        M = [[Q2(1)]]
        for p in parties:
            M = kron(M, OPS[p][t[p]] if p in t else q2m(I2))
        W = [[W[i][j] + M[i][j] * Q2(cf) for j in range(d)] for i in range(d)]
    return W


def psd_singular(M):
    """LDLᵀ esatta su matrice simmetrica in Q(√2). Ritorna (psd, n_pivot_nulli)."""
    A = [r[:] for r in M]
    n = len(A)
    if any(len(r) != n for r in A) or any((A[i][j] - A[j][i]).sign() != 0 for i in range(n) for j in range(i)):
        raise ValueError("not a symmetric square matrix")  # not an assert: python -O would drop it
    zeros = 0
    for k in range(n):
        s = A[k][k].sign()
        if s < 0:
            return False, zeros
        if s == 0:
            if any(A[k][j].sign() != 0 for j in range(k + 1, n)):
                return False, zeros
            zeros += 1
            continue
        inv = A[k][k].inv()
        for i in range(k + 1, n):
            if A[i][k].sign() == 0:
                continue
            f = A[i][k] * inv
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - f * A[k][j]
    return True, zeros


def quantum_certificate(terms, parties, L):
    W = bell_operator(terms, parties)
    d = len(W)
    M = [[(L if i == j else Q2(0)) - W[i][j] for j in range(d)] for i in range(d)]
    return psd_singular(M)


# ---------------- LP HIC (Li et al.): parti precoci fanno da «sorgente», le altre strategie deterministiche -------------
def hic_lp(terms, parties, early):
    n = len(parties)
    if len(set(parties)) != n or not set(early) <= set(parties):
        raise ValueError(f"parties {parties!r} must be distinct and contain the early ones {early!r}")
    late = [p for p in parties if p not in early]
    sh = (2,) * (2 * n)

    def idx(o, s):
        return int(np.ravel_multi_index(tuple(o) + tuple(s), sh))

    cv = np.zeros(2 ** (2 * n))
    for cf, st in terms:
        t = term(cf, st, parties)
        s = tuple(t.get(p, 0) for p in parties)
        for o in itertools.product((0, 1), repeat=n):
            cv[idx(o, s)] += cf * (-1) ** sum(o[i] for i, p in enumerate(parties) if p in t)
    K = list(itertools.product((0, 1), repeat=2 * len(late)))
    V = [
        (oe, se, k)
        for oe in itertools.product((0, 1), repeat=len(early))
        for se in itertools.product((0, 1), repeat=len(early))
        for k in range(len(K))
    ]
    M = np.zeros((len(cv), len(V)))
    pe = [parties.index(p) for p in early]
    pl = [parties.index(p) for p in late]
    for j, (oe, se, k) in enumerate(V):
        strat = K[k]
        for sl in itertools.product((0, 1), repeat=len(late)):
            o = [0] * n
            s = [0] * n
            for i, q in enumerate(pe):
                o[q] = oe[i]
                s[q] = se[i]
            for i, q in enumerate(pl):
                s[q] = sl[i]
                o[q] = strat[2 * i + sl[i]]
            M[idx(o, s), j] = 1
    rows = []
    for se in itertools.product((0, 1), repeat=len(early)):
        rows.append(np.array([1.0 if v[1] == se else 0.0 for v in V]))
    nnorm = len(rows)
    for p in range(n):
        oth = [i for i in range(n) if i != p]
        for oo in itertools.product((0, 1), repeat=n - 1):
            for ss in itertools.product((0, 1), repeat=n - 1):
                r = np.zeros(len(cv))
                for op in (0, 1):
                    for sp, sg in ((0, 1), (1, -1)):
                        o = [0] * n
                        s = [0] * n
                        for i, oi, si in zip(oth, oo, ss):
                            o[i] = oi
                            s[i] = si
                        o[p] = op
                        s[p] = sp
                        r[idx(o, s)] += sg
                rows.append(r @ M)
    A = np.array(rows)
    b = np.array([1.0] * nnorm + [0.0] * (len(rows) - nnorm))
    c = cv @ M
    keep = np.flatnonzero(np.abs(A).sum(1) > 0)
    assert not np.delete(b, keep).any(), "riga nulla con termine noto non nullo: il problema sarebbe impossibile"
    A, b = A[keep], b[keep]
    res = linprog(-c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    return A, b, c, res


def rat(v, den=10**6):
    return [F(x).limit_denominator(den) for x in v]


def lp_certificate(A, b, c, res):
    if getattr(res, "status", 0) != 0:
        raise ValueError("the LP was not solved: no certificate")
    if not all(np.array_equal(v, np.round(v)) for v in (A, b, c)):
        raise ValueError("A, b, c must be integers for an exact check")
    if len(res.x) != len(c) or len(res.eqlin.marginals) != len(b):
        raise ValueError("solution and system of different sizes")
    Ai = [[F(int(round(x))) for x in r] for r in A]
    bi = [F(int(round(x))) for x in b]
    ci = [F(int(round(x))) for x in c]
    # primale: solo il supporto, risolto esatto con sympy sul supporto
    import sympy

    sup = [j for j, x in enumerate(res.x) if x > 1e-9]
    Ms = sympy.Matrix([[Ai[i][j] for j in sup] for i in range(len(Ai))])
    bs = sympy.Matrix(bi)
    sol, params = Ms.gauss_jordan_solve(bs)
    sol = sol.subs({p: 0 for p in params})
    x = [F(0)] * len(ci)
    for k, j in enumerate(sup):
        x[j] = F(str(sympy.nsimplify(sol[k])))
    prim_ok = all(xi >= 0 for xi in x) and all(sum(Ai[i][j] * x[j] for j in sup) == bi[i] for i in range(len(Ai)))
    prim_val = sum(ci[j] * x[j] for j in sup)
    # duale: y libero, Aᵀy ≥ c, bᵀy = B (minimizzazione di bᵀy); da HiGHS i moltiplicatori del problema in −c
    y = rat([-m for m in res.eqlin.marginals])
    dual_ok = all(sum(Ai[i][j] * y[i] for i in range(len(Ai))) >= ci[j] for j in range(len(ci)))
    dual_val = sum(bi[i] * y[i] for i in range(len(bi)))
    return prim_ok, prim_val, dual_ok, dual_val


def main():
    ok = True
    # ASCII only: a cp1252 pipe or console (Windows) cannot encode the Greek and mathematical signs
    print("Valore quantistico (lambda_max esatto dell'operatore di Bell):")
    for name, terms, parties, L in (("LC4", LC4, "ABCD", Q2(4, 2)), ("LC5", LC5, "ABCDE", Q2(6, 4))):
        psd, z = quantum_certificate(terms, parties, L)
        print(
            f"  {name}: L = {L.a}+{L.b}*sqrt2  L*I-W semidefinita = {psd}, pivot nulli = {z}  -> lambda_max = L esatto: {psd and z > 0}"
        )
        psd2, _ = quantum_certificate(terms, parties, L - Q2(F(1, 10**6)))
        ok = ok and psd and z > 0 and not psd2
        print(f"        controllo positivo: (L - 1e-6)*I - W semidefinita = {psd2} (deve essere False)")
    print("Limite HIC (LP con certificato razionale):")
    for name, terms, parties, early, B in (("LC4", LC4, "ABCD", "AD", 6), ("LC5", LC5, "ABCDE", "ADE", 10)):
        A, b, c, res = hic_lp(terms, parties, early)
        po, pv, do, dv = lp_certificate(A, b, c, res)
        print(
            f"  {name}: float {-res.fun:.9f}; primale razionale ammissibile = {po}, valore {pv}; "
            f"duale razionale ammissibile = {do}, valore {dv}  -> limite = {B} esatto: {po and do and pv == dv == B}"
        )
        ok = ok and po and do and pv == dv == B
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
