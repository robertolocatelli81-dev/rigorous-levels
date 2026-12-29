# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""tests/test_lehmann_20261229.py — method "lehmann": bounds from trial vectors and one count (docs/PROOF.md).
Truth: Arb enclosures of a larger matrix (python-flint `acb_mat.eig`) and the bisection method, whose lower bound has
another proof. Hostile trial vectors may lose the interval, never the truth. Positive control: without the count or
with the Hamiltonian cut at the basis the same bench sees wrong intervals."""
import random
import unittest
from fractions import Fraction
from unittest import mock

import numpy as np

try:
    import flint
except ImportError:
    flint = None

from rigorous_levels import GUARANTEED, DeadlineExceeded, OutOfDomain, Rotor, guaranteed_levels
from rigorous_levels import guaranteed_intervals as GI


def meet(a, b) -> bool:
    """Every level of a and of b (two guaranteed enclosures of the same numbers) has a common point."""
    return all(max(x, y) <= min(z, t) for x, y, z, t in zip(a.low, b.low, a.high, b.high))


def arb_levels(r, n, k):
    """k lowest eigenvalues of the matrix cut at |n| ≤ n as Arb balls (another algorithm: acb_mat.eig, 400 bits)."""
    old = flint.ctx.prec
    flint.ctx.prec = 400
    try:
        ns = range(-n, n + 1)
        c = dict(r.cosines)
        q = Fraction(r.n_g)

        def entry(i, j):
            x = 4 * Fraction(r.E_C) * (i - q) ** 2 if i == j else Fraction(c.get(abs(i - j), 0.0)) / 2
            return flint.arb(flint.fmpq(x.numerator, x.denominator))
        ev = flint.acb_mat([[entry(i, j) for j in ns] for i in ns]).eig(algorithm="rump")
        return sorted((z.real for z in ev), key=lambda x: float(x.mid()))[:k]
    finally:
        flint.ctx.prec = old


@unittest.skipIf(flint is None, "python-flint missing")
class TestLehmann(unittest.TestCase):

    def cases(self, n=24, seed=20261229):
        rng = random.Random(seed)
        for _ in range(n):
            ec = 10 ** rng.uniform(-3, 3)
            cos = {m: rng.choice((-1, 1)) * ec * 10 ** rng.uniform(-3, 3.5) for m in rng.sample(range(1, 7), rng.randint(1, 3))}
            yield Rotor(ec, cos, n_g=rng.choice((0.0, 0.5, 0.25, rng.uniform(-3, 3)))), rng.randint(1, 9)

    def test_meets_the_bisection(self):
        for r, k in self.cases():
            w = 1e-11 * max(r.E_C, r.potential_energy)
            a, b = guaranteed_levels(r, k, w, method="lehmann"), guaranteed_levels(r, k, w, method="predicted")
            self.assertEqual((a.state, len(a.low)), (GUARANTEED, k), r)
            self.assertLessEqual(max(h - l for l, h in zip(a.low, a.high)), Fraction(w))
            self.assertTrue(meet(a, b), (r, k))
            for s, l, h in zip(a.strings, a.low, a.high):
                self.assertTrue(Fraction(s[0]) <= l <= h <= Fraction(s[1]))

    def test_arb_eigenvalues_of_a_larger_matrix_inside(self):
        for r in (Rotor.transmon(0.3, 15.0, 0.25), Rotor.transmon(1.0, 3.0, 0.4), Rotor(0.2, {1: -4.0, 2: 3.0}, n_g=0.1)):
            iv = guaranteed_levels(r, 5, 1e-13, method="lehmann")
            for j, x in enumerate(arb_levels(r, 28, 5)):
                self.assertTrue(float(x.rad()) < 1e-20)
                mid = Fraction(int(x.mid().man_exp()[0])) * Fraction(2) ** int(x.mid().man_exp()[1])
                self.assertTrue(iv.low[j] <= mid <= iv.high[j], (r, j))
                self.assertFalse(iv.low[j] <= mid + Fraction(1, 10 ** 12) <= iv.high[j])      # positive control

    def test_free_rotor_and_exact_degeneracy(self):
        """V = 0: levels 4E_C(n − n_g)², every one double at n_g = 0 (but n = 0) and ½."""
        for ng in (0.0, 0.5, 0.125):
            exact = sorted(4 * (n - Fraction(ng)) ** 2 for n in range(-9, 10))[:8]
            for r in (Rotor(1.0, {}, n_g=ng), Rotor(1.0, {1: 0.0}, n_g=ng)):
                iv = guaranteed_levels(r, 8, method="lehmann")
                self.assertEqual(iv.state, GUARANTEED)
                self.assertTrue(all(l <= e <= h for l, e, h in zip(iv.low, exact, iv.high)))

    def test_near_degenerate_pairs(self):
        """n_g within 1e-15…1e-6 of ½ with a tiny E_J: splittings from 1e-14 up, pairs closer than any gap the float
        eigenvectors resolve; and cos 2φ alone, two uncoupled parities."""
        for eps in (0.0, 2.0 ** -52, 1e-12, 1e-6):
            for ej in (1e-14, 1e-9, 1e-3):
                r = Rotor.transmon(1.0, ej, 0.5 - eps)
                a, b = guaranteed_levels(r, 6, 1e-15, method="lehmann"), guaranteed_levels(r, 6, 1e-15)
                self.assertEqual(a.state, GUARANTEED)
                self.assertTrue(meet(a, b), (eps, ej))
        r = Rotor(0.1, {2: 40.0})
        self.assertTrue(meet(guaranteed_levels(r, 8, method="lehmann"), guaranteed_levels(r, 8)))

    def test_hostile_vectors_never_lose_the_truth(self):
        """LAPACK replaced by a liar: noise, a level left out, permuted or repeated vectors, wrong energies."""
        import scipy.linalg
        real = scipy.linalg.eig_banded
        rng = np.random.default_rng(5)
        r = Rotor.transmon(0.3, 15.0, 0.25)
        truth = guaranteed_levels(r, 4)
        got = {}

        def liar(kind):
            def f(A, **kw):
                E, X = real(A, **{**kw, "select_range": (0, 8)})
                n = kw["select_range"][1] + 1
                if kind == "noise":
                    X = X + 1e-8 * rng.standard_normal(X.shape) / np.sqrt(len(X))
                elif kind == "ground state left out":
                    E, X = E[1:], X[:, 1:]
                elif kind == "level 2 left out":
                    E, X = np.delete(E, 2), np.delete(X, 2, axis=1)
                elif kind == "energies of other levels":
                    E = E - 3.0
                elif kind == "reversed":
                    X = X[:, n - 1::-1]
                elif kind == "repeated":
                    X[:, 1] = X[:, 0]
                elif kind == "random":
                    X = np.linalg.qr(rng.standard_normal(X.shape))[0]
                elif kind == "zero":
                    X = 0 * X
                return E[:n], X[:, :n]
            return f
        for kind in ("noise", "ground state left out", "level 2 left out", "energies of other levels", "reversed",
                     "repeated", "random", "zero"):
            with mock.patch.object(scipy.linalg, "eig_banded", liar(kind)):
                try:
                    iv = guaranteed_levels(r, 4, 1e-9, method="lehmann", N_limit=200)
                except OutOfDomain:
                    got[kind] = None
                    continue
            got[kind] = iv.state
            self.assertTrue(meet(iv, truth), kind)
        self.assertEqual(got["reversed"] or "WIDE", "WIDE")
        self.assertEqual(got["noise"], GUARANTEED)              # quadratic: residuals ~1e-5, bounds within 1e-9
        self.assertIsNone(got["zero"])

    def test_positive_control_a_defect_is_seen(self):
        """The bench must be able to fail: (a) the outside of the basis declared high without a proof, at a cut that
        truncates; (b) the count not done and the ground state missing from the vectors."""
        import scipy.linalg
        r = Rotor.transmon(1.0, 2000.0)
        truth = guaranteed_levels(r, 4)
        real = scipy.linalg.eig_banded
        from rigorous_levels import _lehmann as L
        enclose = L.enclose

        def cut(fl, U, HU, *a, **kw):                        # H U restricted to the basis: the truncated matrix
            inside = np.array([any(row) for row in U])
            return enclose(fl, U[inside], HU[inside], *a, **kw)
        with mock.patch.object(L, "enclose", cut), mock.patch.object(GI, "_l_out", lambda *a: Fraction(10 ** 9)), \
                mock.patch.object(GI, "_choose_alpha", lambda *a: Fraction(1, 10 ** 9)):
            bad = GI._lehmann_attempt(flint, Rotor.transmon(1.0, 2000.0), 14, 4, Fraction(1, 10 ** 9), 128, None)
        self.assertIsNotNone(bad)
        self.assertFalse(any(l <= h2 and l2 <= h for l, h, l2, h2 in zip(bad[0], bad[1], truth.low, truth.high)))

        def skip(A, **kw):
            E, X = real(A, **{**kw, "select_range": (0, 8)})
            return E[1:8], X[:, 1:8]
        with mock.patch.object(scipy.linalg, "eig_banded", skip), mock.patch.object(GI, "_count_arb", lambda *a: (0, 128)):
            bad = guaranteed_levels(r, 4, 1e-9, method="lehmann")
        self.assertFalse(meet(bad, truth))

    def test_the_proof_conditions_are_enforced(self):
        """Each condition of the proof made to fail alone: the cut is refused (None)."""
        args = (flint, Rotor.transmon(0.3, 15.0), 30, 4, Fraction(1, 10 ** 9), 128, None)
        self.assertIsNotNone(GI._lehmann_attempt(*args))
        for name, bad in (("_choose_alpha", lambda *a: Fraction(1, 10 ** 9)), ("_choose_alpha", lambda *a: Fraction(0)),
                          ("_count_arb", lambda *a: (-1, 1024)), ("_count_arb", lambda *a: (99, 128)),
                          ("_l_out", lambda *a: Fraction(-10 ** 6))):
            with mock.patch.object(GI, name, bad):
                self.assertIsNone(GI._lehmann_attempt(*args), name)
        self.assertIsNone(GI._lehmann_attempt(flint, Rotor.transmon(0.3, 15.0), 2, 5, Fraction(1), 128, None))
        with mock.patch.object(GI, "_count_arb", side_effect=GI._count_arb) as spy:     # taken on the lowered block
            alpha = GI._lehmann_attempt(*args)[3]
        self.assertEqual(spy.call_args.args[1], GI._matrix(args[1], 30, alpha)[0])
        self.assertLess(spy.call_args.args[1][0], GI._matrix(args[1], 30, None)[0][0])

    def test_inertia_of_integer_matrices(self):
        from rigorous_levels._lehmann import negatives
        b, before = 2 ** 200, flint.ctx.prec        # another test file may have left it at 128
        self.assertEqual(negatives(flint, [[b, b], [b, b - 1]]), 1)         # decided only above 200 bits
        self.assertEqual(negatives(flint, [[b, b], [b, b + 1]]), 0)
        self.assertEqual(negatives(flint, [[-3, 1], [1, -3]]), 2)
        self.assertIsNone(negatives(flint, [[1, 1], [1, 1]]))               # singular: no certain sign, no count
        self.assertEqual(flint.ctx.prec, before)

    def test_extreme_scales(self):
        for ec, ej in ((1e-12, 1e-10), (1e6, 1e7), (1.0, 1e6), (1.0, 1e-300), (5e-324, 0.0), (1e300, 1e300)):
            r = Rotor.transmon(ec, ej, 0.3)
            try:
                iv = guaranteed_levels(r, 3, 1e-9 * max(ec, ej), method="lehmann", deadline=20)
            except OutOfDomain:
                self.assertIn(ec, (5e-324, 1e300))
                continue
            self.assertEqual(iv.state, GUARANTEED, (ec, ej))
            if ec >= 1e-12 and ej <= 1e7 and ec < 1e300:
                self.assertTrue(meet(iv, guaranteed_levels(r, 3, 1e-9 * max(ec, ej), method="predicted")), (ec, ej))

    def test_closed_inputs_and_deadline(self):
        r = Rotor.transmon(0.3, 15.0)
        for m in ("Lehmann", "", None, 1, ["lehmann"]):
            with self.assertRaises(OutOfDomain):
                guaranteed_levels(r, 3, method=m)
        with self.assertRaises(DeadlineExceeded):
            guaranteed_levels(r, 3, method="lehmann", deadline=0)


if __name__ == "__main__":
    unittest.main()
