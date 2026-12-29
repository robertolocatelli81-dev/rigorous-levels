# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""tests/test_coupled_rotors.py — two rotors coupled by n₁n₂ (docs/PROOF.md, "Two coupled rotors").
Truths with another proof: g = 0 (sums of the single levels) and E_J1 = 0 (n₁ conserved: one rotor per n₁, with a
shifted n_g), both from the bisection intervals of one rotor, the second at any g. Positive control in each."""
import random
import unittest
from fractions import Fraction
from unittest import mock

import numpy as np

try:
    import flint
except ImportError:
    flint = None

from rigorous_levels import (GUARANTEED, OutOfDomain, DeadlineExceeded, Rotor, guaranteed_levels, guaranteed_two_rotor_levels,
                             guaranteed_zz)
from rigorous_levels import coupled_rotors as CR

A, B = Rotor.transmon(0.30, 15.0), Rotor.transmon(0.28, 13.0)


def contains(iv, truth, shift=Fraction(0)):
    """truth: ascending (low, high) enclosures; each must meet the interval of the same index."""
    return all(l <= h2 + shift and l2 + shift <= h for l, h, (l2, h2) in zip(iv.low, iv.high, truth))


def merged(pairs, k):
    """The j-th smallest number of a family lies between the j-th smallest low and the j-th smallest high."""
    return list(zip(sorted(l for l, _ in pairs), sorted(h for _, h in pairs)))[:k]


def dense(r1, r2, g, n1, n2):
    def one(r, n):
        ns = np.arange(-n, n + 1)
        H = np.diag(4 * r.E_C * (ns - r.n_g) ** 2)
        for m, c in r.cosines:
            H += c / 2 * (np.eye(len(ns), k=m) + np.eye(len(ns), k=-m))
        return H, np.diag(ns)
    (h1, q1), (h2, q2) = one(r1, n1), one(r2, n2)
    return np.kron(h1, np.eye(len(h2))) + np.kron(np.eye(len(h1)), h2) + g * np.kron(q1, q2)


@unittest.skipIf(flint is None, "python-flint missing")
class TestTwoRotors(unittest.TestCase):

    def test_no_coupling_is_the_sum(self):
        for r1, r2 in ((A, B), (Rotor.transmon(1.0, 5.0, 0.5), Rotor(0.5, {1: -3.0, 2: 1.0}, n_g=0.2)), (A, A)):
            iv = guaranteed_two_rotor_levels(r1, r2, 0.0, 9)
            a, b = guaranteed_levels(r1, 9), guaranteed_levels(r2, 9)
            truth = merged([(x + z, y + t) for x, y in zip(a.low, a.high) for z, t in zip(b.low, b.high)], 9)
            self.assertEqual(iv.state, GUARANTEED)
            self.assertTrue(contains(iv, truth))
            self.assertFalse(contains(iv, truth, Fraction(1, 10 ** 8)))          # positive control

    def test_first_junction_off_any_coupling(self):
        """E_J1 = 0: H = ⊕_n₁ 4E_C1(n₁ − n_g1)² + g n₁n_g2 − g²n₁²/(16E_C2) + rotor 2 at n_g2 − g n₁/(8E_C2). Values
        chosen dyadic, so that the shifted n_g are exact floats."""
        for ec1, ng1, ec2, ej2, ng2, g in ((0.5, 0.25, 0.25, 6.0, 0.125, 0.5), (0.5, 0.0, 0.5, 3.0, 0.0, 3.5),
                                           (1.0, 0.5, 0.25, 9.0, 0.5, -2.0), (0.25, 0.0, 2.0, 1.0, 0.25, 4.0)):
            pairs = []
            for n1 in range(-8, 9):
                q = Fraction(ng2) - Fraction(g) * n1 / (8 * Fraction(ec2))
                self.assertEqual(Fraction(float(q)), q)
                iv = guaranteed_levels(Rotor.transmon(ec2, ej2, float(q)), 7)
                e = (4 * Fraction(ec1) * (n1 - Fraction(ng1)) ** 2 + Fraction(g) * n1 * Fraction(ng2)
                     - Fraction(g) ** 2 * n1 ** 2 / (16 * Fraction(ec2)))
                pairs += [(e + l, e + h) for l, h in zip(iv.low, iv.high)]
            truth = merged(pairs, 7)
            off, on = Rotor(ec1, {}, n_g=ng1), Rotor.transmon(ec2, ej2, ng2)
            for iv in (guaranteed_two_rotor_levels(off, on, g, 7), guaranteed_two_rotor_levels(on, off, g, 7)):
                self.assertEqual(iv.state, GUARANTEED)
                self.assertTrue(contains(iv, truth), g)
                self.assertFalse(contains(iv, truth, Fraction(1, 10 ** 8)))

    def test_random_against_a_larger_float_matrix(self):
        """Float64 of a basis larger than the one used: within 1e-9 plus the float noise; a level moved by 1e-6 is seen."""
        rng = random.Random(7)
        for _ in range(8):
            r1 = Rotor(rng.uniform(0.2, 2), {1: rng.uniform(-9, 9), 2: rng.uniform(-3, 3)}, n_g=rng.uniform(-1, 1))
            r2 = Rotor.transmon(rng.uniform(0.2, 2), rng.uniform(0, 12), rng.uniform(-1, 1))
            g = rng.uniform(-0.9, 0.9) * 8 * (r1.E_C * r2.E_C) ** 0.5
            iv = guaranteed_two_rotor_levels(r1, r2, g, 6)
            E = np.linalg.eigvalsh(dense(r1, r2, g, 18, 18))[:6]
            self.assertTrue(all(float(l) - 1e-10 <= e <= float(h) + 1e-10 for l, h, e in zip(iv.low, iv.high, E)), (r1, r2, g))
            self.assertFalse(float(iv.low[2]) - 1e-10 <= E[2] + 1e-6 <= float(iv.high[2]) + 1e-10)

    def test_zz(self):
        z = guaranteed_zz(A, B, 0.02)
        self.assertLessEqual(z.high - z.low, 4 * Fraction(1e-9))
        self.assertEqual([z.levels[x].index for x in ((0, 0), (0, 1), (1, 0), (1, 1))], [0, 1, 2, 4])
        E, V = np.linalg.eigh(dense(A, B, 0.02, 16, 16))
        zz = E[4] - E[2] - E[1] + E[0]
        self.assertTrue(float(z.low) - 1e-11 <= zz <= float(z.high) + 1e-11)
        self.assertTrue(-3.0645e-3 < float(z.low) < float(z.high) < -3.0644e-3)
        self.assertFalse(float(z.low) <= zz + 1e-8 <= float(z.high))
        b1, b2 = (np.linalg.eigh(dense(r, Rotor(1.0, {}), 0.0, 16, 0))[1] for r in (A, B))
        for (i, j), lev in z.levels.items():
            true = abs(np.kron(b1[:, i], b2[:, j]) @ V[:, lev.index])
            self.assertTrue(true - 1e-5 < lev.overlap_low <= true + 1e-12, (i, j))
        s = guaranteed_zz(B, A, 0.02)                                    # the two qubits exchanged
        self.assertTrue(s.low <= z.high and z.low <= s.high)
        self.assertEqual(s.levels[(0, 1)].index, z.levels[(1, 0)].index)

    def test_zz_without_coupling_contains_zero(self):
        z = guaranteed_zz(A, B, 0.0, 1e-10)
        self.assertTrue(z.low <= 0 <= z.high)
        self.assertLessEqual(float(z.high - z.low), 4e-10)

    def test_labels_refused(self):
        with self.assertRaisesRegex(OutOfDomain, "mixed level"):
            guaranteed_zz(A, A, 0.02)                                    # equal qubits: (|01⟩ ± |10⟩)/√2
        with self.assertRaisesRegex(OutOfDomain, "not separated"):
            guaranteed_zz(A, A, 0.0)                                     # exactly degenerate
        with self.assertRaisesRegex(OutOfDomain, "raise k"):
            guaranteed_zz(A, B, 0.02, k=5)
        with self.assertRaisesRegex(OutOfDomain, "not separated"):      # bare transmon with no junction at n_g = ½
            guaranteed_zz(Rotor(0.3, {}, n_g=0.5), B, 0.02)

    def test_domain(self):
        with self.assertRaisesRegex(OutOfDomain, "positive definite"):
            guaranteed_two_rotor_levels(Rotor(1.0, {}), Rotor(1.0, {}), 8.0)
        near = guaranteed_two_rotor_levels(Rotor(1.0, {}), Rotor(1.0, {}), 7.0, 5)   # exact: min over integers
        exact = sorted(4 * a * a + 4 * b * b + 7 * a * b for a in range(-20, 21) for b in range(-20, 21))[:5]
        self.assertTrue(all(l <= e <= h for l, e, h in zip(near.low, exact, near.high)))
        for bad in (dict(g=1), dict(g=float("nan")), dict(g=True), dict(g="0.02"), dict(k=0), dict(k=41), dict(k=True),
                    dict(k=2.0), dict(width=0), dict(width=float("inf")), dict(width="1"), dict(deadline=-1),
                    dict(deadline="x"), dict(r1=None), dict(r2=(0.3, 15.0)), dict(r1=Rotor(0.3, {1: 1.0}, {1: 1.0}))):
            for fn, k in ((guaranteed_two_rotor_levels, 4), (guaranteed_zz, 12)):
                with self.assertRaises(OutOfDomain, msg=str(bad)):
                    fn(**{**dict(r1=A, r2=B, g=0.02, k=k), **bad})
        with self.assertRaises(DeadlineExceeded):
            guaranteed_two_rotor_levels(A, B, 0.02, deadline=0)
        with self.assertRaisesRegex(OutOfDomain, "no charge basis"):
            guaranteed_two_rotor_levels(Rotor.transmon(1.0, 1e7), B, 0.0)

    def test_deadline_is_looked_at_inside_the_count(self):
        """One count of a wide block can last minutes (cos 24φ, deadline 120 s: back after 404 s): every row looks."""
        import flint
        from rigorous_levels.hyperfine_molecule import _count_below_banded
        rows = []

        def stop():
            rows.append(1)
            if len(rows) == 3:
                raise DeadlineExceeded("stop")
        with self.assertRaises(DeadlineExceeded):
            _count_below_banded(flint, [flint.arb(i) for i in range(9)], {}, 1, flint.arb(4), stop)
        self.assertEqual(len(rows), 3)
        self.assertEqual(_count_below_banded(flint, [flint.arb(i) for i in range(9)], {}, 1, flint.arb(3.5)), 4)
        given = []
        real = CR._count_below_banded
        with mock.patch.object(CR, "_count_below_banded", lambda *a: given.append(a[5:]) or real(*a)):
            guaranteed_two_rotor_levels(A, B, 0.02, 4, deadline=600)
        self.assertTrue(given and all(len(g) == 1 and callable(g[0]) for g in given), given)

    def test_bound_outside_the_box(self):
        """_outside ≤ the diagonal at every integer site with |n_r| > N, and not lower than its minimum by more than E_Cs
        (the distance of a real minimum in n_s from an integer one); None only when the vertex is beyond the cut."""
        rng = random.Random(11)
        none = 0
        for _ in range(300):
            r = Rotor(rng.uniform(0.05, 2), {}, n_g=rng.uniform(-6, 6))
            s = Rotor(rng.uniform(0.05, 2), {}, n_g=rng.uniform(-6, 6))
            g, N = Fraction(rng.uniform(-0.8, 0.8) * 8 * (r.E_C * s.E_C) ** 0.5), rng.randint(1, 8)
            x, y = np.meshgrid([v for v in range(-45, 46) if abs(v) > N], np.arange(-90, 91))
            D = 4 * r.E_C * (x - r.n_g) ** 2 + 4 * s.E_C * (y - s.n_g) ** 2 + float(g) * x * y
            t = np.unravel_index(np.argmin(D), D.shape)
            site = CR._quad(r, s, g, int(x[t]), int(y[t]))
            o = CR._outside(r, s, g, N)
            if o is None:
                none += 1
                a, b = 4 * r.E_C, 4 * s.E_C
                self.assertGreater(abs(2 * a * r.n_g - float(g) * s.n_g) / (2 * a - float(g) ** 2 / (2 * b)), N + 1 - 1e-9)
                continue
            self.assertLessEqual(o, site)
            self.assertLessEqual(site - o, Fraction(s.E_C) + Fraction(1, 10 ** 9))
        self.assertTrue(20 < none < 280)

    def test_decoupling_is_below_h_as_a_form(self):
        """H − (H_I′ ⊕ L_out) ≥ 0 on a larger box, on seeded cases that include flat charging energies (the bound of the
        cosines nearly reached), boxes long along either axis and unequal weights; and it is not ≥ 0 for each weaker
        block: the diagonal of I not lowered, or L_out without one of its cosine terms."""
        rng = random.Random(3)
        seen = [0] * 4
        for i in range(40):
            flat = i % 2 == 0
            r1, r2 = (Rotor(0.01 if flat else rng.uniform(0.1, 0.5), {1: rng.uniform(1, 4), 2: rng.uniform(-1, 1)},
                            n_g=rng.uniform(-0.5, 0.5)) for _ in (1, 2))
            g = Fraction(rng.uniform(-0.3, 0.3) * 8 * (r1.E_C * r2.E_C) ** 0.5)
            N1, N2 = ((2, 4), (4, 2), (3, 3))[i % 3]
            a1, a2 = Fraction(rng.uniform(0.2, 1.5)), Fraction(rng.uniform(0.2, 1.5))
            o1, o2 = CR._outside(r1, r2, g, N1), CR._outside(r2, r1, g, N2)
            s1, s2 = (sum(abs(b) for b in CR._halves(r).values()) for r in (r1, r2))
            self.assertIsNotNone(o1)
            n1, n2 = N1 + 10, N2 + 10
            H = dense(r1, r2, float(g), n1, n2)
            grid = [(x, y) for x in range(-n1, n1 + 1) for y in range(-n2, n2 + 1)]

            def lowest(b1, b2, L):
                diag, off, band = CR._inner(r1, r2, g, N1, N2, b1, b2)
                long, short = ((N2, N1) if N1 < N2 else (N1, N2))
                pos = {}
                for o in range(-long, long + 1):
                    for q in range(-short, short + 1):
                        pos[(q, o) if N1 < N2 else (o, q)] = len(pos)
                B = np.diag([float(L)] * len(grid))
                inside = [t for t, site in enumerate(grid) if site in pos]
                A = np.diag([float(d) for d in diag])
                for (p, q), v in off.items():
                    self.assertTrue(0 < p - q <= band)
                    A[p, q] = A[q, p] = float(v)
                order = [pos[grid[t]] for t in inside]
                B[np.ix_(inside, inside)] = A[np.ix_(order, order)]
                return np.linalg.eigvalsh(H - B)[0]
            L = CR._l_out(o1, o2, s1, s2, a1, a2)
            self.assertGreater(lowest(a1, a2, L), -1e-9, i)
            zero = Fraction(0)
            for t, args in enumerate(((zero, a2, L), (a1, zero, L), (a1, a2, CR._l_out(o1, o2, s1, zero, a1, a2)),
                                      (a1, a2, CR._l_out(o1, o2, zero, s2, a1, a2)))):
                seen[t] += lowest(*args) < -1e-6
        self.assertTrue(all(n > 0 for n in seen), seen)

    def test_inner_block_does_not_depend_on_the_order(self):
        """The two rotors, cuts and weights exchanged together: the same matrix (the shorter axis always runs inside)."""
        a1, a2, g = Fraction(1, 3), Fraction(5, 4), Fraction(1, 7)
        self.assertEqual(CR._inner(A, B, g, 2, 4, a1, a2), CR._inner(B, A, g, 4, 2, a2, a1))
        self.assertNotEqual(CR._inner(A, B, g, 2, 4, a1, a2), CR._inner(B, A, g, 4, 2, a1, a2))

    def test_the_proof_conditions_are_enforced(self):
        """The count and the bound outside, made to fail one at a time: the cut is refused (a tuple: the next cuts)."""
        args = (flint, A, B, Fraction(0.02), 5, Fraction(1, 10 ** 9), 13, 13, None)
        self.assertIsInstance(CR._attempt(*args), CR._Joint)
        eigh = np.linalg.eigh

        def no_ground_state(M):                              # p + 1 levels below σ, p vectors
            E, V = eigh(M)
            return E[1:], V[:, 1:]
        with mock.patch.object(np.linalg, "eigh", no_ground_state):
            self.assertIsInstance(CR._attempt(*args), tuple)
        for bad in (lambda s, m: Fraction(1, 10 ** 9), lambda s, m: Fraction(0)):
            with mock.patch.object(CR, "_choose_alpha", bad):
                self.assertIsInstance(CR._attempt(*args), tuple)
        with mock.patch.object(CR, "_count_below_banded", lambda *a: None):
            self.assertIsInstance(CR._attempt(*args), tuple)
        with mock.patch.object(CR, "_inner", side_effect=CR._inner) as spy:      # the count is taken on the lowered block
            CR._attempt(*args)
        self.assertTrue(all(a > 0 for a in spy.call_args.args[-2:]))

    def test_overlap_bound_pays_for_every_vector(self):
        """overlap_low = overlap − e_i − e_j − e_ℓ: (a) a declared error of the bare vectors is subtracted in full; (b) a
        joint trial vector replaced by the bare product overlaps it by 1, the true level by less."""
        true = guaranteed_zz(A, B, 0.02).levels[(1, 1)].overlap_low
        bare = CR._bare_vectors
        with mock.patch.object(CR, "_bare_vectors", lambda *a: [(v, e + Fraction(1, 16)) for v, e in bare(*a)]):
            low = guaranteed_zz(A, B, 0.02).levels[(1, 1)].overlap_low
        self.assertAlmostEqual(low, true - 1 / 8, places=9)
        eigh = np.linalg.eigh

        def product(M):
            E, V = eigh(M)
            V = V.copy()
            V[:, 4] = 0
            V[CR.BARE + 1, 4] = 1
            return E, V
        with mock.patch.object(np.linalg, "eigh", product):
            J = guaranteed_zz(A, B, 0.01, 0.05)
        true = guaranteed_zz(A, B, 0.01).levels[(1, 1)].overlap_low
        self.assertLess(J.levels[(1, 1)].overlap_low, true)
        self.assertGreater(J.levels[(1, 1)].overlap_low, 0.75)

    def test_width_not_reached(self):
        with mock.patch.object(CR, "DIM_MAX", 800):
            self.assertEqual(guaranteed_two_rotor_levels(A, B, 0.02, 5, 1e-60).state, "WIDE")
            with self.assertRaisesRegex(OutOfDomain, "not enclosed within"):
                guaranteed_zz(A, B, 0.02, 1e-60)
        with self.assertRaisesRegex(OutOfDomain, "at least 5"):
            guaranteed_zz(A, B, 0.02, k=4)

    def test_positive_control_truncated_operator(self):
        """The bench must be able to fail: H cut at the basis and the outside declared high without a proof give narrow
        intervals off the truth at a cut that truncates; the unaltered code refuses that cut."""
        from rigorous_levels import _lehmann as L
        r = Rotor.transmon(1.0, 400.0)
        args = (flint, r, r, Fraction(0), 3, Fraction(1, 10 ** 6), 8, 8, None)
        self.assertIsInstance(CR._attempt(*args), tuple)
        enclose = L.enclose

        def cut(fl, U, HU, *a, **kw):
            inside = np.array([any(row) for row in U])
            return enclose(fl, U[inside], HU[inside], *a, **kw)
        with mock.patch.object(L, "enclose", cut), mock.patch.object(CR, "_outside", lambda *a: Fraction(10 ** 9)), \
                mock.patch.object(CR, "_choose_alpha", lambda *a: Fraction(1, 10 ** 6)):
            bad = CR._attempt(*args)
        self.assertIsInstance(bad, CR._Joint)
        ground = guaranteed_levels(r, 1)
        self.assertGreater(bad.low[0], 2 * ground.high[0])


if __name__ == "__main__":
    unittest.main()
