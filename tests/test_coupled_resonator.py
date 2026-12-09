# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""Tests of rigorous_levels/coupled_resonator.py: the joint levels inside a numpy reference at a much larger basis,
G = 0 equal to the bare rotor plus kΩ (exact control), the two lemmas of the lower bound checked on boxes with three
mutants that must break them (positive control of this test), proven labels and a refused mixed level, closed inputs."""
import importlib.util
import math
import unittest
from fractions import Fraction
from unittest import mock

import numpy as np

FLINT = importlib.util.find_spec("flint") is not None
if FLINT:
    from rigorous_levels import Rotor  # noqa: E402
    from rigorous_levels import coupled_resonator as C  # noqa: E402
    from rigorous_levels.guaranteed_intervals import guaranteed_levels  # noqa: E402


def reference_matrix(EC, cos, Om, G, ng, N, K):
    """H on |n| ≤ N, photons ≤ K (dense numpy)."""
    n = np.arange(-N, N + 1)
    w = 2 * N + 1
    Ht = np.diag(4 * EC * (n - ng) ** 2)
    for m, c in cos.items():
        Ht += c / 2 * (np.eye(w, k=m) + np.eye(w, k=-m))
    a = np.diag(np.sqrt(np.arange(1, K + 1)), 1)
    return np.kron(np.eye(K + 1), Ht) + np.kron(Om * np.diag(np.arange(K + 1)), np.eye(w)) + G * np.kron(a + a.T, np.diag(n))


def reference(EC, cos, Om, G, ng, k, N=30, K=30):
    """The k lowest eigenvalues of H on |n| ≤ N, photons ≤ K (dense numpy): far beyond the bases used here."""
    return np.linalg.eigvalsh(reference_matrix(EC, cos, Om, G, ng, N, K))[:k]


def overlap(EC, EJ, Om, G, j, k, N=30, K=20, ng=0.0):
    """max_v |⟨b_j ⊗ k, v⟩| over the eigenvectors v of H (dense numpy, large basis), b_j the bare eigenvector."""
    n = np.arange(-N, N + 1)
    w = 2 * N + 1
    Ht = np.diag(4 * EC * (n - ng) ** 2) - EJ / 2 * (np.eye(w, k=1) + np.eye(w, k=-1))
    _, bv = np.linalg.eigh(Ht)
    a = np.diag(np.sqrt(np.arange(1, K + 1)), 1)
    H = np.kron(np.eye(K + 1), Ht) + np.kron(Om * np.diag(np.arange(K + 1)), np.eye(w)) + G * np.kron(a + a.T, np.diag(n))
    _, V = np.linalg.eigh(H)
    e = np.zeros(K + 1)
    e[k] = 1.0
    return float(np.max(np.abs(np.kron(e, bv[:, j]) @ V)))


@unittest.skipUnless(FLINT, "python-flint absent")
class TestLevels(unittest.TestCase):
    CASES = [  # (E_C, cosines, Ω, G, n_g): the device KIT of the dataset of Willsch et al. (model E_J;
               # doi:10.26165/JUELICH-DATA/LGRHUH, CC0), a harmonic, an offset charge
        (0.19656717880989896, {1: -24.85218104308307}, 7.453936854590967, 0.0777639122890586, 0.0),
        (0.3, {1: -15.0, 2: 0.4}, 6.0, 0.12, 0.5),
        (0.5, {1: -8.0}, 5.0, 0.2, 0.3),
    ]

    def test_inside_reference(self):
        for EC, cos, Om, G, ng in self.CASES:
            iv = C.guaranteed_coupled_levels(Rotor(EC, cos, n_g=ng), Om, G, k=8, width=1e-9)
            self.assertEqual(iv.state, "GUARANTEED")
            R = reference(EC, cos, Om, G, ng, 8)
            for j in range(8):
                self.assertTrue(float(iv.low[j]) - 1e-11 <= R[j] <= float(iv.high[j]) + 1e-11, (EC, j, R[j], iv.low[j], iv.high[j]))

    def test_G_zero_is_bare_plus_photons(self):
        """Exact control: with G = 0 the joint spectrum is {λ_j(rotor) + kΩ}; the intervals must meet those of the
        bare rotor shifted by kΩ (computed by another code path, guaranteed_levels)."""
        r, Om = Rotor.transmon(0.25, 12.0, 0.2), 5.0
        joint = C.guaranteed_coupled_levels(r, Om, 0.0, k=8, width=1e-9)
        bare = guaranteed_levels(r, 8, 1e-12)
        cand = sorted((bare.low[j] + k * Fraction(Om), bare.high[j] + k * Fraction(Om)) for j in range(8) for k in range(4))
        for j in range(8):
            lo, hi = cand[j]
            self.assertTrue(joint.low[j] <= hi and lo <= joint.high[j], (j, joint.low[j], joint.high[j], lo, hi))


def _box(r, Om, G, N, K, a, b, sign=1, pad=6):
    """H and B = H_IK′ ⊕ H_O′ (docs/PROOF.md) on a box of sites; sign = −1 flips the Young corrections (a mutant)."""
    sites = [(n, k) for k in range(K + pad + 1) for n in range(-N - pad, N + pad + 1)]
    ix = {s: i for i, s in enumerate(sites)}
    inside = lambda n, k: abs(n) <= N and k <= K  # noqa: E731
    D = len(sites)
    H = np.zeros((D, D))
    for (n, k), i in ix.items():
        H[i, i] = 4 * r.E_C * (n - r.n_g) ** 2 + Om * k
        for m, c in r.cosines:
            j = ix.get((n + m, k))
            if j is not None:
                H[i, j] = H[j, i] = c / 2
        j = ix.get((n, k + 1))
        if j is not None:
            H[i, j] = H[j, i] = G * n * math.sqrt(k + 1)
    B = H.copy()
    for i, (n, k) in enumerate(sites):
        for j in range(i + 1, D):
            n2, k2 = sites[j]
            if H[i, j] == 0 or inside(n, k) == inside(n2, k2):
                continue
            w = abs(H[i, j])
            ii, oo = (i, j) if inside(n, k) else (j, i)
            al = b if k != k2 else a
            B[ii, oo] = B[oo, ii] = 0
            B[ii, ii] -= sign * al * w
            B[oo, oo] -= sign * w / al
    out = [i for i, (n, k) in enumerate(sites) if not inside(n, k)]
    return H, B, out


@unittest.skipUnless(FLINT, "python-flint absent")
class TestLemmas(unittest.TestCase):
    """(A) L_out ≤ min of a compression of H_O′ (an upper bound of its true minimum: exceeding it is a proven
    violation); (B) H − B ≥ 0. The mutants must break them, or this test proves nothing."""
    GRID = [(EC, EJ, ng, Om, G, N, K, al) for EC in (0.2, 1.0) for EJ in (0.0, 5.0, 25.0) for ng in (0.0, 0.5)
            for Om in (2.0, 7.0) for G in (0.05, 0.6) for N in (3,) for K in (0, 2) for al in (Fraction(1, 2), Fraction(2))]

    def _count(self, l_out, sign=1):
        bad_a = bad_b = 0
        for EC, EJ, ng, Om, G, N, K, al in self.GRID:
            r = Rotor.transmon(EC, EJ, ng)
            L = l_out(r, Fraction(Om), Fraction(G), N, K, al, al)
            if L is None:
                continue
            H, B, out = _box(r, Om, G, N, K, float(al), float(al), sign)
            bad_a += np.linalg.eigvalsh(B[np.ix_(out, out)])[0] < float(L) - 1e-9
            bad_b += np.linalg.eigvalsh(H - B)[0] < -1e-9
        return bad_a, bad_b

    def test_proof_holds(self):
        self.assertEqual(self._count(C._l_out), (0, 0))

    def test_mutants_break_it(self):
        def no_gershgorin_b(r, Om, G, N, K, a, b):
            EC, ng = Fraction(r.E_C), Fraction(r.n_g)
            g = G * G / (C.EPS * Om)
            if 4 * EC - g <= 0:
                return None
            h = sum(abs(Fraction(c)) / 2 for _, c in r.cosines if c)
            f = lambda n: 4 * EC * (n - ng) ** 2 - g * n * n  # noqa: E731
            return min(min(f(N + 1), f(-N - 1)) - h * (1 + max(1, 1 / a)),
                       -4 * EC * ng * ng * g / (4 * EC - g) + (1 - C.EPS) * Om * (K + 1) - abs(G) * C._isqrt_up(K + 1) * N / b)
        self.assertGreater(self._count(no_gershgorin_b)[0], 0)
        self.assertGreater(self._count(C._l_out, sign=-1)[1], 0)


@unittest.skipUnless(FLINT, "python-flint absent")
class TestCodeIsTheProof(unittest.TestCase):
    """The lemmas above test _l_out and a B written here; these tests tie the matrices the CODE counts on
    (_diagonals, _off) to that H and that B, at bases so small that every border term matters."""
    CASES = [(0.3, {1: -5.0}, 0.0, 6.0, 0.4, 2, 0), (0.2, {1: -3.0, 2: 0.7}, 0.5, 2.0, 0.6, 3, 3),
             (1.0, {1: 2.0, 3: -1.5}, -0.3, 7.0, -0.5, 3, 3), (0.5, {2: 4.0}, 0.25, 3.0, 0.3, 1, 0)]

    def _matrices(self, case, al, be):
        EC, cos, ng, Om, G, N, K = case
        r = Rotor(EC, cos, n_g=ng)
        up, down = C._diagonals(r, Fraction(Om), Fraction(G), N, K, al, be)
        off = C._off(C._flint(), r, Fraction(G), N, K)
        H, B, out = _box(r, Om, G, N, K, float(al), float(be))
        ins = sorted(set(range(len(H))) - set(out))          # _box orders the sites (k, n) as the code does
        self.assertEqual(len(ins), len(up))
        A = np.zeros((len(up), len(up)))
        for (i, j), v in off.items():
            self.assertLess(j, i)
            self.assertLessEqual(i - j, 2 * N + 1)            # inside the band given to the LDLᵀ count
            A[i, j] = A[j, i] = float(v.mid())
            self.assertLess(float(v.rad()), 1e-12)
        return r, A, up, down, H[np.ix_(ins, ins)], B[np.ix_(ins, ins)]

    def test_matrices_of_the_counts(self):
        for case in self.CASES:                               # K + 1 a perfect square: the rounded √ is exact
            for al, be in ((Fraction(1, 2), Fraction(3)), (Fraction(2), Fraction(1, 3))):
                with self.subTest(case=case, al=al):
                    _, A, up, down, HI, BI = self._matrices(case, al, be)
                    np.testing.assert_allclose(A + np.diag([float(x) for x in up]), HI, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(A + np.diag([float(x) for x in down]), BI, rtol=0, atol=1e-12)
                    self.assertGreater(float(np.abs(HI - BI).max()), 1e-3)   # the border terms are not negligible here

    def test_rounded_square_root_only_lowers(self):
        """K + 1 = 3: the diagonal of the code is that of the proof lowered by β|G|(2 − √3)|n| on the layer k = K."""
        case = (0.2, {1: -3.0}, 0.5, 2.0, 0.6, 3, 2)
        al, be = Fraction(1, 2), Fraction(3)
        _, A, up, down, HI, BI = self._matrices(case, al, be)
        w = 2 * 3 + 1
        for i, x in enumerate(down):
            n, k = i % w - 3, i // w
            exp = BI[i, i] - (float(be) * 0.6 * (2 - math.sqrt(3)) * abs(n) if k == 2 else 0.0)
            self.assertAlmostEqual(float(x), exp, places=12)
        for n in range(0, 300):
            s = C._isqrt_up(n)
            self.assertTrue(s * s >= n and (s == 0 or (s - 1) ** 2 < n), n)

    def test_l_out_is_the_formula_of_the_proof(self):
        """_l_out against the formula of docs/PROOF.md written a second time, in exact rationals, with the minimum over
        |n| ≥ N + 1 taken by brute force; None exactly when a requirement fails. (TestLemmas checks the formula against
        the matrices where a box can see it; this pins every term of the code to it.)"""
        import itertools
        eps = Fraction(1, 8)
        self.assertEqual(C.EPS, eps)
        seen = {"none_gamma": 0, "none_vertex": 0, "a": 0, "b": 0}
        for EC, cos, ng, Om, G, N, K, al, be in itertools.product(
                (0.2, 1.0), ({1: -5.0}, {1: 3.0, 2: -0.7, 5: 0.1}, {}), (0.0, 0.5, -0.3, 7.25), (2.0, 7.0),
                (0.0, 0.05, -0.3, 0.6, 1.3), (1, 3, 8), (0, 2, 3, 7), (Fraction(1, 3), Fraction(2)), (Fraction(1, 5), Fraction(4))):
            r = Rotor(EC, cos, n_g=ng)
            e, g, om, n_g = Fraction(EC), Fraction(G), Fraction(Om), Fraction(ng)
            gamma = g * g / (eps * om)
            got = C._l_out(r, om, g, N, K, al, be)
            if not 4 * e > gamma:
                self.assertIsNone(got)
                seen["none_gamma"] += 1
                continue
            f = lambda n: 4 * e * (n - n_g) ** 2 - gamma * n * n  # noqa: E731
            vertex = 4 * e * n_g / (4 * e - gamma)
            if abs(vertex) > N + 1:
                self.assertIsNone(got)
                seen["none_vertex"] += 1
                continue
            half = sum(abs(Fraction(c)) / 2 for c in cos.values())
            root = next(q for q in range(K + 2) if q * q >= K + 1)
            a = min(f(n) for n in list(range(N + 1, N + 60)) + list(range(-N - 59, -N))) - half * (1 + max(1, 1 / al))
            b = (4 * e * n_g ** 2 - (4 * e * n_g) ** 2 / (4 * e - gamma) + (1 - eps) * om * (K + 1)
                 - abs(g) * root * N / be - 2 * half)
            self.assertEqual(got, min(a, b), (EC, cos, ng, Om, G, N, K, al, be))
            seen["a" if a < b else "b"] += 1
        self.assertTrue(all(v > 20 for v in seen.values()), seen)      # every branch is exercised

    def test_a_basis_too_small_is_enlarged_not_trusted(self):
        """N and K given by hand and far too small: the bound outside must send the code to a larger basis; the
        result has L_out above the last upper end and holds the reference."""
        EC, cos, Om, G = 0.3, {1: -15.0}, 6.0, 0.1
        iv = C.guaranteed_coupled_levels(Rotor(EC, cos), Om, G, k=6, width=1e-6, N=3, K=1)
        self.assertGreater(iv.L_out, float(iv.high[-1]))
        self.assertTrue(iv.N > 3 and iv.K > 1, (iv.N, iv.K))
        R = reference(EC, cos, Om, G, 0.0, 6)
        for j in range(6):
            self.assertTrue(float(iv.low[j]) - 1e-11 <= R[j] <= float(iv.high[j]) + 1e-11, (j, R[j]))

    def test_side_brackets_whatever_the_estimate(self):
        """_side with an exact count of a known spectrum and estimates that are wrong by any amount: the end returned
        is on the right side of λ_j and within the target (with good estimates the search loop is never entered, so
        the real runs do not test it). A count that answers "uncertain" near some points never yields a wrong side."""
        lam = [Fraction(-3), Fraction(-1), Fraction(-1), Fraction(-999, 1000), Fraction(2), Fraction(5, 2)]
        exact = lambda x: sum(v < x for v in lam)  # noqa: E731

        def shy(x):                                           # uncertain close to −1 and to 2
            return -1 if min(abs(x + 1), abs(x - 2)) < Fraction(1, 500) else exact(x)
        for j, v in enumerate(lam):
            for off in (-40, -1, Fraction(-1, 7), 0, Fraction(1, 9), 1, 55):
                for t in (Fraction(1, 3), Fraction(1, 100), Fraction(1, 10 ** 6)):
                    b, a = C._side(exact, j, v + off, t, True), C._side(exact, j, v + off, t, False)
                    self.assertTrue(v < b <= v + t, (j, off, t, b))
                    self.assertTrue(v - t <= a <= v, (j, off, t, a))
                    b, a = C._side(shy, j, v + off, t, True), C._side(shy, j, v + off, t, False)
                    self.assertTrue(b is None or v < b, (j, off, t, b))
                    self.assertTrue(a is None or a <= v, (j, off, t, a))
        self.assertIsNone(C._side(lambda x: -1, 0, Fraction(0), Fraction(1), True))
        self.assertIsNone(C._side(exact, len(lam), Fraction(0), Fraction(1), True))      # no such level: never an end

    def test_wide_at_the_cap_is_said_and_still_holds(self):
        """With the cap on the basis lowered to the first basis (N = 6, K = 2) the truncation is visible: the answer
        is WIDE, not GUARANTEED, its intervals still hold the reference, the labels refuse it; a basis beyond the cap
        is refused before any work; without the lowered cap the same call grows the basis and is GUARANTEED."""
        EC, cos, Om, G = 0.3, {1: -15.0}, 6.0, 0.1
        r = Rotor(EC, cos)
        R = reference(EC, cos, Om, G, 0.0, 2)
        with mock.patch.object(C, "DIM_MAX", 13 * 3):
            iv = C.guaranteed_coupled_levels(r, Om, G, k=2, width=1e-9, N=6, K=2)
            self.assertEqual((iv.state, iv.N, iv.K), ("WIDE", 6, 2))
            self.assertGreater(iv.max_width, 1e-9)
            for j in range(2):
                self.assertTrue(float(iv.low[j]) <= R[j] <= float(iv.high[j]), (j, R[j]))
                self.assertGreater(R[j] - float(iv.low[j]), 1e-9)       # the lower end is the one of H_IK′, not of H_IK
            with self.assertRaises(C.OutOfDomain) as e:
                C.guaranteed_dressed_levels(r, Om, G, [(0, 0)], k=2, width=1e-9, N=6, K=2)
            self.assertIn("WIDE", str(e.exception))
        with self.assertRaises(C.OutOfDomain):
            C.guaranteed_coupled_levels(r, Om, G, k=2, N=3000, K=2, deadline=20)
        iv = C.guaranteed_coupled_levels(r, Om, G, k=2, width=1e-9, N=6, K=2)
        self.assertEqual(iv.state, "GUARANTEED")
        self.assertGreater(iv.N, 6)

    def test_uncertain_count_is_not_a_count(self):
        """G = 0 and no cosine: the matrix is diagonal with exact rational entries, so a point exactly on an
        eigenvalue has a pivot that is exactly 0 at every precision: the answer is −1 (uncertain), never a number."""
        r = Rotor(0.5, {})
        up, _ = C._diagonals(r, Fraction(3), Fraction(0), 2, 1, Fraction(1), Fraction(1))
        count = C._Counter(C._flint(), r, Fraction(0), 2, 1, up, None)
        self.assertEqual([count(Fraction(-1)), count(Fraction(1, 10)), count(Fraction(5, 2)), count(Fraction(100))], [0, 1, 3, 10])
        for x in (0, 2, 3, 5, 8, 11):
            self.assertEqual(count(Fraction(x)), -1, x)

    def test_bound_outside_decides(self):
        """The basis is accepted only if L_out is above the last upper end: with a first L_out that is far too low,
        equal to that upper end, or absent (a requirement failed), the code goes to a larger basis."""
        r = Rotor.transmon(0.3, 15.0)
        iv0 = C.guaranteed_coupled_levels(r, 6.0, 0.1, k=2, width=1e-6)
        real = C._l_out
        for bad in (Fraction(-10 ** 6), iv0.high[-1], None):
            calls = []

            def fake(*a):
                calls.append(a[3:5])
                return bad if len(calls) == 1 else real(*a)
            with mock.patch.object(C, "_l_out", fake):
                iv = C.guaranteed_coupled_levels(r, 6.0, 0.1, k=2, width=1e-6)
            self.assertEqual(len(calls), 2, bad)
            self.assertEqual(calls[0], (iv0.N, iv0.K))
            self.assertTrue(iv.N > iv0.N and iv.state == "GUARANTEED", (bad, iv.N))
            self.assertGreater(iv.L_out, float(iv.high[-1]))

    def test_small_basis_end_to_end(self):
        """The whole chain at a basis where the truncation is visible: with N and K fixed by hand the counts of the
        two matrices bracket the true levels (numpy at a large basis), and the two ends differ (not a float check)."""
        EC, cos, ng, Om, G, N, K = 0.5, {1: -1.0}, 0.3, 3.0, 0.2, 3, 3
        r, fl = Rotor(EC, cos, n_g=ng), C._flint()
        al = be = Fraction(1)
        L = C._l_out(r, Fraction(Om), Fraction(G), N, K, al, be)
        up, down = C._diagonals(r, Fraction(Om), Fraction(G), N, K, al, be)
        cu, cd = C._Counter(fl, r, Fraction(G), N, K, up, None), C._Counter(fl, r, Fraction(G), N, K, down, None)
        R = reference(EC, cos, Om, G, ng, 3)
        t = Fraction(1, 10 ** 6)
        for j in range(3):
            e = Fraction(float(R[j]))
            hi, lo = C._side(cu, j, e, t, True), C._side(cd, j, e, t, False)
            self.assertGreater(L, hi)
            self.assertTrue(float(lo) <= R[j] <= float(hi), (j, float(lo), R[j], float(hi)))
            lam_up = np.linalg.eigvalsh(reference_matrix(EC, cos, Om, G, ng, N, K))[j]
            self.assertTrue(lam_up < float(hi) <= lam_up + 2e-6, (j, lam_up, float(hi)))   # the tight upper end


@unittest.skipUnless(FLINT, "python-flint absent")
class TestLabels(unittest.TestCase):
    def test_labels_proven_and_inside(self):
        r, Om, G = Rotor.transmon(0.3, 15.0, 0.0), 6.0, 0.1
        labels = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
        res = C.guaranteed_dressed_levels(r, Om, G, labels, k=12, width=1e-9)
        R = reference(0.3, {1: -15.0}, Om, G, 0.0, 12)
        for lab in labels:
            d = res[lab]
            self.assertIsInstance(d, C.DressedLevel, lab)
            self.assertGreater(d.overlap_low, 1 / math.sqrt(2))
            self.assertTrue(float(d.low) - 1e-11 <= R[d.index] <= float(d.high) + 1e-11, lab)
        self.assertEqual(res[(0, 0)].index, 0)

    def test_label_bounds_sound_near_resonance(self):
        """Near the resonance Ω ≈ f01, |0,1⟩ and |1,0⟩ hybridise. With two states one component stays ≥ 1/√2, so the
        labels can still be proven; at every Ω tried a proven lower bound must not exceed the TRUE overlap (numpy,
        large basis): the soundness of the bound. (A level mixed over three or more states, refused as "mixed level",
        is in the real-data bench: Willsch EJ4 IBM9 at n_g = ½, label (1, 4), true overlap 0.58; too slow here.)"""
        EC, EJ, G = 0.3, 15.0, 0.1
        r = Rotor.transmon(EC, EJ, 0.0)
        bare = guaranteed_levels(r, 3, 1e-12)
        f01 = float((bare.low[1] + bare.high[1] - bare.low[0] - bare.high[0]) / 2)
        for Om in (f01 - 0.003, f01, f01 + 0.003):
            res = C.guaranteed_dressed_levels(r, Om, G, [(0, 0), (0, 1), (1, 0)], k=12, width=1e-9)
            for lab, d in res.items():
                self.assertIsInstance(d, C.DressedLevel, (Om, lab))
                self.assertLessEqual(d.overlap_low, overlap(EC, EJ, Om, G, lab[1], lab[0]) + 1e-9, (Om, lab))

    def test_mixed_level_is_refused(self):
        """Ω = 5.51: |2,0⟩, |1,1⟩ and |0,2⟩ mix; no eigenvector overlaps |2,0⟩ by 1/√2 (numpy: 0.695). That label is
        refused as a mixed level; the others are proven, below their true overlaps."""
        EC, EJ, Om, G = 0.3, 15.0, 5.51, 0.1
        labels = [(0, 0), (1, 1), (0, 2), (2, 0)]
        true = {lab: overlap(EC, EJ, Om, G, lab[1], lab[0]) for lab in labels}
        self.assertLess(true[(2, 0)], 0.70)
        res = C.guaranteed_dressed_levels(Rotor.transmon(EC, EJ, 0.0), Om, G, labels, k=12)
        self.assertIsInstance(res[(2, 0)], C.Refusal)
        self.assertIn("mixed level", res[(2, 0)].reason)
        for lab in labels[:3]:
            self.assertIsInstance(res[lab], C.DressedLevel, lab)
            self.assertTrue(1 / math.sqrt(2) < res[lab].overlap_low <= true[lab] + 1e-9, lab)

    def test_residual_is_that_of_the_full_operator(self):
        """‖(H − λ)ψ‖/‖ψ‖ for a ψ on a few sites against numpy on a box that holds every site Hψ reaches: the terms
        that leave the support of ψ (charge ± m, photon ± 1) are all there."""
        EC, cos, ng, Om, G, lam = 0.4, {1: -3.0, 3: 0.8}, 0.3, 2.5, 0.7, Fraction(13, 10)
        r = Rotor(EC, cos, n_g=ng)
        psi = {(-2, 0): Fraction(3, 7), (2, 0): Fraction(-1, 3), (1, 1): Fraction(5, 4), (0, 1): Fraction(2), (-1, 2): Fraction(1, 9)}
        got = C._joint_residual_norm(C._flint(), r, Fraction(Om), Fraction(G), psi, lam)
        N, K = 6, 4
        v = np.zeros((2 * N + 1) * (K + 1))
        for (n, k), x in psi.items():
            v[k * (2 * N + 1) + n + N] = float(x)
        exp = np.linalg.norm(reference_matrix(EC, cos, Om, G, ng, N, K) @ v - float(lam) * v) / np.linalg.norm(v)
        self.assertAlmostEqual(float(got.mid()), float(exp), places=12)
        self.assertLess(float(got.rad()), 1e-12)
        inner = [abs(n) <= 2 and k <= 2 for k in range(K + 1) for n in range(-N, N + 1)]
        Hi = reference_matrix(EC, cos, Om, G, ng, N, K)[np.ix_(inner, inner)]
        self.assertGreater(float(exp) - np.linalg.norm(Hi @ v[inner] - float(lam) * v[inner]) / np.linalg.norm(v), 0.05)

    def test_bounds_hold_with_perturbed_float_vectors(self):
        """The float vectors enter only through the exact residuals: mixed with 1e-3 of a neighbour (the joint ones,
        then the bare ones, both signs) the proven bound gets wider and never exceeds the true overlap; a vector mixed
        with a far level is refused (residual over gap), never trusted."""
        from rigorous_levels import matrix_elements as ME
        EC, EJ, G, Om, ng = 0.3, 15.0, 0.1, 5.6856, 0.25
        r = Rotor.transmon(EC, EJ, ng)
        labels = [(0, 1), (1, 0)]
        true = {lab: overlap(EC, EJ, Om, G, lab[1], lab[0], ng=ng) for lab in labels}
        clean = C.guaranteed_dressed_levels(r, Om, G, labels, k=8)
        lam = {d.index: float(d.low + d.high) / 2 for d in clean.values()}
        self.assertEqual(sorted(lam), [1, 2])
        ground = float(C.guaranteed_coupled_levels(r, Om, G, k=1).low[0])
        joint, bare = C._joint_vector, ME._vectors

        def mix_joint(delta, partner):
            def f(r_, Om_, G_, N, K, x, chk):
                v = joint(r_, Om_, G_, N, K, x, chk)
                for i in lam:
                    if abs(x - lam[i]) < 1e-6:
                        o = joint(r_, Om_, G_, N, K, partner(i), chk)
                        return {key: v.get(key, 0) + delta * o.get(key, 0) for key in set(v) | set(o)}
                return v
            return f

        def mix_bare(delta, other):
            def f(r_, N, k):
                vs = bare(r_, N, k)
                vs[1] = {n: vs[1].get(n, 0) + delta * vs[other].get(n, 0) for n in set(vs[1]) | set(vs[other])}
                return vs
            return f
        runs = [(C, "_joint_vector", mix_joint(d, lambda i: lam[3 - i])) for d in (Fraction(1, 1000), Fraction(-1, 1000))]
        runs += [(ME, "_vectors", mix_bare(d, o)) for d in (Fraction(1, 1000), Fraction(-1, 1000)) for o in (0, 2)]
        wider = 0
        for obj, name, fake in runs:
            with mock.patch.object(obj, name, fake):
                res = C.guaranteed_dressed_levels(r, Om, G, labels, k=8)
            for lab, d in res.items():
                self.assertIsInstance(d, C.DressedLevel, (name, lab))
                self.assertLessEqual(d.overlap_low, true[lab] + 1e-9, (name, lab))
                wider += d.overlap_low < clean[lab].overlap_low - 4e-4
                if obj is ME and lab[1] == 1:   # the bare vector 1 off by 1e-3 costs at least 0.9e-3 (residual over gap)
                    self.assertLess(d.overlap_low, clean[lab].overlap_low - 9e-4, (name, lab))
        self.assertGreaterEqual(wider, 6)
        for obj, name, fake in ((C, "_joint_vector", lambda *a: {key: x / 3 for key, x in joint(*a).items()}),
                                (ME, "_vectors", lambda *a: [{n: 5 * x for n, x in v.items()} for v in bare(*a)])):
            with mock.patch.object(obj, name, fake):                  # the length of a float vector changes nothing
                res = C.guaranteed_dressed_levels(r, Om, G, labels, k=8)
            for lab in labels:
                self.assertAlmostEqual(res[lab].overlap_low, clean[lab].overlap_low, places=9)
        with mock.patch.object(C, "_joint_vector", mix_joint(Fraction(1), lambda i: ground)):
            res = C.guaranteed_dressed_levels(r, Om, G, labels, k=8)
        for lab in labels:
            self.assertIsInstance(res[lab], C.Refusal, lab)
            self.assertIn("residual over gap", res[lab].reason)

    def test_degenerate_bare_levels_give_no_label(self):
        """E_J = 0 at n_g = ½: the charge states 0 and 1 are degenerate, no bare eigenvector is defined."""
        with self.assertRaises(C.OutOfDomain) as e:
            C.guaranteed_dressed_levels(Rotor.transmon(0.3, 0.0, 0.5), 6.0, 0.1, [(0, 0)], k=4)
        self.assertIn("bare level", str(e.exception))

    def test_refusal_when_not_separated(self):
        """At resonance the two dressed levels are split by about 2G|⟨0|n|1⟩| ≈ 0.2 GHz: with intervals wider than
        that they are not separated, both labels are refused with the reason, and (0, 0) is still proven."""
        r = Rotor.transmon(0.3, 15.0, 0.0)
        bare = guaranteed_levels(r, 3, 1e-12)
        f01 = float((bare.low[1] + bare.high[1] - bare.low[0] - bare.high[0]) / 2)
        res = C.guaranteed_dressed_levels(r, f01, 0.1, [(0, 0), (0, 1), (1, 0)], k=12, width=2.0)
        self.assertIsInstance(res[(0, 0)], C.DressedLevel)
        for lab in ((0, 1), (1, 0)):
            self.assertIsInstance(res[lab], C.Refusal, lab)
            self.assertIn("not separated", res[lab].reason)


@unittest.skipUnless(FLINT, "python-flint absent")
class TestInputs(unittest.TestCase):
    def test_closed_inputs(self):
        r = Rotor.transmon(0.3, 15.0)
        for args, kw in (((r, 0.0, 0.1), {}), ((r, -1.0, 0.1), {}), ((r, 5, 0.1), {}), ((r, 5.0, float("nan")), {}),
                         ((r, 5.0, 0.1), {"k": 0}), ((r, 5.0, 0.1), {"k": 65}), ((r, 5.0, 0.1), {"k": True}),
                         ((r, 5.0, 0.1), {"width": 0}), ((Rotor(0.3, {1: -15.0}, {1: 0.2}), 5.0, 0.1), {}),
                         (("rotor", 5.0, 0.1), {}),
                         ((Rotor.transmon(1.7e308, 1.7e308), 1.7e308, 1e150), {}), ((r, 1.7e308, 0.1), {}),
                         ((r, 5.0, 0.1), {"N": -1}), ((r, 5.0, 0.1), {"N": 2.5}), ((r, 5.0, 0.1), {"N": "3"}),
                         ((r, 5.0, 0.1), {"N": True}), ((Rotor.transmon(0.3, 15.0, 3.4), 5.0, 0.1), {"N": 3}),
                         ((r, 5.0, 0.1), {"K": -1}), ((r, 5.0, 0.1), {"K": 1.5}), ((r, 5.0, 0.1), {"K": True}),
                         ((r, 5.0, 0.1), {"deadline": float("nan")}), ((r, 5.0, 0.1), {"deadline": "x"}),
                         ((r, 5.0, 0.1), {"deadline": -1}), ((r, 5.0, 0.1), {"deadline": True})):
            with self.subTest(args=args, kw=kw):
                with self.assertRaises(C.OutOfDomain):
                    C.guaranteed_coupled_levels(*args, **kw)
        for bad in ([], [(0,)], [(0, -1)], [(True, 0)], [("0", 1)], None, 5, [(0, 19)]):
            with self.subTest(labels=bad):
                with self.assertRaises(C.OutOfDomain):
                    C.guaranteed_dressed_levels(r, 5.0, 0.1, bad)
        with self.assertRaises(C.OutOfDomain):                        # overflow of an estimate: a refusal, not a crash
            C.guaranteed_dressed_levels(r, 1.7e308, 0.1, [(0, 0)])
        for kw in ({"k": 0}, {"k": 1}, {"k": True}, {"k": 65}, {"N": -1}, {"K": 1.5}, {"deadline": float("nan")}):
            with self.subTest(kw=kw):
                with self.assertRaises(C.OutOfDomain):
                    C.guaranteed_dressed_levels(r, 5.0, 0.1, [(0, 0)], **kw)

    def test_domain_refused_with_its_reason(self):
        """4E_C ≤ 8G²/Ω: refused at once with the reason. For G²/Ω > 4E_C the operator is not even bounded below
        (the lowest eigenvalue of the truncations goes down without limit), so no interval exists."""
        r = Rotor.transmon(0.3, 15.0)
        for G in (0.95, -0.95, 3.0, 1e300):
            with self.assertRaises(C.OutOfDomain) as e:
                C.guaranteed_coupled_levels(r, 6.0, G, k=2)
            self.assertIn("4E_C >", str(e.exception))
        res = C.guaranteed_dressed_levels(r, 6.0, 0.1, [(0, 0)], k=4)   # in the domain: no refusal
        self.assertIsInstance(res[(0, 0)], C.DressedLevel)
        low = [reference(0.3, {1: -15.0}, 6.0, 3.0, 0.0, 1, N, K)[0] for N, K in ((8, 8), (14, 20), (20, 40))]
        self.assertTrue(low[0] > low[1] + 5 > low[2] + 10, low)

    def test_overlap_low_is_below_the_proven_bound_at_any_flint_precision(self):
        """overlap_low is a lower bound: with flint's precision raised by the caller, float() of the lower end went to
        the nearest double, above the bound about half of the times (positive control below)."""
        import random

        import flint

        def exact(a):
            m, e = a.mid().man_exp()
            return Fraction(int(m)) * Fraction(2) ** int(e)
        old = flint.ctx.prec
        try:
            for prec, expect_above in ((53, False), (64, True), (128, True)):
                flint.ctx.prec = prec
                rnd = random.Random(1)
                above = 0
                for _ in range(200):
                    x = flint.arb(rnd.random()).sqrt() - flint.arb(rnd.random()) * flint.arb("1e-3")
                    lo = exact(x.lower())
                    above += Fraction(float(x.lower())) > lo
                    got = C._float_below(flint, x)
                    self.assertLessEqual(Fraction(got), lo, (prec, x))
                    self.assertGreaterEqual(Fraction(math.nextafter(got, math.inf)), lo, (prec, x))   # and the nearest below
                self.assertEqual(above > 50, expect_above, (prec, above))
        finally:
            flint.ctx.prec = old
        with mock.patch.object(C, "_float_below", return_value=0.75) as below:        # and the dressed level uses it
            d = C.guaranteed_dressed_levels(Rotor.transmon(0.3, 15.0), 6.0, 0.1, [(0, 0)], 1e-9)
        self.assertEqual((d[(0, 0)].overlap_low, below.call_count), (0.75, 1))

    def test_tiny_weights_do_not_crash(self):
        """A cosine or a coupling so small that the Young weight underflows to 0: weight 1 (any weight > 0 is valid)."""
        self.assertEqual(C._share(Fraction(1, 10 ** 400)), 1)
        self.assertEqual(C._share(Fraction(10 ** 400)), 1)
        self.assertEqual(C._share(Fraction(1, 4)), Fraction(1, 4))
        for rot, Om, G in ((Rotor(0.3, {1: 5e-324}), 6.0, 0.1), (Rotor.transmon(0.3, 15.0), 1e12, 5e-324)):
            iv = C.guaranteed_coupled_levels(rot, Om, G, k=2, width=1e-6)
            self.assertEqual(iv.state, "GUARANTEED")

    def test_photons_beyond_the_basis_are_refused_with_that_reason(self):
        res = C.guaranteed_dressed_levels(Rotor.transmon(0.3, 15.0), 6.0, 0.1, [(0, 0), (99, 0)], k=4)
        self.assertIsInstance(res[(0, 0)], C.DressedLevel)
        self.assertIsInstance(res[(99, 0)], C.Refusal)
        self.assertIn("beyond the basis", res[(99, 0)].reason)


@unittest.skipUnless(FLINT, "python-flint absent")
class TestDeterminism(unittest.TestCase):
    """README, "Determinism": the ends depend only on the inputs, this code and python-flint. The strings are fixed
    here (python-flint 0.9.0; measured 2026-12-06 on Python 3.11–3.14, Linux x86-64) and computed with every
    numpy/scipy eigen-solver forbidden, as tests/test_determinism.py does for the modules of reproduce.determinism_parts()."""
    EXPECTED = "0e83b7945b79"

    def test_fixed_strings_without_lapack(self):
        import hashlib
        from unittest import mock

        def forbidden(*a, **k):
            raise AssertionError("a BLAS/LAPACK eigen-solver was called in a guaranteed path")
        patches = [mock.patch.object(np.linalg, n, forbidden) for n in ("eigvalsh", "eigh", "eig", "eigvals")]
        if importlib.util.find_spec("scipy") is not None:
            import scipy.linalg as sl
            patches += [mock.patch.object(sl, n, forbidden) for n in ("eigh", "eigvalsh", "eig_banded",
                                                                      "eigvalsh_tridiagonal", "eigh_tridiagonal", "eig")]
        for p in patches:
            p.start()
        try:
            with self.assertRaises(AssertionError):                       # negative control: the patch is live
                np.linalg.eigvalsh(np.eye(2))
            r = Rotor(0.3, {1: -15.0, 2: 0.9}, n_g=0.25)
            iv = C.guaranteed_coupled_levels(r, 6.0, 0.1, k=4)
            d = C.guaranteed_dressed_levels(r, 6.0, 0.1, [(0, 0), (0, 1), (1, 0)], k=8)
        finally:
            for p in patches:
                p.stop()
        strings = [x for pair in iv.strings for x in pair] + [f"{lab} {v.index} {v.low} {v.high}" for lab, v in d.items()]
        self.assertEqual(len(strings), 11)
        import flint
        if getattr(flint, "__version__", "?") != "0.9.0":
            self.skipTest("strings fixed for python-flint 0.9.0")
        self.assertEqual(hashlib.sha256("\n".join(strings).encode()).hexdigest()[:12], self.EXPECTED, strings)


if __name__ == "__main__":
    unittest.main()
