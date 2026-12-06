# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""Tests of rigorous_levels/coupled_resonator.py: the joint levels inside a numpy reference at a much larger basis,
G = 0 equal to the bare rotor plus kΩ (exact control), the two lemmas of the lower bound checked on boxes with three
mutants that must break them (positive control of this test), proven labels and a refused mixed level, closed inputs."""
import importlib.util
import math
import unittest
from fractions import Fraction

import numpy as np

FLINT = importlib.util.find_spec("flint") is not None
if FLINT:
    from rigorous_levels import Rotor  # noqa: E402
    from rigorous_levels import coupled_resonator as C  # noqa: E402
    from rigorous_levels.guaranteed_intervals import guaranteed_levels  # noqa: E402


def reference(EC, cos, Om, G, ng, k, N=30, K=30):
    """The k lowest eigenvalues of H on |n| ≤ N, photons ≤ K (dense numpy): far beyond the bases used here."""
    n = np.arange(-N, N + 1)
    w = 2 * N + 1
    Ht = np.diag(4 * EC * (n - ng) ** 2)
    for m, c in cos.items():
        Ht += c / 2 * (np.eye(w, k=m) + np.eye(w, k=-m))
    a = np.diag(np.sqrt(np.arange(1, K + 1)), 1)
    H = np.kron(np.eye(K + 1), Ht) + np.kron(Om * np.diag(np.arange(K + 1)), np.eye(w)) + G * np.kron(a + a.T, np.diag(n))
    return np.linalg.eigvalsh(H)[:k]


def overlap(EC, EJ, Om, G, j, k, N=30, K=20):
    """max_v |⟨b_j ⊗ k, v⟩| over the eigenvectors v of H (dense numpy, large basis), b_j the bare eigenvector."""
    n = np.arange(-N, N + 1)
    w = 2 * N + 1
    Ht = np.diag(4 * EC * n.astype(float) ** 2) - EJ / 2 * (np.eye(w, k=1) + np.eye(w, k=-1))
    _, bv = np.linalg.eigh(Ht)
    a = np.diag(np.sqrt(np.arange(1, K + 1)), 1)
    H = np.kron(np.eye(K + 1), Ht) + np.kron(Om * np.diag(np.arange(K + 1)), np.eye(w)) + G * np.kron(a + a.T, np.diag(n))
    _, V = np.linalg.eigh(H)
    e = np.zeros(K + 1)
    e[k] = 1.0
    return float(np.max(np.abs(np.kron(e, bv[:, j]) @ V)))


@unittest.skipUnless(FLINT, "python-flint absent")
class TestLevels(unittest.TestCase):
    CASES = [  # (E_C, cosines, Ω, G, n_g): a KIT-like transmon (Willsch et al.), a harmonic, an offset charge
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
                         (("rotor", 5.0, 0.1), {})):
            with self.subTest(args=args, kw=kw):
                with self.assertRaises(C.OutOfDomain):
                    C.guaranteed_coupled_levels(*args, **kw)
        for bad in ([], [(0,)], [(0, -1)], [(True, 0)], [("0", 1)]):
            with self.subTest(labels=bad):
                with self.assertRaises(C.OutOfDomain):
                    C.guaranteed_dressed_levels(r, 5.0, 0.1, bad)


if __name__ == "__main__":
    unittest.main()
