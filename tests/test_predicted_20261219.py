# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""Speed of 2026-12-19 (prototype): _round_dyadic computed from the bit lengths gives the dyadic of 0.5.2 (generative,
against the 0.5.2 code kept here), and guaranteed_levels(method="predicted") gives the ends of the default bisection,
falls back to it when the float walk is wrong, and refuses a method outside the closed list."""
import importlib.util
import math
import random
import unittest
import unittest.mock
from fractions import Fraction

from rigorous_levels import Rotor
from rigorous_levels import guaranteed_intervals as IG

FLINT = importlib.util.find_spec("flint") is not None


def round_dyadic_052(m, a, b):
    """_round_dyadic of 0.5.2, unchanged."""
    larg = b - a
    e = 0
    while Fraction(1, 2 ** e) > larg / 8:
        e += 1
    q = Fraction(math.floor(m * 2 ** e), 2 ** e)
    return q if a < q < b else m


class TestRoundDyadic(unittest.TestCase):
    def test_same_as_052(self):
        rng = random.Random(20261219)
        for _ in range(4000):
            scale = Fraction(rng.randrange(1, 10 ** rng.randrange(1, 30)), 10 ** rng.randrange(0, 40))
            a = Fraction(rng.randrange(-10 ** 12, 10 ** 12), rng.randrange(1, 10 ** 9)) * scale
            w = Fraction(rng.randrange(1, 10 ** rng.randrange(1, 20)), 2 ** rng.randrange(0, 200)) * scale
            b = a + w
            m = a + w * Fraction(rng.randrange(0, 1001), 1000)
            self.assertEqual(IG._round_dyadic(m, a, b), round_dyadic_052(m, a, b), (m, a, b))
        for a, b in ((Fraction(0), Fraction(8)), (Fraction(0), Fraction(1, 2 ** 300)), (Fraction(-3), Fraction(5)),
                     (Fraction(1, 3), Fraction(2, 3)), (Fraction(7), Fraction(7) + Fraction(1, 2 ** 60))):
            for m in (a, b, (a + b) / 2, a + (b - a) * 3 / 8, a + (b - a) / 3, a + (b - a) / 100):   # /100: q = a
                self.assertEqual(IG._round_dyadic(m, a, b), round_dyadic_052(m, a, b))
        for a, b in ((Fraction(1), Fraction(1)), (Fraction(2), Fraction(1))):    # 0.5.2 never returned here
            with self.assertRaises(ValueError):
                IG._round_dyadic(a, a, b)


@unittest.skipUnless(FLINT, "python-flint absent")
class TestPredicted(unittest.TestCase):
    CASES = [(0.3, {1: -15.0}, 0.25), (0.2, {1: -10.0}, 0.3), (1.0, {2: -40.0}, 0.0), (1.0, {1: -2e4}, 0.5),
             (0.05, {1: -0.01}, 0.75), (1.0, {1: -3.0, 2: 0.5, 5: -0.1}, 0.4), (2.0, {3: 7.0}, 0.0),
             (0.5, {1: -1e3}, 0.5)]

    def test_same_ends_as_bisect(self):
        for ec, h, ng in self.CASES:
            r = Rotor(ec, h, n_g=ng)
            a = IG.guaranteed_levels(r, 6)
            b = IG.guaranteed_levels(r, 6, method="predicted")
            self.assertEqual((a.strings, a.N, a.state), (b.strings, b.N, b.state), (ec, h, ng))
            self.assertLessEqual(b.prec, a.prec)

    def test_fallback_when_the_walk_is_wrong(self):
        """Estimates moved by 1e-3 (far beyond delta0): every walk fails its proof and the bisection decides; moved by
        a tiny amount inside the first bracket: the final cell can differ from the walk and is still proven."""
        r = Rotor.transmon(0.3, 15.0, n_g=0.25)
        truth = IG.guaranteed_levels(r, 6)
        real = IG._float_estimates
        calls = {"walks": 0, "proven": 0}
        real_cell = IG._predicted_cell

        def counted(*a, **k):
            calls["walks"] += 1
            got = real_cell(*a, **k)
            calls["proven"] += got is not None
            return got
        for shift in (1e-3, 3e-12, -3e-12):
            calls.update(walks=0, proven=0)
            with unittest.mock.patch.object(IG, "_float_estimates", lambda d, b, k: real(d, b, k) + shift), \
                    unittest.mock.patch.object(IG, "_predicted_cell", counted):
                got = IG.guaranteed_levels(r, 6, method="predicted")
                ref = IG.guaranteed_levels(r, 6)
            self.assertEqual(got.state, "GUARANTEED")
            for j in range(6):
                self.assertTrue(got.low[j] <= truth.high[j] and truth.low[j] <= got.high[j], (shift, j))
            self.assertGreater(calls["walks"], 0)
            if shift == 1e-3:
                self.assertEqual(calls["proven"], 0)
                self.assertEqual(got.strings, ref.strings)

    def test_only_predicted_walks_and_its_cell_is_kept(self):
        """The default never walks; "predicted" walks, and the cell it proves is the one kept (a cell widened by 1e-15
        at the bottom, still holding the level, shows in the result)."""
        r = Rotor.transmon(0.3, 15.0, n_g=0.25)
        real_cell = IG._predicted_cell
        walks = []
        with unittest.mock.patch.object(IG, "_predicted_cell", lambda *a, **k: walks.append(1) or real_cell(*a, **k)):
            ref = IG.guaranteed_levels(r, 6)
            self.assertEqual(walks, [])
            IG.guaranteed_levels(r, 6, method="predicted")
            self.assertGreater(len(walks), 0)

        def widened(*a, **k):
            got = real_cell(*a, **k)
            return None if got is None else (got[0] - Fraction(1, 10 ** 15), got[1])
        with unittest.mock.patch.object(IG, "_predicted_cell", widened):
            got = IG.guaranteed_levels(r, 6, method="predicted")
        self.assertTrue(any(got.low[j] < ref.low[j] for j in range(6)), (got.low, ref.low))
        self.assertTrue(all(got.low[j] <= ref.low[j] and got.high[j] == ref.high[j] for j in range(6)))

    def test_closed_list_of_methods(self):
        r = Rotor.transmon(0.3, 15.0)
        for bad in ("fast", "Bisect", "", None, 1, ["bisect"], b"bisect"):
            with self.assertRaises(IG.OutOfDomain):
                IG.guaranteed_levels(r, 2, method=bad)

    def test_predicted_cell_refuses_an_unproven_walk(self):
        """A count that contradicts the walk at either end gives None, never a cell."""
        g, d0, t = Fraction(1), Fraction(1, 1000), Fraction(1, 10 ** 9)
        for answers in ((1, 1), (0, 0), (-1, 1), (0, -1)):
            it = iter(answers)
            self.assertIsNone(IG._predicted_cell(g, 0, d0, t, lambda x: next(it)))
        seq = iter([0, 1, 1, 1])                       # first bracket fine, final low end counts 1 > j = 0
        self.assertIsNone(IG._predicted_cell(g, 0, d0, t, lambda x: next(seq)))
        seq = iter([0, 1, 0, 0])                       # final high end counts 0 < j + 1
        self.assertIsNone(IG._predicted_cell(g, 0, d0, t, lambda x: next(seq)))
        seq = iter([0, 1, 0, 1])
        a, b = IG._predicted_cell(g, 0, d0, t, lambda x: next(seq))
        self.assertTrue(a <= g < b and b - a <= t)


class TestPredictedCellStopsLikeTheBisection(unittest.TestCase):
    """NEMESIS 2026-12-19: the walk stops when the cell is exactly as wide as the target, as the bisection does
    (`b - a > target`); one halving more would give other ends than the default (mutant `>=` was alive)."""

    def test_width_equal_to_the_target(self):
        conta = lambda x: 1 if x > Fraction(3, 5) else 0         # noqa: E731  one eigenvalue, at 0.6
        cell = IG._predicted_cell(Fraction(1, 2), 0, Fraction(1, 2), Fraction(1, 4), conta)
        self.assertEqual(cell, (Fraction(1, 2), Fraction(3, 4)))


if __name__ == "__main__":
    unittest.main()
