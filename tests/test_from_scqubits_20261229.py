# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""tests/test_from_scqubits_20261229.py — guaranteed_from_scqubits on TunableTransmon and on a two-body HilbertSpace:
the H written by hand gives the same intervals, a truncation that is too small is OUTSIDE, every interaction that is
not one of the closed list is refused."""
import math
import random
import unittest
import warnings
from fractions import Fraction

import numpy as np

try:
    import scqubits as sq
    sq.settings.PROGRESSBAR_DISABLED = True
except ImportError:
    sq = None
try:
    import flint
except ImportError:
    flint = None

from rigorous_levels import (GUARANTEED, InputRejected, OutOfDomain, Rotor, assert_inside, guaranteed_coupled_levels,
                             guaranteed_from_scqubits, guaranteed_levels, guaranteed_two_rotor_levels)

GOOD = ("INSIDE", "INSIDE_TOLERANCE")


def meet(a, b):
    return all(max(x, y) <= min(z, t) for x, y, z, t in zip(a.low, b.low, a.high, b.high))


def transmon(ej=15.0, ec=0.3, ng=0.0, ncut=30, dim=12):
    return sq.Transmon(EJ=ej, EC=ec, ng=ng, ncut=ncut, truncated_dim=dim)


def pair(q1, q2, **kw):
    hs = sq.HilbertSpace([q1, q2])
    if kw:
        hs.add_interaction(**kw)
    return hs


@unittest.skipIf(sq is None or flint is None, "scqubits or python-flint missing")
class TestFromScqubits(unittest.TestCase):

    def setUp(self):
        catch = warnings.catch_warnings()
        catch.__enter__()
        self.addCleanup(catch.__exit__, None, None, None)
        warnings.simplefilter("ignore")

    def test_tunable_transmon(self):
        """200 seeded cases: the intervals meet those of the Rotor written by hand with E_J from 40-digit arithmetic."""
        import mpmath
        rng = random.Random(20261229)
        for _ in range(200):
            ejm, d, ec = rng.uniform(1, 60), rng.uniform(-1, 1), rng.uniform(0.1, 1)
            flux, ng = rng.choice((0.0, 0.5, -0.5, 1.5, rng.uniform(-2, 2))), rng.uniform(0, 1)
            c = guaranteed_from_scqubits(sq.TunableTransmon(EJmax=ejm, EC=ec, d=d, flux=flux, ng=ng, ncut=30), 4)
            with mpmath.workdps(40):
                ej = float(ejm * mpmath.sqrt(mpmath.cospi(flux) ** 2 + mpmath.mpf(d) ** 2 * mpmath.sinpi(flux) ** 2))
            hand = guaranteed_levels(Rotor.transmon(ec, ej, ng), 4, method="predicted")
            self.assertEqual((c.kind, c.intervals.state), ("TunableTransmon", GUARANTEED))
            self.assertIn(c.verdict.overall, GOOD)
            slack = Fraction(math.ulp(ej))                      # hand's E_J is the exact one, rounded
            self.assertTrue(all(a - slack <= y and x <= b + slack for a, b, x, y in
                                zip(c.intervals.low, c.intervals.high, hand.low, hand.high)))

    def test_tunable_symmetric_at_half_flux(self):
        """d = 0 at Φ₀/2: E_J is exactly 0 and the levels are 4E_C n²; scqubits' E_J is the float residue 1e-16·EJmax."""
        q = sq.TunableTransmon(EJmax=40.0, EC=0.25, d=0.0, flux=0.5, ng=0.0, ncut=30)
        self.assertGreater(q.EJ, 0)
        c = guaranteed_from_scqubits(q, 5)
        for lo, e, hi in zip(c.intervals.low, (0, 1, 1, 4, 4), c.intervals.high):
            self.assertTrue(lo <= e <= hi)
        self.assertIn(c.verdict.overall, GOOD)

    def test_delta_covers_the_exact_junction_energy(self):
        import mpmath
        from rigorous_levels import scqubits_adapter as A
        rng = random.Random(4)
        for _ in range(200):
            q = sq.TunableTransmon(EJmax=rng.uniform(1, 60), EC=0.3, d=rng.uniform(-1, 1), flux=rng.uniform(-2, 2), ng=0.0, ncut=5)
            r, delta = A._tunable_rotor(q)
            with mpmath.workdps(80):
                x = mpmath.mpf(q.flux)
                exact = q.EJmax * mpmath.sqrt(mpmath.cospi(x) ** 2 + mpmath.mpf(q.d) ** 2 * mpmath.sinpi(x) ** 2)
                off = abs(exact - mpmath.mpf(r.potential_energy))
                self.assertLessEqual(off, mpmath.mpf(delta.numerator) / delta.denominator)
            self.assertLess(delta, Fraction(1, 10 ** 12))

    def test_widening(self):
        from unittest import mock
        from rigorous_levels import scqubits_adapter as A
        iv = guaranteed_levels(Rotor.transmon(0.3, 15.0), 3)
        w = A._widened(iv, Fraction(1, 4), 1e-10)
        self.assertEqual((w.low[1], w.high[1], w.state), (iv.low[1] - Fraction(1, 4), iv.high[1] + Fraction(1, 4), "WIDE"))
        self.assertTrue(Fraction(w.strings[1][0]) <= w.low[1] and Fraction(w.strings[1][1]) >= w.high[1])
        self.assertAlmostEqual(w.max_width, 0.5)
        self.assertEqual(A._widened(iv, Fraction(1, 4), 1.0).state, GUARANTEED)
        real = A._tunable_rotor
        with mock.patch.object(A, "_tunable_rotor", lambda q: (real(q)[0], Fraction(1, 8))):      # one δ per transmon
            t = [sq.TunableTransmon(EJmax=20.0, EC=0.3, d=0.2, flux=x, ng=0.0, ncut=30, truncated_dim=8) for x in (0.1, 0.2)]
            c = guaranteed_from_scqubits(pair(*t), 3, 1e-9)
        self.assertGreaterEqual(min(h - l for l, h in zip(c.intervals.low, c.intervals.high)), Fraction(1, 2))

    def test_tunable_truncated_and_altered(self):
        bad = guaranteed_from_scqubits(sq.TunableTransmon(EJmax=2e4, EC=1.0, d=0.1, flux=0.1, ng=0.0, ncut=30), 4)
        self.assertEqual(bad.verdict.overall, "OUTSIDE")

        class TunableTransmon(sq.TunableTransmon):                 # the same name, another E_J(flux)
            EJ = property(lambda self: self.EJmax * abs(np.cos(np.pi * self.flux)))
        q = TunableTransmon(EJmax=20.0, EC=0.3, d=0.4, flux=0.3, ng=0.0, ncut=30)
        with self.assertRaisesRegex(InputRejected, "is not EJmax"):
            guaranteed_from_scqubits(q, 3)

    def test_values_altered_by_hand_are_refused_not_crashes(self):
        """The object is read when it is given: a value set by hand after its creation is used, or refused."""
        q = transmon()
        q.EJ, q.EC, q.ng = 22.0, 0.21, -0.37
        hand = guaranteed_levels(Rotor.transmon(0.21, 22.0, -0.37), 4)
        self.assertTrue(meet(guaranteed_from_scqubits(q, 4).intervals, hand))
        for name, value in (("EJ", "15.0"), ("EJ", None), ("EJ", [15.0]), ("EJ", float("nan")), ("EC", -0.3), ("ng", float("inf")),
                            ("ncut", 30.7), ("ncut", True)):
            q = transmon()
            setattr(q, name, value)
            with self.assertRaises(InputRejected, msg=(name, value)):
                guaranteed_from_scqubits(q, 4)
        t = sq.TunableTransmon(EJmax=20.0, EC=0.3, d=0.1, flux=0.2, ng=0.0, ncut=30)
        t.d = 1e200                                   # scqubits' own EJ raises OverflowError
        with self.assertRaises(InputRejected):
            guaranteed_from_scqubits(t, 4)

    def test_transmon_and_oscillator(self):
        q, o = transmon(20.0, 0.25, dim=16), sq.Oscillator(E_osc=6.0, truncated_dim=14)
        hand = guaranteed_coupled_levels(Rotor.transmon(0.25, 20.0), 6.0, 0.12, 5, 1e-9)
        x = o.creation_operator() + o.annihilation_operator()
        forms = [(q, o, dict(g=0.12, op1=q.n_operator, op2=o.creation_operator, add_hc=True)),
                 (o, q, dict(g=0.12, op1=o.annihilation_operator, op2=q.n_operator, add_hc=True)),
                 (q, o, dict(g=0.12, op1=(q.n_operator(), q), op2=(x, o))),
                 (o, q, dict(g=0.06, op1=(x, o), op2=q.n_operator, add_hc=True))]
        for a, b, kw in forms:
            c = guaranteed_from_scqubits(pair(a, b, **kw), 5, 1e-9)
            self.assertEqual((c.intervals.low, c.intervals.high), (hand.low, hand.high))
            self.assertIn(c.verdict.overall, GOOD, c.verdict)
            self.assertEqual(c.kind, f"HilbertSpace[{type(a).__name__}, {type(b).__name__}]")
        few = sq.Oscillator(E_osc=6.0, truncated_dim=3)
        c = guaranteed_from_scqubits(pair(q, few, g=0.12, op1=q.n_operator, op2=few.creation_operator, add_hc=True), 5, 1e-9)
        self.assertEqual(c.verdict.overall, "OUTSIDE")

    def test_two_transmons(self):
        a, b = transmon(), transmon(13.0, 0.28)
        hand = guaranteed_two_rotor_levels(Rotor.transmon(0.3, 15.0), Rotor.transmon(0.28, 13.0), 0.02, 6, 1e-9)
        for kw in (dict(g=0.02, op1=a.n_operator, op2=b.n_operator), dict(g=0.01, op1=b.n_operator, op2=a.n_operator, add_hc=True)):
            c = guaranteed_from_scqubits(pair(a, b, **kw), 6, 1e-9)
            self.assertTrue(meet(c.intervals, hand))
            self.assertIn(c.verdict.overall, GOOD, c.verdict)
            assert_inside(c.levels, c.intervals, c.tolerance)
        a3, b3 = transmon(dim=3), transmon(13.0, 0.28, dim=3)
        c = guaranteed_from_scqubits(pair(a3, b3, g=0.02, op1=a3.n_operator, op2=b3.n_operator), 6, 1e-9)
        self.assertEqual(c.verdict.overall, "OUTSIDE")
        t = sq.TunableTransmon(EJmax=20.0, EC=0.3, d=0.2, flux=0.2, ng=0.1, ncut=30, truncated_dim=12)
        c = guaranteed_from_scqubits(pair(t, b, g=0.03, op1=t.n_operator, op2=b.n_operator), 6, 1e-9)
        self.assertIn(c.verdict.overall, GOOD, c.verdict)
        self.assertIn(guaranteed_from_scqubits(pair(a, b), 4, 1e-9).verdict.overall, GOOD)      # no interaction

    def test_altered_interactions_refused(self):
        a, b, o = transmon(), transmon(13.0, 0.28), sq.Oscillator(E_osc=6.0, l_osc=1.0, truncated_dim=8)
        other = transmon()
        n = a.n_operator()
        moved = n.copy()
        moved[3, 3] += 1
        shifted = n + np.eye(len(n))

        def two(*terms, subs=(a, b)):
            hs = sq.HilbertSpace(list(subs))
            for t in terms:
                hs.add_interaction(**t)
            return hs
        nn = dict(g=0.02, op1=a.n_operator, op2=b.n_operator)
        cases = {
            "two terms": two(nn, nn),
            "complex g": two(dict(nn, g=0.02j, add_hc=True)),
            "one operator": two(dict(g=0.1, op1=a.n_operator)),
            "same subsystem twice": two(dict(g=0.1, op1=a.n_operator, op2=a.n_operator)),
            "three operators": two(dict(nn, op3=a.n_operator)),
            "cos": two(dict(nn, op1=a.cos_phi_operator)),
            "matrix entry": two(dict(nn, op1=(moved, a))),
            "n + 1": two(dict(nn, op1=(shifted, a))),
            "a function": two(dict(nn, op1=(lambda: n, a))),
            "string": two(dict(expr="0.02 * A * B", op1=("A", a.n_operator), op2=("B", b.n_operator))),
            "a+ without h.c.": two(dict(g=0.1, op1=a.n_operator, op2=o.creation_operator), subs=(a, o)),
            "phi": two(dict(g=0.1, op1=a.n_operator, op2=o.phi_operator), subs=(a, o)),
            "i(a+ - a)": two(dict(g=0.1, op1=a.n_operator, op2=o.n_operator), subs=(a, o)),
            "three bodies": sq.HilbertSpace([a, b, o]), "one body": sq.HilbertSpace([a]),
            "two oscillators": sq.HilbertSpace([o, sq.Oscillator(E_osc=5.0, truncated_dim=4)]),
            "Kerr": sq.HilbertSpace([a, sq.KerrOscillator(E_osc=5.0, K=0.1, truncated_dim=4)]),
            "fluxonium": sq.HilbertSpace([a, sq.Fluxonium(EJ=4.0, EC=1.0, EL=1.0, flux=0.5, cutoff=40, truncated_dim=5)]),
        }
        foreign = two(nn)
        foreign.interaction_list[0].operator_list = [(0, other.n_operator), (1, b.n_operator)]
        cases["method of another qubit"] = foreign
        qobj = two(nn)
        cases["Qobj"] = two(dict(qobj=qobj.interaction_hamiltonian()))
        for name, hs in cases.items():
            with self.assertRaises(InputRejected, msg=name):
                guaranteed_from_scqubits(hs, 3, 1e-9)
        for x in (0, -1, True, 145, 2.0):
            with self.assertRaises((InputRejected, OutOfDomain), msg=str(x)):
                guaranteed_from_scqubits(two(nn), x, 1e-9)
        self.assertIn(guaranteed_from_scqubits(two(nn), 3, 1e-9).verdict.overall, GOOD)          # positive control
        small = pair(transmon(dim=2), transmon(13.0, 0.28, dim=2))
        with self.assertRaisesRegex(InputRejected, "beyond the dimension"):
            guaranteed_from_scqubits(small, 5, 1e-9)
        with self.assertRaises(InputRejected):
            guaranteed_from_scqubits(sq.KerrOscillator(E_osc=5.0, K=0.1), 3)


if __name__ == "__main__":
    unittest.main()
