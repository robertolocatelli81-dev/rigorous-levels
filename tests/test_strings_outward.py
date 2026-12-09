# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""The decimal strings of every guaranteed enclosure contain its exact ends: low string ≤ low, high string ≥ high.

Up to 0.4.0 the fluxonium, sphere, molecule, parameter-box and Mathieu modules wrote str(float(end)), the nearest
float's shortest repr, which lay inside the interval in 54 of 74 enclosures (83 of 148 strings) measured on
2026-12-09 (seed 9 below): a reader of the strings could get an interval without the true value. Since 0.5.0 they
use the outward 24-digit decimals of guaranteed_intervals, like the transmon and the coupled resonator."""
import importlib.util
import random
import unittest
from decimal import Decimal
from fractions import Fraction

FLINT = importlib.util.find_spec("flint") is not None


def _outside(low, high, strings):
    return [j for j, (lo, hi, (a, b)) in enumerate(zip(low, high, strings))
            if not (Fraction(Decimal(a)) <= lo and Fraction(Decimal(b)) >= hi)]


@unittest.skipUnless(FLINT, "python-flint absent")
class TestStringsOutward(unittest.TestCase):
    def test_every_module_seeded(self):
        from rigorous_levels import (Fluxonium, Rotor, RotorBall, SigmaMolecule, SphericalRotor, guaranteed_coupled_levels,
                                     guaranteed_fluxonium_levels, guaranteed_levels, guaranteed_levels_over_box,
                                     guaranteed_molecule_levels, guaranteed_sphere_levels, mathieu_value)
        rnd = random.Random(9)
        count = 0
        for _ in range(6):
            for name, iv in (
                    ("fluxonium", guaranteed_fluxonium_levels(Fluxonium(rnd.uniform(.5, 2), rnd.uniform(2, 8), rnd.uniform(.3, 1.5),
                                                                        rnd.choice([0.0, 0.5, 0.3])), 4, 1e-10)),
                    ("sphere", guaranteed_sphere_levels(SphericalRotor(rnd.uniform(100, 900), rnd.uniform(0, 200),
                                                                       rnd.randint(0, 2), 0.0), 4)),
                    ("box", guaranteed_levels_over_box(RotorBall.transmon((0.29, 0.31), (14.0, 15.0), n_g=rnd.random()), 3)),
                    ("transmon", guaranteed_levels(Rotor.transmon(rnd.uniform(.1, .5), rnd.uniform(5, 30), n_g=rnd.random()), 4))):
                self.assertEqual(_outside(iv.low, iv.high, iv.strings), [], name)
                count += len(iv.low)
            m = mathieu_value(rnd.choice("ab"), rnd.randint(1, 5), rnd.uniform(-30, 30))
            self.assertEqual(_outside([m.low], [m.high], [m.strings]), [], "mathieu")
            count += 1
        iv = guaranteed_molecule_levels(SigmaMolecule(3, 7, 490173994.326, 207.3, 98.4, 194.1, 192.4, 19019.0, -809290.0,
                                                      59.0), 12, 2)
        self.assertEqual(_outside(iv.low, iv.high, iv.strings), [], "molecule")
        c = guaranteed_coupled_levels(Rotor.transmon(0.3, 15.0), 6.0, 0.1, 4)
        self.assertEqual(_outside(c.low, c.high, c.strings), [], "coupled")
        self.assertEqual(count, 96)          # 6 rounds of 4 + 4 + 3 + 4 + 1 enclosures
        # the boxes above have ρ = 0.5, a short decimal: their ends are written exactly and the direction of the
        # rounding is not exercised (mutants alive on 2026-12-09). With E_J = 15 ± 0.15 the ends need the rounding.
        b = guaranteed_levels_over_box(RotorBall.transmon((0.297, 0.303), (14.85, 15.15), n_g=0.25), 3)
        self.assertEqual(_outside(b.low, b.high, b.strings), [], "box, ρ not a short decimal")
        self.assertTrue(all(Fraction(Decimal(s[0])) < lo and Fraction(Decimal(s[1])) > hi
                            for s, lo, hi in zip(b.strings, b.low, b.high)), b.strings)

    def test_the_old_form_fails_the_check(self):
        """Positive control of _outside: the str(float(end)) form of 0.4.0 lies inside on this fluxonium level."""
        from rigorous_levels import Fluxonium, guaranteed_fluxonium_levels
        iv = guaranteed_fluxonium_levels(Fluxonium(1.0, 4.0, 1.0, 0.5), 4, 1e-10)
        old = [(str(float(lo)), str(float(hi))) for lo, hi in zip(iv.low, iv.high)]
        self.assertNotEqual(_outside(iv.low, iv.high, old), [])
        self.assertEqual(_outside(iv.low, iv.high, iv.strings), [])


if __name__ == "__main__":
    unittest.main()
