# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""bench/bell_witness_exact.py: exact quantum values 4+2*sqrt2 and 6+4*sqrt2 and exact HIC bounds 6 and 10, each
with a control that must fail; the exact sign, the LDL^T rejections, the objective and the model of the late parties
are each pinned by a case that a wrong version fails."""

import importlib.util
import types
import unittest
from fractions import Fraction
from pathlib import Path

_P = Path(__file__).resolve().parent.parent / "bench" / "bell_witness_exact.py"
_spec = importlib.util.spec_from_file_location("bell_witness_exact", _P)
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


class TestQ2Sign(unittest.TestCase):
    def test_sign_is_exact(self):
        self.assertEqual(B.Q2(3, -2).sign(), 1)  # 3 - 2*1.414 > 0
        self.assertEqual(B.Q2(2, -2).sign(), -1)  # 2 - 2.83 < 0
        self.assertEqual(B.Q2(-3, 2).sign(), -1)
        self.assertEqual(B.Q2(0, 0).sign(), 0)
        self.assertEqual(B.Q2(Fraction(99, 70), -1).sign(), 1)  # 99/70 > sqrt2 by 7e-5
        self.assertEqual(B.Q2(-1, -1).sign(), -1)
        self.assertEqual(B.Q2(-3, 0).sign(), -1)
        self.assertEqual(B.Q2(0, -1).sign(), -1)
        self.assertEqual(B.Q2(0, 1).sign(), 1)


class TestLDL(unittest.TestCase):
    @staticmethod
    def _m(rows):
        return [[B.Q2(x) for x in r] for r in rows]

    def test_rejections_and_zero_pivots(self):
        # zero pivot with a non-zero row: not semidefinite (eigenvalues +1, -1)
        self.assertFalse(B.psd_singular(self._m([[0, 1], [1, 0]]))[0])
        # the same after one elimination step (determinant -1)
        self.assertFalse(B.psd_singular(self._m([[1, 1, 0], [1, 1, 1], [0, 1, 1]]))[0])
        # negative pivot after a zero one, and a negative rational pivot
        self.assertFalse(B.psd_singular(self._m([[0, 0], [0, -1]]))[0])
        self.assertFalse(B.psd_singular(self._m([[-1]]))[0])
        # semidefinite and singular: the zero pivots are counted
        self.assertEqual(B.psd_singular(self._m([[1, 1], [1, 1]])), (True, 1))
        self.assertEqual(B.psd_singular(self._m([[2, 0, 0], [0, 0, 0], [0, 0, 3]])), (True, 1))
        self.assertEqual(B.psd_singular(self._m([[2, 1], [1, 2]])), (True, 0))

    def test_operator_that_is_not_symmetric_is_refused(self):
        old = B.OPS["A"]
        B.OPS["A"] = [B.q2m([[0, 1], [0, 0]]), old[1]]
        try:
            with self.assertRaises(AssertionError):
                B.quantum_certificate(B.LC4, "ABCD", B.Q2(4, 2))
        finally:
            B.OPS["A"] = old


class TestQuantumValue(unittest.TestCase):
    def test_lc4(self):
        self.assertEqual(B.quantum_certificate(B.LC4, "ABCD", B.Q2(4, 2)), (True, 1))
        self.assertFalse(B.quantum_certificate(B.LC4, "ABCD", B.Q2(4, 2) - B.Q2(Fraction(1, 10**6)))[0])

    def test_lc5(self):
        self.assertEqual(B.quantum_certificate(B.LC5, "ABCDE", B.Q2(6, 4)), (True, 1))
        self.assertFalse(B.quantum_certificate(B.LC5, "ABCDE", B.Q2(6, 4) - B.Q2(Fraction(1, 10**6)))[0])


class TestHICBound(unittest.TestCase):
    def test_lc4_bound_is_6(self):
        A, b, c, res = B.hic_lp(B.LC4, "ABCD", "AD")
        self.assertEqual(B.lp_certificate(A, b, c, res), (True, 6, True, 6))

    def test_lc5_bound_is_10(self):
        A, b, c, res = B.hic_lp(B.LC5, "ABCDE", "ADE")
        self.assertEqual(B.lp_certificate(A, b, c, res), (True, 10, True, 10))

    def test_dual_check_can_fail(self):
        # positive control: a dual scaled down below the bound is no longer feasible
        A, b, c, res = B.hic_lp(B.LC4, "ABCD", "AD")
        res.eqlin.marginals = res.eqlin.marginals * 0.99
        self.assertFalse(B.lp_certificate(A, b, c, res)[2])

    def test_dual_check_can_fail_lc5(self):
        A, b, c, res = B.hic_lp(B.LC5, "ABCDE", "ADE")
        res.eqlin.marginals = res.eqlin.marginals * 0.99
        self.assertFalse(B.lp_certificate(A, b, c, res)[2])

    def test_blocks_of_the_paper(self):
        # Li et al.: the CHSH block R4 alone reaches its algebraic maximum 4 in the HIC set, max(R4 + L4) =
        # max{4p + l, 2p + 2l} = 5 at p = l = 1, and (R5, L51, L52) = (8, 2, 0) is a boundary point. The sums of the
        # coefficients are 2, 4 and 4: an objective that lost its signs, or late parties that ignore their setting
        # (then R4 = 2), give other numbers. LC4 and LC5 alone do not see either: their coefficients sum to 6 and 10.
        r4 = [(1, "A0 B0"), (1, "A0 B1"), (1, "A1 B0 D0"), (-1, "A1 B1 D0")]
        l4 = [(1, "C0 D0"), (1, "A0 C1 D1")]
        r5 = [t for t in B.LC5 if "B" in t[1]]
        self.assertEqual(sum(cf for cf, _ in r5), 4)
        for terms, parties, early, bound in (
            (r4, "ABCD", "AD", 4),
            (r4 + l4, "ABCD", "AD", 5),
            (r5, "ABCDE", "ADE", 8),
        ):
            A, b, c, res = B.hic_lp(terms, parties, early)
            self.assertEqual(B.lp_certificate(A, b, c, res), (True, bound, True, bound))

    def test_primal_check_can_fail(self):
        # x0 - x1 = -1 with x1 free at 0 gives x0 = -1: not a feasible primal
        res = types.SimpleNamespace(x=[0.5, 0.5], eqlin=types.SimpleNamespace(marginals=[0.0]))
        self.assertFalse(
            B.lp_certificate(B.np.array([[1.0, -1.0]]), B.np.array([-1.0]), B.np.array([1.0, 0.0]), res)[0]
        )

    def test_primal_support_and_free_parameters(self):
        # x0 + x1 = 1, maximise x0: support {0, 1} (0.05 is in it), the free parameter x1 goes to 0, value 1
        res = types.SimpleNamespace(x=[0.05, 0.95], eqlin=types.SimpleNamespace(marginals=[-1.0]))
        self.assertEqual(
            B.lp_certificate(B.np.array([[1.0, 1.0]]), B.np.array([1.0]), B.np.array([1.0, 0.0]), res),
            (True, 1, True, 1),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
