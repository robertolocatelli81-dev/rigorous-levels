# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""bench/bell_witness_exact.py: exact quantum values 4+2*sqrt2 and 6+4*sqrt2 and exact HIC bounds 6 and 10, each
with a control that must fail; the exact sign, the LDL^T rejections, the objective and the model of the late parties
are each pinned by a case that a wrong version fails."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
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
        # constants of the three branches: both parts positive with a^2 < 2 b^2, and mixed signs with |a| <= 1
        self.assertEqual(B.Q2(1, Fraction(9, 10)).sign(), 1)
        self.assertEqual(B.Q2(-1, Fraction(-9, 10)).sign(), -1)
        self.assertEqual(B.Q2(1, Fraction(-1, 2)).sign(), 1)  # 1 - 0.707 > 0
        self.assertEqual(B.Q2(Fraction(1, 2), -1).sign(), -1)
        self.assertEqual(B.Q2(-1, 1).sign(), 1)  # 1.414 - 1 > 0
        self.assertEqual(B.Q2(-1, Fraction(1, 2)).sign(), -1)

    def test_arithmetic(self):
        # LC4 and LC5 alone do not see a wrong sign of the sqrt2 part of a sum: it is the conjugation by Y on B
        def ab(q):
            return (q.a, q.b)

        x, y = B.Q2(1, 2), B.Q2(3, 5)
        self.assertEqual(ab(x + y), (4, 7))
        self.assertEqual(ab(x - y), (-2, -3))
        self.assertEqual(ab(x * y), (23, 11))  # 3 + 5r + 6r + 10*2
        self.assertEqual(ab(x + 1), (2, 2))
        self.assertEqual(ab(x * x.inv()), (1, 0))


class TestLDL(unittest.TestCase):
    @staticmethod
    def _m(rows):
        return [[B.Q2(x) for x in r] for r in rows]

    def test_rejections_and_zero_pivots(self):
        # zero pivot with a non-zero row: not semidefinite (eigenvalues +1, -1)
        self.assertEqual(B.psd_singular(self._m([[0, 1], [1, 0]])), (False, 0))
        # the same after one elimination step (determinant -1)
        self.assertFalse(B.psd_singular(self._m([[1, 1, 0], [1, 1, 1], [0, 1, 1]]))[0])
        # negative pivot after a zero one, and a negative rational pivot
        self.assertFalse(B.psd_singular(self._m([[0, 0], [0, -1]]))[0])
        self.assertEqual(B.psd_singular(self._m([[-1]])), (False, 0))
        # semidefinite and singular: the zero pivots are counted
        self.assertEqual(B.psd_singular(self._m([[1, 1], [1, 1]])), (True, 1))
        self.assertEqual(B.psd_singular(self._m([[2, 0, 0], [0, 0, 0], [0, 0, 3]])), (True, 1))
        self.assertEqual(B.psd_singular(self._m([[2, 1], [1, 2]])), (True, 0))
        # before, these two came back as (True, 0): the symmetric part of the first has the eigenvalue -1.5
        for rows in ([[1, 0], [5, 1]], [[1, 0]], [[1, 0], [0]]):
            with self.assertRaises(ValueError):
                B.psd_singular(self._m(rows))

    def test_operator_that_is_not_symmetric_is_refused(self):
        old = B.OPS["A"]
        B.OPS["A"] = [B.q2m([[0, 1], [0, 0]]), old[1]]
        try:
            with self.assertRaises(ValueError):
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


class TestClosedInputs(unittest.TestCase):
    def test_terms_outside_the_grammar_are_refused(self):
        # before, a party that is not in `parties` was dropped without a word and "A10" was read as A1
        for cf, s in (
            (1, "A0 F1"),
            (1, "A10 B0"),
            (1, "A2 B0"),
            (1, "A0 A1 B0"),
            (1, "A B0"),
            (0.5, "A0 B0"),
            (float("nan"), "A0 B0"),
            (True, "A0 B0"),
            ("1", "A0 B0"),
        ):
            with self.subTest(cf=cf, s=s):
                with self.assertRaises(ValueError):
                    B.hic_lp([(cf, s)], "ABCD", "AD")
                with self.assertRaises(ValueError):
                    B.bell_operator([(cf, s)], "ABCD")
        for parties, early in (("ABCD", "AZ"), ("AABD", "AD")):
            with self.assertRaises(ValueError):
                B.hic_lp([(1, "A0 B0")], parties, early)

    def test_certificate_refuses_what_it_cannot_check_exactly(self):
        ns = types.SimpleNamespace
        one = ns(x=[1.0, 0.0], eqlin=ns(marginals=[-1.0]))
        a, i1 = B.np.array([[1.0, 1.0]]), B.np.array([1.0])
        self.assertEqual(B.lp_certificate(a, i1, B.np.array([1.0, 0.0]), one), (True, 1, True, 1))  # control
        for A, b, c, res in (
            (a, i1, B.np.array([0.4, 0.0]), one),  # before: c rounded to 0, "certificate" (True, 0, True, 1)
            (a, B.np.array([0.5]), B.np.array([1.0, 0.0]), one),
            (B.np.array([[float("nan"), 1.0]]), i1, B.np.array([1.0, 0.0]), one),
            (a, i1, B.np.array([1.0, 0.0]), ns(x=[1.0, 0.0], eqlin=ns(marginals=[-1.0, 3.0]))),
            (a, i1, B.np.array([1.0, 0.0]), ns(status=2, x=None, eqlin=ns(marginals=[-1.0]))),
        ):
            with self.assertRaises(ValueError):
                B.lp_certificate(A, b, c, res)

    def _main(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = B.main()
        return rc, out.getvalue().count("esatto: True")

    def test_script_runs_with_a_cp1252_output(self):
        # a pipe on Windows: before, the first line (a Greek lambda) raised UnicodeEncodeError
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, "-B", str(_P)], capture_output=True, env=env, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        self.assertEqual(r.stdout.count(b"esatto: True"), 4)
        self.assertTrue(r.stdout.isascii())

    def test_main_fails_when_a_certificate_fails(self):
        real_q, real_c = B.quantum_certificate, B.lp_certificate
        try:
            # L is not reached (no zero pivot), while the control and the two bounds are right
            B.quantum_certificate = lambda terms, parties, L: (L.a.denominator == 1, 0)
            self.assertEqual(self._main(), (1, 2))
            # the control (L - 1e-6) does not fail
            B.quantum_certificate = lambda terms, parties, L: (True, 1)
            self.assertEqual(self._main(), (1, 4))
            # primal and dual do not meet
            B.quantum_certificate = real_q
            B.lp_certificate = lambda A, b, c, res: (True, 6, True, 7)
            self.assertEqual(self._main(), (1, 2))
        finally:
            B.quantum_certificate, B.lp_certificate = real_q, real_c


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
            # one-party marginals: 2 only if each early setting is normalised on its own
            ([(1, "A0"), (1, "A1")], "ABCD", "AD", 2),
            # no late party: the whole no-signalling set, where R4 reaches 4
            (r4, "ABCD", "ABCD", 4),
            # three late parties (16 * 4 strategies), fully local set: CHSH = 2
            ([(1, "B0 C0"), (1, "B0 C1"), (1, "B1 C0"), (-1, "B1 C1")], "ABCD", "A", 2),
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
