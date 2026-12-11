# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels.record: the record of each guaranteed computation is recomputed (REPRODUCED), an altered result is
caught (CONTRADICTED / NOT_REPRODUCED), anything outside the closed form is refused with a reason, the ledger entries
carry the hash pq-scitt checks, and (when pq-scitt is installed) a ledger of records passes `pq-scitt verify-ledger`
and its ML-DSA-65 export verifies, while one changed byte is refused."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock

FLINT = importlib.util.find_spec("flint") is not None
PQ_SCITT = importlib.util.find_spec("pq_scitt") is not None

ROTOR = {"E_C": "0.3", "n_g": "0.0", "cosines": [[1, "-15.0"]]}
SPECS = {
    "guaranteed_levels": {"rotor": {"E_C": "0.2", "n_g": "0.3", "cosines": [[1, "-10.0"]]}, "k": 4, "width": "1e-12"},
    "guaranteed_coupled_levels": {"rotor": ROTOR, "Omega": "6.0", "G": "0.1", "k": 4, "width": "1e-09"},
    "guaranteed_dressed_levels": {"rotor": ROTOR, "Omega": "6.0", "G": "0.1", "width": "1e-09", "labels": [[0, 0], [0, 1], [1, 0]]},
    "guaranteed_levels_over_box": {"ball": {"E_C": ["0.297", "0.303"], "n_g": ["0.25", "0.25"],
                                            "cosines": [[1, ["-15.15", "-14.85"]]]}, "k": 3, "width": "1e-12"},
    "guaranteed_fluxonium_levels": {"E_C": "1.0", "E_J": "4.0", "E_L": "1.0", "flux": "0.5", "k": 3, "width": "1e-10"},
    "guaranteed_sphere_levels": {"B": "490.173994", "dE": "100.0", "M": 1, "Dc": "0.0", "k": 3, "width": "1e-12"},
    "guaranteed_molecule_levels": {"molecule": {"two_I1": 3, "two_I2": 7, "B": "490173994.326", "D": "207.3", "c1": "98.4",
                                                "c2": "194.1", "c3": "192.4", "c4": "19019.0", "eQq1": "-809290.0",
                                                "eQq2": "59.0", "z_N": "0.0", "z1": "0.0", "z2": "0.0", "dE": "0.0"},
                                   "two_MF": 12, "k": 2, "width": "1e-12"},
    "mathieu_value": {"kind": "a", "r": 2, "q": "-25.0", "width": "1e-12"},
    "guaranteed_matrix_element": {"rotor": {"E_C": "0.2", "n_g": "0.3", "cosines": [[1, "-10.0"]]}, "i": 0, "j": 1,
                                  "operator": "n", "m": 1, "k": None, "width": "1e-12"},
}


def _sha(entry):
    body = {k: v for k, v in entry.items() if k != "self_hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@unittest.skipUnless(FLINT, "python-flint absent")
class TestRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rigorous_levels import record
        cls.R = record
        cls.recs = {name: record.make_record(name, copy.deepcopy(inp)) for name, inp in SPECS.items()}

    def test_every_computation_is_covered_and_reproduced(self):
        self.assertEqual(set(SPECS), set(self.R.COMPUTATIONS))
        for name, rec in self.recs.items():
            self.assertEqual(self.R.check_record(copy.deepcopy(rec)), {"verdict": "REPRODUCED", "reasons": []}, name)

    def test_dressed_labels_are_proven(self):
        labels = self.recs["guaranteed_dressed_levels"]["result"]["labels"]
        self.assertEqual([e["label"] for e in labels], [[0, 0], [0, 1], [1, 0]])
        self.assertTrue(all("interval" in e and float(e["overlap_low"]) > 0.7071 for e in labels))

    def test_record_is_deterministic(self):
        again = self.R.make_record("guaranteed_levels", copy.deepcopy(SPECS["guaranteed_levels"]))
        self.assertEqual(self.R.canonical(again), self.R.canonical(self.recs["guaranteed_levels"]))

    def test_shifted_interval_is_contradicted(self):
        for name in ("guaranteed_levels", "guaranteed_fluxonium_levels", "mathieu_value"):
            rec = copy.deepcopy(self.recs[name])
            res = rec["result"]
            if "intervals" in res:
                res["intervals"][1] = ["1.0e+6", "2.0e+6"]
            else:
                res["interval"] = ["1.0e+6", "2.0e+6"]
            v = self.R.check_record(rec)
            self.assertEqual(v["verdict"], "CONTRADICTED", name)
            self.assertTrue(any("disjoint" in r for r in v["reasons"]), v)

    def test_dressed_shifted_label_is_contradicted(self):
        rec = copy.deepcopy(self.recs["guaranteed_dressed_levels"])
        rec["result"]["labels"][1]["interval"] = ["1000000", "2000000"]
        self.assertEqual(self.R.check_record(rec)["verdict"], "CONTRADICTED")

    def test_widened_interval_is_not_reproduced_and_says_it_contains(self):
        rec = copy.deepcopy(self.recs["guaranteed_levels"])
        lo, hi = rec["result"]["intervals"][0]
        rec["result"]["intervals"][0] = ["-9.0e+0", hi]
        v = self.R.check_record(rec)
        self.assertEqual(v["verdict"], "NOT_REPRODUCED")
        self.assertIn("level 0: the record's interval contains the recomputed one", v["reasons"])

    def test_forged_state_and_label_are_not_reproduced(self):
        rec = copy.deepcopy(self.recs["guaranteed_levels"])
        rec["result"]["state"] = "WIDE"
        v = self.R.check_record(rec)
        self.assertEqual(v["verdict"], "NOT_REPRODUCED")
        self.assertTrue(any(r.startswith("state:") for r in v["reasons"]), v)
        rec = copy.deepcopy(self.recs["guaranteed_dressed_levels"])
        rec["result"]["labels"][2] = {"label": [1, 0], "refused": "made up"}
        v = self.R.check_record(rec)
        self.assertEqual(v["verdict"], "NOT_REPRODUCED")
        self.assertIn("label (1, 0): proven by the recomputation, not in the record", v["reasons"])

    def test_other_producer_version_is_named(self):
        rec = copy.deepcopy(self.recs["guaranteed_levels"])
        rec["producer"]["version"] = "0.0.1"
        self.assertEqual(self.R.check_record(rec), {"verdict": "REPRODUCED",              # same result: the version is
                                                    "reasons": [f"produced by 0.0.1, recomputed with {self.R._versions()['version']}"]})
        rec["result"]["intervals"][0][0] = "-9.0e+0"
        self.assertEqual(self.R.check_record(rec)["reasons"][0][:30], "produced by 0.0.1, recomputed ")
        here = self.R._versions()
        notes = [f"produced by 0.0.1, recomputed with {here['version']}",
                 f"produced with python-flint 0.0.2, recomputed with {here['python-flint']}"]
        rec["producer"]["python-flint"] = "0.0.2"                    # the library that computes is named too
        v = self.R.check_record(rec)
        self.assertEqual((v["verdict"], v["reasons"][:2]), ("NOT_REPRODUCED", notes))
        rec["result"]["intervals"][0] = ["1.0e+6", "2.0e+6"]         # disjoint: the versions come first there too
        v = self.R.check_record(rec)
        self.assertEqual((v["verdict"], v["reasons"][:2]), ("CONTRADICTED", notes))
        self.assertIn("disjoint", v["reasons"][2])
        rec = copy.deepcopy(self.recs["guaranteed_levels"])
        rec["producer"]["python-flint"] = "0.0.2"
        self.assertEqual(self.R.check_record(rec), {"verdict": "REPRODUCED", "reasons": notes[1:]})
        rec["result"]["intervals"][0] = ["1.0e+6", "2.0e+6"]
        self.assertEqual(self.R.check_record(rec)["reasons"][0], notes[1])
        rec["producer"]["python-flint"] = here["python-flint"]      # the same versions: no note
        self.assertIn("disjoint", self.R.check_record(rec)["reasons"][0])

    def test_closed_form(self):
        R, base = self.R, self.recs["guaranteed_levels"]
        bad = []
        for path in ([], ["producer"], ["input"], ["input", "rotor"], ["result"]):
            r = copy.deepcopy(base)
            d = r
            for p in path:
                d = d[p]
            d["extra"] = 1
            bad.append(("unknown key at " + ".".join(path or ["top"]), r))
        for key, value in (("E_C", "0.20"), ("E_C", "+0.2"), ("E_C", "2e-1"), ("E_C", "nan"), ("E_C", "inf"), ("E_C", 0.2),
                           ("n_g", None), ("cosines", [[1, "-10.0"], [1, "-1.0"]]), ("cosines", [[True, "-10.0"]]),
                           ("cosines", [[2, "-1.0"], [1, "-10.0"]])):
            r = copy.deepcopy(base)
            r["input"]["rotor"][key] = value
            bad.append((f"rotor.{key}={value!r}", r))
        for key, value in (("k", True), ("k", 2.0), ("k", "4"), ("width", "0.0"), ("width", "-1e-12"), ("k", 0), ("k", 21)):
            r = copy.deepcopy(base)
            r["input"][key] = value
            bad.append((f"input.{key}={value!r}", r))
        for value in (["-8.0", "-7.0"], ["-8.0e+0"], ["-7.0e+0", "-8.0e+0"], ["0.0e+0", "1.0e+0"], [1, 2], "x"):
            r = copy.deepcopy(base)
            r["result"]["intervals"][0] = value
            bad.append((f"interval {value!r}", r))
        r = copy.deepcopy(base)
        r["result"]["intervals"].pop()
        bad.append(("one interval missing", r))
        for key, value in (("schema", "rigorous-levels-record/2"), ("computation", "eval")):
            r = copy.deepcopy(base)
            r[key] = value
            bad.append((key, r))
        for why, r in bad:
            with self.assertRaises(R.RecordRefused, msg=why):
                R.check_record(r)
        frac = copy.deepcopy(self.recs["guaranteed_matrix_element"])
        for value in ("2/4", "1/0", "-0", "01/3", "1/-3", "1.5"):
            frac["result"]["interval"][0] = value
            with self.assertRaises(R.RecordRefused, msg=value):
                R.read_record(frac)

    def test_each_check_of_the_form_decides_alone(self):
        """Mutants alive on 2026-12-09: the checks below were covered only together with another refusal (the
        computation refusing the same input later, or "low above high"). Here each one is the only reason."""
        R = self.R

        def refused(rec, reason):
            with self.assertRaisesRegex(R.RecordRefused, reason, msg=reason):
                R.read_record(rec)

        def with_(name, path, value):
            rec = copy.deepcopy(self.recs[name])
            d = rec
            for p in path[:-1]:
                d = d[p]
            d[path[-1]] = value
            return rec
        dressed, levels, elem = "guaranteed_dressed_levels", "guaranteed_levels", "guaranteed_matrix_element"
        for value in ("nan", "inf", "-inf"):                               # a float of the result: no computation refuses it
            refused(with_(dressed, ("result", "labels", 0, "overlap_low"), value), "canonical repr of a finite float")
        for path in (("result", "N"), ("result", "prec"), ("input", "k")):
            refused(with_(levels, path, True), "expected an integer")
            refused(with_(levels, path, 2 ** 53 + 1), "expected an integer")
            refused(with_(levels, path, -2 ** 53 - 1), "expected an integer")
        R.read_record(with_(levels, ("result", "N"), 2 ** 53))
        for value in ("", "rigorous-level", "Rigorous-levels", "scqubits", 1):        # declared, but our format only
            refused(with_(levels, ("producer", "package"), value), "expected one of")
        for key in ("version", "python-flint"):         # declared: printable ASCII, no space (the reasons quote them)
            for value in ("", "v" * 65, "0.5.0 ", " 0.5.0", "0.5.0\n", "0.5\t0", "\x00", "\x7f", "0.5.0\u00e9",
                          "\u009b2J", "\u202e", "\ud800", "\uff11", 5, None, ["0.5.0"]):
                refused(with_(levels, ("producer", key), value), "printable ASCII")
            for value in ("v" * 64, "0.5.1.dev3+g1a2b3c4", "?", "absent", "!", "~"):
                R.read_record(with_(levels, ("producer", key), value))
        for value in ("2/4", "-0", "4/2", "0/5"):                          # both ends: never "low above high"
            refused(with_(elem, ("result", "interval"), [value, value]), "lowest terms")
        R.read_record(with_(elem, ("result", "interval"), ["1/2", "1/2"]))
        refused(with_(levels, ("input", "rotor", "cosines"), [[m, "-0.5"] for m in range(1, 66)]), "at most 64 items")
        R.read_record(with_(levels, ("input", "rotor", "cosines"), [[m, "-0.5"] for m in range(1, 65)]))
        lo, hi = self.recs[levels]["result"]["intervals"][0]
        refused(with_(levels, ("result", "intervals", 0), [lo, hi, hi]), "a list of 2 items")
        refused(with_(levels, ("input", "rotor", "cosines", 0), [1, "-10.0", "-10.0"]), "a list of 2 items")
        labels = self.recs[dressed]["result"]["labels"]
        refused(with_(dressed, ("result", "labels"), [labels[1], labels[0], labels[2]]), "in the same order")
        box = copy.deepcopy(SPECS["guaranteed_levels_over_box"])
        box["ball"]["cosines"] = [[2, ["-0.1", "0.1"]], [1, ["-15.15", "-14.85"]]]
        with self.assertRaisesRegex(R.RecordRefused, "ball.cosines: harmonics must be distinct and in increasing"):
            R.make_record("guaranteed_levels_over_box", box)
        twice = copy.deepcopy(SPECS[dressed])
        twice["labels"] = [[0, 0], [0, 0]]
        with self.assertRaisesRegex(R.RecordRefused, "a label is repeated"):
            R.make_record(dressed, twice)
        with self.assertRaisesRegex(R.RecordRefused, "E_C must be positive"):        # InputRejected, not OutOfDomain
            R.make_record(levels, dict(SPECS[levels], rotor={"E_C": "-1.0", "n_g": "0.3", "cosines": [[1, "-10.0"]]}))
        from rigorous_levels import Rotor
        with self.assertRaisesRegex(R.RecordRefused, "sin"):
            R.rotor_input(Rotor(0.2, {1: -10.0}, {1: 0.5}, n_g=0.3))
        self.assertEqual(R.rotor_input(Rotor(0.2, {1: -10.0}, n_g=0.3)), SPECS[levels]["rotor"])
        text = json.dumps(self.recs["mathieu_value"]).encode()
        with self.assertRaisesRegex(R.RecordRefused, "over 1048576 bytes"):          # valid JSON, only too long
            R.loads(text + b" " * (R.MAX_BYTES + 1 - len(text)))
        self.assertEqual(R.loads(text + b" " * (R.MAX_BYTES - len(text))), self.recs["mathieu_value"])
        from fractions import Fraction
        for f in (Fraction(10 ** 2100), Fraction(1, 10 ** 2100), Fraction(-10 ** 2100, 7)):
            with self.assertRaisesRegex(R.RecordRefused, "more than 2048 digits", msg=str(f)[:20]):
                R._fr(f)
        for f in (Fraction(10 ** 2040, 7), Fraction(7, 10 ** 2040)):
            self.assertRegex(R._fr(f), R._FRAC)
        with unittest.mock.patch.dict(R.COMPUTATIONS, {levels: (*R.COMPUTATIONS[levels][:2],
                                                                 lambda d, dl: dict(self.recs[levels]["result"], N="64"),
                                                                 R.COMPUTATIONS[levels][3])}):
            with self.assertRaisesRegex(R.RecordRefused, "result.N"):                # what make writes passes the reader
                R.make_record(levels, copy.deepcopy(SPECS[levels]))

    def test_verdict_edges(self):
        """Intervals that touch at one point are not disjoint; "contains" needs both ends; a label proven only in the
        record is said; a recomputation beyond the deadline is a refusal."""
        from decimal import Decimal
        R = self.R
        rec = copy.deepcopy(self.recs["mathieu_value"])
        lo, hi = rec["result"]["interval"]
        rec["result"]["interval"] = [hi, "9.0e+3"]                                   # one common point: the high end
        v = R.check_record(rec)
        self.assertEqual((v["verdict"], v["reasons"]), ("NOT_REPRODUCED", [
            "value: the intervals overlap; the record's does not contain the recomputed one"]))
        rec["result"]["interval"] = ["-9.0e+3", lo]                                  # and the low end
        self.assertEqual(R.check_record(rec)["verdict"], "NOT_REPRODUCED")
        mid = format((Decimal(lo) + Decimal(hi)) / 2, ".30e")
        self.assertTrue(Decimal(lo) < Decimal(mid) < Decimal(hi))
        for interval in ([lo, mid], [mid, hi], [mid, "9.0e+3"], ["-9.0e+3", mid]):   # one end inside: not "contains"
            rec["result"]["interval"] = interval
            v = R.check_record(rec)
            self.assertEqual(v["verdict"], "NOT_REPRODUCED", interval)
            self.assertIn("does not contain", v["reasons"][0], interval)
        spec = copy.deepcopy(SPECS["guaranteed_dressed_levels"])
        spec["labels"] = [[0, 0], [7, 0]]                                            # (7, 0): no proof of the label
        rec = R.make_record("guaranteed_dressed_levels", spec)
        self.assertIn("refused", rec["result"]["labels"][1])
        self.assertEqual(R.check_record(copy.deepcopy(rec))["verdict"], "REPRODUCED")
        rec["result"]["labels"][1] = dict(rec["result"]["labels"][0], label=[7, 0])
        v = R.check_record(rec)
        self.assertEqual((v["verdict"], v["reasons"]),
                         ("NOT_REPRODUCED", ["label (7, 0): proven in the record, not by the recomputation"]))
        with self.assertRaisesRegex(R.RecordRefused, "computation beyond 1e-09 s"):
            R.check_record(copy.deepcopy(self.recs["guaranteed_levels"]), deadline=1e-9)

    def test_ledger_checks_with_recomputed_hashes(self):
        """Each check of read_ledger and ledger_entry decides alone: the entries below carry the right self_hash."""
        R = self.R
        ts = "2026-12-09T12:00:00Z"
        e0 = R.ledger_entry(self.recs["guaranteed_levels"], None, ts)
        e1 = R.ledger_entry(self.recs["mathieu_value"], e0, ts)

        def ledger(*entries):
            out = []
            for e in entries:
                e = dict(e)
                e["self_hash"] = _sha(e)
                out.append(json.dumps(e, sort_keys=True, separators=(",", ":")))
            return ("\n".join(out) + "\n").encode()
        self.assertEqual(len(R.read_ledger(ledger(e0, e1))), 2)
        for change, reason in (({"idx": 2}, "line 2: idx, expected 1"), ({"idx": True}, "line 2: idx, expected 1"),
                               ({"prev_hash": "0" * 64}, "line 2: prev_hash"), ({"ts": "2026-12-09 12:00:00"}, "line 2: ts"),
                               ({"ts": 5}, "line 2: ts"), ({"data": {"schema": R.SCHEMA}}, "line 2: record: expected"),
                               ({"data": dict(self.recs["mathieu_value"], schema="x")}, "line 2: schema")):
            with self.assertRaisesRegex(R.RecordRefused, reason, msg=reason):
                R.read_ledger(ledger(e0, dict(e1, **change)))
        with unittest.mock.patch.object(R, "MAX_LEDGER", 100):
            with self.assertRaisesRegex(R.RecordRefused, "ledger over 100 bytes"):
                R.read_ledger(b"x" * 101)
        for prev, reason in ((dict(e0, idx=True), "idx"), (dict(e0, idx=-1), "idx"), (dict(e0, idx="0"), "idx"),
                             (dict(e0, self_hash="A" * 64), "self_hash"), (dict(e0, self_hash=5), "self_hash"),
                             (dict(e0, extra=1), "previous entry: expected the keys")):
            with self.assertRaisesRegex(R.RecordRefused, reason, msg=reason):
                R.ledger_entry(self.recs["mathieu_value"], prev, ts)
        with self.assertRaisesRegex(R.RecordRefused, "record: expected an object"):
            R.ledger_entry({"schema": R.SCHEMA}, None, ts)
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        p = os.path.join(d, "f")
        with open(p, "wb") as f:
            f.write(b"x" * 11)
        with self.assertRaisesRegex(R.RecordRefused, "over 10 bytes"):
            R._read_file(p, 10)
        self.assertEqual(R._read_file(p, 11), b"x" * 11)

    def test_decimal_form_bounded_and_complete(self):
        """The exponent of a decimal string has at most 4 digits (a 20 kB record of 600 intervals "1.0e+999999" kept
        read_record busy for 232 s and 575 MB), and every string _decimal can write is in the form, the one-digit
        ones too ("5e-1", "2e+0": an end that is exactly 1/2 or 2)."""
        from fractions import Fraction
        from rigorous_levels.guaranteed_intervals import _decimal
        R = self.R
        rec = copy.deepcopy(self.recs["mathieu_value"])
        for value in ("1.0e+99999", "1.0e-99999", "1.0e+999999", "-1.0e+123456"):
            rec["result"]["interval"] = [value, value]
            with self.assertRaises(R.RecordRefused, msg=value):
                R.read_record(rec)
        rec["result"]["interval"] = ["-1.0e+9999", "1.0e+9999"]
        R.read_record(rec)
        for f in (Fraction(1, 2), Fraction(2), Fraction(-3), Fraction(7, 10 ** 300), Fraction(10 ** 30), Fraction(1, 3),
                  Fraction(0), Fraction(-1, 7), Fraction(5, 10 ** 320), Fraction(3 * 10 ** 310)):
            for up in (False, True):
                s = _decimal(f, up)
                rec["result"]["interval"] = [s, s]
                R.read_record(rec)
        self.assertEqual((_decimal(Fraction(1, 2), False), _decimal(Fraction(2), True)), ("5e-1", "2e+0"))

    def test_strict_json(self):
        R = self.R
        text = json.dumps(self.recs["mathieu_value"])
        self.assertEqual(R.loads(text), self.recs["mathieu_value"])
        for t in (text[:-1] + ',"schema":"x"}', '{"a": NaN}', '{"a": Infinity}', "[" * 40 + "]" * 40, b"\xff\xfe{}",
                  text.encode()[:-1]):
            with self.assertRaises(R.RecordRefused, msg=repr(t)[:60]):
                R.loads(t)
        with self.assertRaises(R.RecordRefused):
            R.loads(b" " * (R.MAX_BYTES + 1))

    def test_depth_not_lowered_by_strings(self):
        """Brackets inside strings do not count: a string of "]" before 60 real levels let them pass (review
        2026-12-09); escapes and brackets in strings at exactly MAX_DEPTH real levels stay accepted."""
        R, d = self.R, self.R.MAX_DEPTH
        for t in ('["' + "]" * 50 + '",' + "[" * 60 + "]" * 60 + "]",
                  '["a\\"]]]]",' + "[" * d + "]" * d + "]",
                  '{"k":"}}}}","v":' + "[" * d + "]" * d + "}"):
            with self.assertRaisesRegex(R.RecordRefused, "nested beyond", msg=t[:40]):
                R.loads(t)
        for t in ('["a\\\\",' + "[" * (d - 1) + "]" * (d - 1) + "]", '["{{{{[[[[",' + "[" * (d - 1) + "]" * (d - 1) + "]"):
            self.assertIsInstance(R.loads(t), list)
        self.assertEqual(R.loads("[" + ",".join(["[{}]"] * 50) + "]"), [[{}]] * 50)     # closed brackets are not levels

    def test_generative_form(self):
        """C5: 600 random mutations of valid records (keys, types, values, numeric strings) → RecordRefused or a valid
        form, never another exception; a mutation of the result that keeps the form never gives REPRODUCED."""
        R = self.R
        rnd = random.Random(20261209)
        junk = [None, True, False, 0, -1, 2 ** 64, 1.5, "", "x", "0", "1e999", "nan", "-0.0", "0.1", "1.0e+0", "1/3",
                [], {}, [1], {"a": 1}, "\u0000", "é" * 600]

        def paths(x, pre=()):
            yield pre
            if isinstance(x, dict):
                for k, v in x.items():
                    yield from paths(v, pre + (k,))
            elif isinstance(x, list):
                for i, v in enumerate(x):
                    yield from paths(v, pre + (i,))

        form_ok = refused = 0
        result_mutants = []
        for n in range(600):
            name = rnd.choice(sorted(self.recs))
            rec = copy.deepcopy(self.recs[name])
            ps = [p for p in paths(rec) if p]
            p = rnd.choice(ps)
            parent = rec
            for step in p[:-1]:
                parent = parent[step]
            op = rnd.randrange(4)
            if op == 0:
                parent[p[-1]] = rnd.choice(junk)
            elif op == 1 and isinstance(parent, dict):
                del parent[p[-1]]
            elif op == 2 and isinstance(parent, dict):
                parent[rnd.choice(["x", "E_C ", "Schema", "intervals2", ""])] = rnd.choice(junk)
            else:
                v = parent[p[-1]]
                if isinstance(v, str) and v:
                    i = rnd.randrange(len(v))
                    parent[p[-1]] = v[:i] + rnd.choice("0123456789-+.e/x ") + v[i + 1:]
                elif isinstance(v, int) and not isinstance(v, bool):
                    parent[p[-1]] = v + rnd.choice([-1, 1, 1000])
                else:
                    parent[p[-1]] = rnd.choice(junk)
            try:
                R.read_record(rec)
            except R.RecordRefused:
                refused += 1
                continue
            form_ok += 1
            if p[0] == "result" and rec["result"] != self.recs[name]["result"] and name in (
                    "guaranteed_levels", "mathieu_value", "guaranteed_fluxonium_levels", "guaranteed_sphere_levels"):
                result_mutants.append(rec)
        self.assertGreater(refused, 300)
        for rec in result_mutants[:40]:
            try:
                v = R.check_record(rec)
            except R.RecordRefused:
                continue
            self.assertNotEqual(v["verdict"], "REPRODUCED", rec["result"])
        self.assertGreater(len(result_mutants), 5)

    def test_ledger(self):
        R = self.R
        e0 = R.ledger_entry(self.recs["guaranteed_levels"], None, "2026-12-09T12:00:00Z")
        e1 = R.ledger_entry(self.recs["mathieu_value"], e0, "2026-12-09T12:00:01Z")
        self.assertEqual((e0["idx"], e0["prev_hash"], e1["idx"], e1["prev_hash"]), (0, "0" * 64, 1, e0["self_hash"]))
        self.assertEqual((e0["self_hash"], e1["self_hash"]), (_sha(e0), _sha(e1)))
        data = "".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n" for e in (e0, e1)).encode()
        self.assertEqual(len(R.read_ledger(data)), 2)
        for old, new in ((b'"idx":1', b'"idx":2'), (b'"ts":"2026-12-09T12:00:01Z"', b'"ts":"2026-12-09T12:00:02Z"'),
                         (b'"prec":128', b'"prec":129')):
            with self.assertRaises(R.RecordRefused, msg=old):
                R.read_ledger(data.replace(old, new, 1))
        with self.assertRaises(R.RecordRefused):
            R.read_ledger(b"")
        for n, idx in ((0, 0.0), (1, 1.0), (1, True), (0, False), (1, "1")):    # 0.0 == 0 and True == 1 in Python: with
            c = [dict(e0), dict(e1)]                                            # the chain recomputed read_ledger took
            c[n]["idx"] = idx                                                   # the floats, which pq-scitt fails
            c[0]["self_hash"] = _sha(c[0])
            c[1]["prev_hash"] = c[0]["self_hash"]
            c[1]["self_hash"] = _sha(c[1])
            bad = "".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n" for e in c).encode()
            with self.assertRaisesRegex(R.RecordRefused, f"line {n + 1}: idx", msg=repr(idx)):
                R.read_ledger(bad)
        for ts in ("2026-12-09 12:00:00", "2026-12-09T12:00:00+00:00", 5):
            with self.assertRaises(R.RecordRefused):
                R.ledger_entry(self.recs["mathieu_value"], e0, ts)
        with self.assertRaises(R.RecordRefused):
            R.ledger_entry(self.recs["mathieu_value"], {"idx": 0}, "2026-12-09T12:00:00Z")


@unittest.skipUnless(FLINT, "python-flint absent")
class TestCommandLine(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "rigorous_levels.record", *args], capture_output=True, text=True,
                              timeout=300)

    def test_make_append_check(self):
        spec, led = os.path.join(self.d, "spec.json"), os.path.join(self.d, "ledger.jsonl")
        for name in ("guaranteed_levels", "mathieu_value"):
            with open(spec, "w", encoding="utf-8") as f:
                json.dump({"computation": name, "input": SPECS[name]}, f)
            r = self.run_cli("make", spec, "--append", led)
            self.assertEqual(r.returncode, 0, r.stderr)
        r = self.run_cli("check", led)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([json.loads(x)["verdict"] for x in r.stdout.splitlines()], ["REPRODUCED"] * 2)
        with open(led, encoding="utf-8") as f:
            lines = f.read().splitlines()
        e = json.loads(lines[1])
        e["data"]["result"]["interval"] = ["1.0e+6", "2.0e+6"]
        e["self_hash"] = _sha(e)
        bad = os.path.join(self.d, "bad.jsonl")
        with open(bad, "w", encoding="utf-8") as f:
            f.write(lines[0] + "\n" + json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n")
        r = self.run_cli("check", bad)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn('"verdict": "CONTRADICTED"', r.stdout)
        r = self.run_cli("make", spec, "--append", led)                 # appends after the last entry
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("appended entry 2", r.stdout)
        one = os.path.join(self.d, "one.json")
        r = self.run_cli("make", spec)
        with open(one, "w", encoding="utf-8") as f:
            f.write(r.stdout)
        self.assertEqual(self.run_cli("check", one).returncode, 0)
        for content in ("{}", "not json", '{"computation": "guaranteed_levels"}'):
            with open(one, "w", encoding="utf-8") as f:
                f.write(content)
            r = self.run_cli("check", one)
            self.assertEqual(r.returncode, 2, content)
            self.assertTrue(r.stderr.startswith("refused: "), r.stderr)
        self.assertEqual(self.run_cli("check", os.path.join(self.d, "missing")).returncode, 2)
        self.assertNotEqual(self.run_cli("chec", one).returncode, 0)
        r = self.run_cli("make", spec, "--app", led)                                    # no abbreviations
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("unrecognized arguments: --app", r.stderr)
        with open(os.path.join(self.d, "spec2.json"), "w", encoding="utf-8") as f:
            json.dump({"computation": name, "input": SPECS[name], "note": "x"}, f)
        r = self.run_cli("make", os.path.join(self.d, "spec2.json"))
        self.assertEqual((r.returncode, r.stdout), (2, ""), r.stderr)    # an unknown key of the spec
        e = json.loads(lines[1])
        e["data"]["result"]["interval"][0] = "-9.0e+3"                    # widened: NOT_REPRODUCED is exit 1 too
        e["self_hash"] = _sha(e)
        with open(bad, "w", encoding="utf-8") as f:
            f.write(lines[0] + "\n" + json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n")
        r = self.run_cli("check", bad)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertEqual([json.loads(x)["verdict"] for x in r.stdout.splitlines()], ["REPRODUCED", "NOT_REPRODUCED"])
        r = self.run_cli("make", spec, "--append", led, "--append", os.path.join(self.d, "other.jsonl"))
        self.assertEqual(r.returncode, 2)                                # an option given twice: refused, not the last one
        self.assertIn("more than once", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.d, "other.jsonl")))
        r = self.run_cli("make", spec, "--append", "")                   # an empty path is not "print the record"
        self.assertEqual((r.returncode, r.stdout), (2, ""), r.stderr)
        self.assertIn("--append: expected a path", r.stderr)             # refused by the option, before any file

    def test_declared_version_never_breaks_the_output(self):
        """A record whose producer.version is a lone surrogate (valid JSON as an escape) was REPRODUCED and then
        `check` fell in print with UnicodeEncodeError: exit 1, the code of NOT_REPRODUCED. A non-ASCII version did the
        same where stdout is not UTF-8. Now the form refuses both; another version is named, in ASCII."""
        spec, one = os.path.join(self.d, "spec.json"), os.path.join(self.d, "one.json")
        with open(spec, "w", encoding="utf-8") as f:
            json.dump({"computation": "mathieu_value", "input": SPECS["mathieu_value"]}, f)
        rec = json.loads(self.run_cli("make", spec).stdout)
        for version, rc in (("\ud800", 2), ("0.5.0\u2192x", 2), ("0.4.0", 0)):
            rec["producer"]["version"] = version
            with open(one, "w", encoding="ascii") as f:
                json.dump(rec, f)
            r = subprocess.run([sys.executable, "-m", "rigorous_levels.record", "check", one], capture_output=True,
                               timeout=300, env=dict(os.environ, PYTHONIOENCODING="ascii"))
            self.assertEqual(r.returncode, rc, r.stderr)
            self.assertNotIn(b"Traceback", r.stderr)
        self.assertIn(b'"verdict": "REPRODUCED", "reasons": ["produced by 0.4.0, recomputed with ', r.stdout)

    def test_two_appends_at_once(self):
        """Two `make --append` at the same time read the same last entry and wrote the same idx: both exit 0, and the
        ledger refused by every later check (2 ledgers of 8 with 6 processes, review 2026-12-09). The ledger is now
        read, checked and extended under the writers' lock."""
        from rigorous_levels import record as R
        spec, led = os.path.join(self.d, "spec.json"), os.path.join(self.d, "ledger.jsonl")
        with open(spec, "w", encoding="utf-8") as f:
            json.dump({"computation": "mathieu_value", "input": SPECS["mathieu_value"]}, f)
        with R._writers_lock(os.path.join(self.d, "x", "..", ".", "ledger.jsonl")) as lock:    # one lock per real file,
            self.assertEqual(lock, os.path.realpath(led) + ".scrittori.lock")                  # however it is named
            with self.assertRaisesRegex(R.RecordRefused, "writers' lock was not taken in 0.2 s"):
                with R._writers_lock(led, 0.2):
                    self.fail("two writers inside")
        with R._writers_lock(led, 0.2):                                  # released on exit
            pass
        inside, t0 = threading.Event(), []

        def writer():
            with R._writers_lock(led):
                t0.append(time.monotonic())
                inside.set()
                time.sleep(0.5)

        th = threading.Thread(target=writer)
        th.start()
        self.assertTrue(inside.wait(30))
        with R._writers_lock(led, 30):                                   # a second writer waits for the first
            self.assertGreater(time.monotonic() - t0[0], 0.4)
        th.join()
        seen, real_read, real_entry = [], R._read_file, R.ledger_entry

        def held(what):
            try:
                with R._writers_lock(led, 0):
                    seen.append((what, "not locked"))
            except R.RecordRefused:
                seen.append((what, "locked"))

        def read(path, limit):
            if path == led:
                held("read")
            return real_read(path, limit)

        def entry(*a, **k):
            held("entry")
            return real_entry(*a, **k)

        with unittest.mock.patch.object(R, "_read_file", read), unittest.mock.patch.object(R, "ledger_entry", entry), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual([R.main(["make", spec, "--append", led]) for _ in range(2)], [0, 0])
        self.assertEqual(seen, [("entry", "locked"), ("read", "locked"), ("entry", "locked")])
        with open(led, "rb") as f:
            size = f.seek(0, 2)
        with R._writers_lock(led, 0.2):                                  # and main released it
            pass
        ps = [subprocess.Popen([sys.executable, "-m", "rigorous_levels.record", "make", spec, "--append", led],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(6)]
        outs = [p.communicate(timeout=300) + (p.returncode,) for p in ps]
        self.assertEqual([o[2] for o in outs], [0] * 6, outs)
        self.assertEqual(sorted(o[0].split()[2] for o in outs), list("234567"))     # "appended entry N": each its own
        with open(led, "rb") as f:
            data = f.read()
        self.assertGreater(len(data), size)
        self.assertEqual([e["idx"] for e in R.read_ledger(data)], list(range(8)))
        self.assertEqual(self.run_cli("check", led).returncode, 0)

    def test_append_after_a_last_line_without_newline(self):
        """A ledger whose last line has no newline is valid (check: 0); the appended entry must not be glued to it
        (up to the first 0.5.0 draft the ledger was unreadable after the append)."""
        spec, led = os.path.join(self.d, "spec.json"), os.path.join(self.d, "ledger.jsonl")
        with open(spec, "w", encoding="utf-8") as f:
            json.dump({"computation": "mathieu_value", "input": SPECS["mathieu_value"]}, f)
        for _ in range(2):
            self.assertEqual(self.run_cli("make", spec, "--append", led).returncode, 0)
        with open(led, "rb") as f:
            data = f.read()
        self.assertTrue(data.endswith(b"}\n"))
        with open(led, "wb") as f:
            f.write(data[:-1])
        self.assertEqual(self.run_cli("check", led).returncode, 0)
        r = self.run_cli("make", spec, "--append", led)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("appended entry 2", r.stdout)
        with open(led, "rb") as f:
            data = f.read()
        self.assertEqual((data.count(b"\n"), len(self.R_ledger(data))), (3, 3))
        self.assertEqual(self.run_cli("check", led).returncode, 0)

    @staticmethod
    def R_ledger(data):
        from rigorous_levels import record
        return record.read_ledger(data)


@unittest.skipUnless(FLINT and PQ_SCITT, "python-flint or pq-scitt absent")
class TestPqScitt(unittest.TestCase):
    """C1, C2 of the preregistration: pq-scitt verifies the ledger and signs it with ML-DSA-65."""

    @staticmethod
    def pq(*args):
        return subprocess.run([sys.executable, "-m", "pq_scitt", *args], capture_output=True, text=True, timeout=300)

    def ledger(self):
        from rigorous_levels import record as R
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        led = os.path.join(d, "ledger.jsonl")
        prev, lines = None, []
        for name in ("guaranteed_levels", "mathieu_value", "guaranteed_fluxonium_levels"):
            prev = R.ledger_entry(R.make_record(name, copy.deepcopy(SPECS[name])), prev, "2026-12-09T12:00:00Z")
            lines.append(json.dumps(prev, sort_keys=True, separators=(",", ":")))
        with open(led, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        return d, led, lines

    def export(self, d, led):
        out = os.path.join(d, "export")
        r = self.pq("export", led, out, "--nome", "rl", "--payload", "chiaro", "--effimere", "--alg", "-49")
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(out, "manifest.json"), encoding="utf-8") as f:
            keys = json.load(f)["chiavi_pubbliche_da_confrontare_fuori_banda"]
        ts, pol = keys["ts"], keys["politica"]
        self.assertEqual((ts[0], len(ts[1])), (-49, 2 * 1952))           # ML-DSA-65 public key
        return out, ["--alg", "-49", "--ts-pub", ts[1], "--politica-pub", pol[1]]

    def test_verify_export_tamper(self):
        pq = self.pq
        d, led, lines = self.ledger()
        r = pq("verify-ledger", led)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(json.loads(r.stdout)["verdict"], "PASS")
        bad = os.path.join(d, "bad.jsonl")
        with open(bad, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines).replace('"state":"GUARANTEED"', '"state":"WIDE"', 1) + "\n")
        r = pq("verify-ledger", bad)
        self.assertNotEqual(r.returncode, 0)
        out, keys = self.export(d, led)
        args = ["verify", out, *keys]
        r = pq(*args)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        leaf = os.path.join(out, "ts_000002.cose")
        with open(leaf, "rb") as f:
            b = bytearray(f.read())
        b[len(b) // 2] ^= 1
        with open(leaf, "wb") as f:
            f.write(b)
        r = pq(*args)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("REFUSED", r.stdout + r.stderr)

    @unittest.skipUnless(shutil.which("openssl"), "openssl absent")
    def test_time_stamp(self):
        # an RFC 3161 token of a TSA made here (no network): required once the verifier names the TSA's root
        # (a comment, not a docstring: with a docstring `unittest -v` writes "ok" on another line, and ci.yml reads that line)
        d, led, _ = self.ledger()
        out, keys = self.export(d, led)

        def path(name):
            return os.path.join(d, name)

        def ssl(*args):
            r = subprocess.run(["openssl", *args], capture_output=True, text=True, timeout=120, cwd=d)
            self.assertEqual(r.returncode, 0, r.stderr)
        with open(path("tsa.cnf"), "w", encoding="utf-8", newline="\n") as f:
            f.write("[req]\ndistinguished_name=dn\nprompt=no\n[dn]\nCN=test\n"
                    "[ca]\nbasicConstraints=critical,CA:true\nkeyUsage=critical,keyCertSign\n"
                    "[tsa_cert]\nextendedKeyUsage=critical,timeStamping\n"
                    "[tsa]\ndefault_tsa=t\n[t]\nserial=serial\ndefault_policy=1.2.3.4\ndigests=sha512\n"
                    "signer_digest=sha256\ness_cert_id_alg=sha256\n")
        for ca in ("ca", "other"):
            ssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", ca + ".key", "-out", ca + ".pem", "-days", "2",
                "-subj", "/CN=" + ca, "-config", "tsa.cnf", "-extensions", "ca")
        ssl("req", "-new", "-newkey", "rsa:2048", "-nodes", "-keyout", "tsa.key", "-out", "tsa.csr", "-subj", "/CN=tsa",
            "-config", "tsa.cnf")
        ssl("x509", "-req", "-in", "tsa.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-set_serial", "2", "-days", "1",
            "-out", "tsa.pem", "-extfile", "tsa.cnf", "-extensions", "tsa_cert")
        r = self.pq("timestamp", "request", out, path("request.tsq"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        ssl("ts", "-reply", "-queryfile", "request.tsq", "-signer", "tsa.pem", "-inkey", "tsa.key", "-config", "tsa.cnf",
            "-out", "reply.tsr")
        stamped, root = path("stamped"), ["--tsa-ca", path("ca.pem")]
        r = self.pq("timestamp", "attach", out, path("reply.tsr"), stamped, *root, *keys)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.pq("verify", stamped, *root, *keys)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for folder, ca, reason in ((out, root, "marca_assente"), (stamped, ["--tsa-ca", path("other.pem")], "marca_non_valida")):
            r = self.pq("verify", folder, *ca, *keys)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn(reason, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
