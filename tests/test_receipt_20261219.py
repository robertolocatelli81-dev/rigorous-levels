# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels.receipt (docs/RECEIPT.md, prototype of 2026-12-19): a signed receipt verifies offline with the
standard library; every byte of a signature, every member and every level of the form is attacked (generative); a
signature taken out of a hybrid does not stand alone; the calendar of NIST IR 8547 is applied; a disagreement of the
verifiers is a verdict, never an exception; signing and the command line (with `cryptography`).

tests/data/receipt_v1_*.json were written on 2026-12-19 by sign_receipt with the public TEST seeds bytes(range(32))
(Ed25519) and bytes(range(1, 33)) (ML-DSA-65), signed_at 2026-12-19T00:00:00Z, over a record of guaranteed_levels
(E_C 0.3, E_J 15, n_g 0.25, 3 levels)."""
import copy
import hashlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stderr, redirect_stdout

from rigorous_levels import _ed25519, _mldsa_verify
from rigorous_levels._nucleo import ed25519_order
from rigorous_levels import receipt as R
from rigorous_levels.record import loads

HERE = os.path.dirname(os.path.abspath(__file__))
FLINT = importlib.util.find_spec("flint") is not None


def _has_mldsa():
    from rigorous_levels._nucleo.mldsa import mldsa_private_class
    try:
        return mldsa_private_class(65) is not None
    except ImportError:
        return False


CRYPTO = importlib.util.find_spec("cryptography") is not None and _has_mldsa()
SEED_ED, SEED_ML = bytes(range(32)), bytes(range(1, 33))


def fixture(name):
    with open(os.path.join(HERE, "data", f"receipt_v1_{name}.json"), "rb") as f:
        return loads(f.read())


def refused(test, rec):
    with test.assertRaises(R.ReceiptRefused):
        R.verify_receipt(rec, year=2026)


class TestFixtures(unittest.TestCase):
    def test_hybrid_and_ed25519_verify(self):
        for name, suite in (("hybrid", ["Ed25519", "ML-DSA-65"]), ("ed25519", ["Ed25519"])):
            got = R.verify_receipt(fixture(name), year=2026)
            self.assertEqual(got["verdict"], R.VALID, got)
            self.assertEqual(got["suite"], suite)
            self.assertFalse(got["pinned"])
            self.assertEqual(got["reasons"], [])

    def test_standard_library_alone(self):
        rec = fixture("hybrid")
        with unittest.mock.patch.object(R, "_native", return_value=None):
            got = R.verify_receipt(rec, year=2026)
        self.assertEqual(got["verdict"], R.VALID)
        self.assertEqual([v[1] for v in got["verifiers"]], ["python", "python"])

    def test_pins(self):
        rec = fixture("hybrid")
        ids = [s["key_id"] for s in rec["signatures"]]
        got = R.verify_receipt(rec, trusted=ids, year=2026)
        self.assertEqual((got["verdict"], got["pinned"]), (R.VALID, True))
        got = R.verify_receipt(rec, trusted=ids[:1], year=2026)
        self.assertEqual((got["verdict"], got["pinned"]), (R.INVALID, False))
        self.assertIn(ids[1], got["reasons"][0])
        got = R.verify_receipt(rec, trusted=[], year=2026)
        self.assertEqual(got["verdict"], R.INVALID)
        for bad in ("ab" * 32, [ids[0].upper()], [ids[0][:-1]], [1], [None]):
            with self.assertRaises(R.ReceiptRefused):
                R.verify_receipt(rec, trusted=bad, year=2026)

    def test_key_ids_and_digest(self):
        import hashlib
        rec = fixture("hybrid")
        for s in rec["signatures"]:
            self.assertEqual(s["key_id"], hashlib.sha256(bytes.fromhex(s["public_key"])).hexdigest())
        self.assertEqual(rec["record_sha384"], hashlib.sha384(R.canonical(rec["record"])).hexdigest())
        self.assertTrue(R.message(rec).startswith(b"rigorous-levels-receipt/1\n{"))


class TestTamper(unittest.TestCase):
    def test_every_hex_digit_of_the_signatures(self):
        """Every hex digit of the Ed25519 signature changed, and 300 seeded digits of the ML-DSA one: never VALID."""
        rng = random.Random(20261219)
        rec = fixture("hybrid")
        for i, s in enumerate(rec["signatures"]):
            places = range(len(s["signature"])) if s["alg"] == "Ed25519" else rng.sample(range(len(s["signature"])), 300)
            for p in places:
                bad = copy.deepcopy(rec)
                c = bad["signatures"][i]["signature"][p]
                bad["signatures"][i]["signature"] = (bad["signatures"][i]["signature"][:p] + "0123456789abcdef"[
                    (int(c, 16) + 1 + rng.randrange(15)) % 16] + bad["signatures"][i]["signature"][p + 1:])
                with unittest.mock.patch.object(R, "_native", return_value=None):
                    self.assertEqual(R.verify_receipt(bad, year=2026)["verdict"], R.INVALID, (s["alg"], p))

    def test_record_changed(self):
        rec = fixture("hybrid")
        bad = copy.deepcopy(rec)
        bad["record"]["result"]["intervals"][1][1] = "-6.39446404696097658870711e+0"
        refused(self, bad)                                            # the digest no longer matches
        bad["record_sha384"] = R.record_sha384(bad["record"])
        got = R.verify_receipt(bad, year=2026)
        self.assertEqual(got["verdict"], R.INVALID)
        self.assertEqual(len(got["reasons"]), 2)

    def test_signed_members_changed(self):
        rec = fixture("hybrid")
        for member, value in (("signed_at", "2026-12-19T00:00:01Z"),):
            bad = dict(rec, **{member: value})
            self.assertEqual(R.verify_receipt(bad, year=2026)["verdict"], R.INVALID)

    def test_one_signature_taken_out_of_the_hybrid(self):
        rec = fixture("hybrid")
        for keep in (0, 1):
            alone = dict(rec, suite=[rec["suite"][keep]], signatures=[rec["signatures"][keep]])
            got = R.verify_receipt(alone, year=2026)
            self.assertEqual(got["verdict"], R.INVALID, keep)

    def test_signatures_swapped_between_receipts(self):
        h, e = fixture("hybrid"), fixture("ed25519")
        bad = copy.deepcopy(e)
        bad["signatures"][0] = h["signatures"][0]
        self.assertEqual(R.verify_receipt(bad, year=2026)["verdict"], R.INVALID)


class TestClosedForm(unittest.TestCase):
    """Generative: unknown members at every level, members removed, wrong types and values: all refused."""

    WRONG = [None, True, 0, 1.5, "", "x", [], {}, [1], {"a": 1}]

    def test_unknown_and_missing_members(self):
        rec = fixture("hybrid")
        for path in ([], ["signatures", 0], ["signatures", 1], ["record"], ["record", "producer"], ["record", "input"],
                     ["record", "result"], ["record", "input", "rotor"]):
            bad = copy.deepcopy(rec)
            node = bad
            for p in path:
                node = node[p]
            node["extra"] = 1
            if path[:1] == ["record"]:
                bad["record_sha384"] = R.record_sha384(bad["record"])
            refused(self, bad)
            for k in list(node):
                if k == "extra":
                    continue
                gone = copy.deepcopy(bad)
                n2 = gone
                for p in path:
                    n2 = n2[p]
                del n2["extra"], n2[k]
                if path[:1] == ["record"]:
                    gone["record_sha384"] = R.record_sha384(gone["record"])
                refused(self, gone)

    def test_wrong_values(self):
        rec = fixture("hybrid")
        good = R.verify_receipt(rec, year=2026)
        self.assertEqual(good["verdict"], R.VALID)
        for member in ("format", "registry", "suite", "signed_at", "record", "record_sha384", "signatures"):
            for v in self.WRONG + [rec[member] + "x" if isinstance(rec[member], str) else None]:
                refused(self, dict(rec, **{member: v}))
        for i in range(2):
            for member in ("alg", "public_key", "key_id", "signature"):
                for v in self.WRONG + [rec["signatures"][i][member].upper(), rec["signatures"][i][member] + "0",
                                       rec["signatures"][i][member][:-2]]:
                    if v == rec["signatures"][i][member]:          # "ML-DSA-65".upper() is itself
                        continue
                    bad = copy.deepcopy(rec)
                    bad["signatures"][i][member] = v
                    refused(self, bad)

    def test_reasons_of_the_hex_members(self):
        """Upper-case hex is refused by the grammar, with its own reason (not only by the comparison after it)."""
        rec = fixture("hybrid")
        for member, reason in (("record_sha384", "96 lowercase hex digits"),):
            with self.assertRaises(R.ReceiptRefused) as e:
                R.verify_receipt(dict(rec, **{member: rec[member].upper()}), year=2026)
            self.assertIn(reason, str(e.exception))
        bad = copy.deepcopy(rec)
        bad["signatures"][1]["key_id"] = bad["signatures"][1]["key_id"].upper()
        with self.assertRaises(R.ReceiptRefused) as e:
            R.verify_receipt(bad, year=2026)
        self.assertIn("key_id: expected 64 lowercase hex digits", str(e.exception))
        bad = copy.deepcopy(rec)                    # well formed, but the id of the other key
        bad["signatures"][1]["key_id"] = rec["signatures"][0]["key_id"]
        with self.assertRaises(R.ReceiptRefused) as e:
            R.verify_receipt(bad, year=2026)
        self.assertIn("key_id: not the SHA-256 of the public key", str(e.exception))

    def test_year_bounds(self):
        rec = fixture("hybrid")
        for year in (1970, 9999):
            self.assertEqual(R.verify_receipt(rec, year=year)["calendar"]["year"], year)
        for year in (1969, 10000, True, 2026.0):
            with self.assertRaises(R.ReceiptRefused):
                R.verify_receipt(rec, year=year)
        self.assertIsNone(R.verify_receipt(rec, year=2026)["recomputed"])      # recomputed only when asked

    def test_files_read_with_a_limit(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f")
            for data, limit, ok in ((b"x" * 10, 10, True), (b"x" * 11, 10, False), (b"", 0, True), (b"x", 0, False)):
                with open(p, "wb") as f:
                    f.write(data)
                if ok:
                    self.assertEqual(R._read(p, limit), data)
                else:
                    with self.assertRaises(R.ReceiptRefused):
                        R._read(p, limit)
            for data, ok in ((b"ab" * 32, True), (b"ab" * 32 + b"\n", True), (b"AB" * 32, False),
                             (b"ab" * 32 + b"\n\n", False), (b"ab" * 32 + b"\r\n", False), (b"ab" * 31, False),
                             (b" " + b"ab" * 32, False), (b"ab" * 33, False)):
                with open(p, "wb") as f:
                    f.write(data)
                if ok:
                    self.assertEqual(R.read_seed(p), b"\xab" * 32)
                else:
                    with self.assertRaises(R.ReceiptRefused, msg=data):
                        R.read_seed(p)

    def test_suites_outside_the_list(self):
        rec = fixture("hybrid")
        for suite in (["ML-DSA-65", "Ed25519"], ["Ed25519", "Ed25519"], [], ["ed25519"], ["Ed448"], ["ML-DSA-87"],
                      ["Ed25519", "ML-DSA-65", "ML-DSA-65"], "Ed25519", ["RS256"]):
            refused(self, dict(rec, suite=suite))
        swapped = dict(rec, suite=["ML-DSA-65", "Ed25519"], signatures=rec["signatures"][::-1])
        refused(self, swapped)

    def test_dates(self):
        rec = fixture("ed25519")
        for ts in ("2026-02-30T00:00:00Z", "2026-12-19T24:00:00Z", "2026-12-19 00:00:00Z", "2026-12-19T00:00:00",
                   "2026-12-19T00:00:00+00:00", "２026-12-19T00:00:00Z", "2026-12-19T00:00:00Z\n"):
            refused(self, dict(rec, signed_at=ts))

    def test_strict_json(self):
        with open(os.path.join(HERE, "data", "receipt_v1_ed25519.json")) as f:
            text = f.read()
        for bad in (text.replace('"format"', '"format": "x", "format"', 1), text.replace("{", "[" * 40 + "{", 1),
                    text[:-3], text + "x", "NaN"):
            with self.assertRaises(Exception):
                R.read_receipt(loads(bad))

    def test_year(self):
        rec = fixture("ed25519")
        for y in (1969, 10000, "2026", 2026.0, True, -1):
            with self.assertRaises(R.ReceiptRefused):
                R.verify_receipt(rec, year=y)


class TestCalendar(unittest.TestCase):
    def test_ed25519_alone(self):
        rec = fixture("ed25519")
        for year, status, verdict in ((2026, "acceptable", R.VALID), (2030, "acceptable", R.VALID),
                                      (2031, "deprecated", R.VALID), (2035, "deprecated", R.VALID),
                                      (2036, "disallowed", R.INVALID), (2046, "disallowed", R.INVALID)):
            got = R.verify_receipt(rec, year=year)
            self.assertEqual((got["calendar"]["status"], got["verdict"]), (status, verdict), year)
            self.assertEqual(got["calendar"]["allowed_until"], 2035)

    def test_hybrid_holds(self):
        rec = fixture("hybrid")
        for year in (2026, 2031, 2036, 2046, 9999):
            got = R.verify_receipt(rec, year=year)
            self.assertEqual((got["calendar"]["status"], got["verdict"], got["calendar"]["allowed_until"]),
                             ("acceptable", R.VALID, None), year)

    def test_suite_status(self):
        self.assertEqual(R.suite_status(["Ed25519", "ML-DSA-65"], 2040), ("acceptable", None))
        self.assertEqual(R.suite_status(["ML-DSA-65"], 2040), ("acceptable", None))
        self.assertEqual(R.suite_status(["Ed25519"], 2036), ("disallowed", 2035))


class TestDisagreement(unittest.TestCase):
    def test_a_disagreement_is_invalid_not_an_exception(self):
        rec = fixture("hybrid")
        for answer in (False, True):
            with unittest.mock.patch.object(R, "_native", return_value=answer):
                got = R.verify_receipt(rec, year=2026)
            if answer:
                self.assertEqual(got["verdict"], R.VALID)
            else:
                self.assertEqual(got["verdict"], R.INVALID)
                self.assertTrue(all("disagree" in r for r in got["reasons"]), got["reasons"])
        bad = copy.deepcopy(rec)
        bad["signatures"][0]["signature"] = "00" * 64
        with unittest.mock.patch.object(R, "_native", return_value=True):
            got = R.verify_receipt(bad, year=2026)
        self.assertEqual(got["verdict"], R.INVALID)
        self.assertIn("disagree", got["reasons"][0])


@unittest.skipUnless(importlib.util.find_spec("cryptography"), "cryptography absent: CI installs it (requirements/ci.txt)")
class TestEd25519AgainstCryptography(unittest.TestCase):
    def test_random_keys_and_messages(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        rng = random.Random(19122026)
        for _ in range(60):
            sk = Ed25519PrivateKey.from_private_bytes(rng.randbytes(32))
            pk = sk.public_key().public_bytes_raw()
            msg = rng.randbytes(rng.randrange(0, 200))
            sig = sk.sign(msg)
            self.assertTrue(_ed25519.verify(pk, msg, sig))
            self.assertFalse(_ed25519.verify(pk, msg + b"\0", sig))
            s = int.from_bytes(sig[32:], "little") + _ed25519.L      # S + L: same equation, not canonical
            if s < 2 ** 256:
                self.assertFalse(_ed25519.verify(pk, msg, sig[:32] + s.to_bytes(32, "little")))
            self.assertFalse(_ed25519.verify(pk[:31], msg, sig))
        with self.assertRaises(TypeError):
            _ed25519.verify("00" * 32, b"", bytes(64))

    def test_both_verifiers_reject_a_bad_ed25519_signature(self):
        """A bad Ed25519 signature: cryptography answers False (asked, not absent) and agrees with this package."""
        bad = fixture("ed25519")
        sig = bad["signatures"][0]["signature"]
        bad["signatures"][0]["signature"] = ("0" if sig[0] != "0" else "1") + sig[1:]
        pk, sig_b = bytes.fromhex(bad["signatures"][0]["public_key"]), bytes.fromhex(bad["signatures"][0]["signature"])
        self.assertIs(R._native("Ed25519", pk, R.message(bad), sig_b), False)
        got = R.verify_receipt(bad, year=2026)
        r_why = ed25519_order.r_problem(sig_b)                 # 0.6.0: an R that is not a point is named as well
        self.assertEqual((got["verdict"], got["verifiers"], got["reasons"]),
                         (R.INVALID, [["Ed25519", "python+cryptography"]],
                          ["Ed25519: signature invalid"] + ([f"Ed25519: {R._WHY[r_why]}"] if r_why else [])))


@unittest.skipUnless(CRYPTO, "cryptography with ML-DSA absent: CI installs it (requirements/ci.txt)")
class TestSign(unittest.TestCase):
    def record(self):
        return fixture("hybrid")["record"]

    def test_sign_and_verify(self):
        for seeds, suite in (({"Ed25519": SEED_ED, "ML-DSA-65": SEED_ML}, ["Ed25519", "ML-DSA-65"]),
                             ({"ML-DSA-65": SEED_ML}, ["ML-DSA-65"]), ({"Ed25519": SEED_ED}, ["Ed25519"])):
            rec = R.sign_receipt(self.record(), seeds, "2026-12-19T08:00:00Z")
            self.assertEqual(rec["suite"], suite)
            got = R.verify_receipt(rec, year=2026)
            self.assertEqual(got["verdict"], R.VALID)
            self.assertTrue(all(v[1] == "python+cryptography" for v in got["verifiers"]))
        self.assertEqual([s["key_id"] for s in rec["signatures"]], [fixture("ed25519")["signatures"][0]["key_id"]])

    def test_ml_dsa_stdlib_against_cryptography(self):
        from rigorous_levels._nucleo.mldsa import mldsa_private_class
        rng = random.Random(1912)
        cls = mldsa_private_class(65)
        for _ in range(4):
            sk = cls.from_seed_bytes(rng.randbytes(32))
            pk, msg = sk.public_key().public_bytes_raw(), rng.randbytes(rng.randrange(1, 100))
            sig = sk.sign(msg)
            self.assertTrue(_mldsa_verify.verify(65, pk, msg, sig))
            self.assertFalse(_mldsa_verify.verify(65, pk, msg[:-1], sig))

    def test_refusals(self):
        rec = self.record()
        for seeds, kw in (({}, {}), ({"Ed25519": SEED_ED[:31]}, {}), ({"Ed448": SEED_ED}, {}),
                          ({"Ed25519": SEED_ED}, {"suite": ["ML-DSA-65"]}),
                          ({"Ed25519": SEED_ED, "ML-DSA-65": SEED_ML}, {"suite": ["ML-DSA-65", "Ed25519"]}),
                          ({"Ed25519": "00" * 32}, {}), ({"Ed25519": SEED_ED}, {"signed_at": "2036-01-01T00:00:00Z"}),
                          ({"Ed25519": SEED_ED}, {"signed_at": "2026-02-30T00:00:00Z"})):
            with self.assertRaises(R.ReceiptRefused, msg=(seeds.keys(), kw)):
                R.sign_receipt(rec, seeds, **kw)
        with self.assertRaises(R.ReceiptRefused):
            R.sign_receipt(dict(rec, extra=1), {"Ed25519": SEED_ED})
        now = R.sign_receipt(rec, {"Ed25519": SEED_ED})                     # signed_at omitted: the clock, in UTC
        self.assertRegex(now["signed_at"], r"^20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
        self.assertEqual(R.verify_receipt(now, year=int(now["signed_at"][:4]))["verdict"], R.VALID)
        with unittest.mock.patch.object(R, "_ours", return_value=False), self.assertRaises(RuntimeError) as e:
            R.sign_receipt(rec, {"Ed25519": SEED_ED}, "2026-12-19T00:00:00Z")      # never printed unread
        self.assertIn("signature made does not verify here", str(e.exception))
        with unittest.mock.patch.object(R, "verify_receipt", return_value={"verdict": R.INVALID, "reasons": ["x"]}), \
                self.assertRaises(RuntimeError) as e:
            R.sign_receipt(rec, {"Ed25519": SEED_ED}, "2026-12-19T00:00:00Z")
        self.assertIn("the receipt made does not verify", str(e.exception))
        import rigorous_levels._nucleo.mldsa as nm
        with unittest.mock.patch.object(nm, "mldsa_private_class", return_value=None), \
                self.assertRaises(R.ReceiptRefused) as e:
            R.sign_receipt(rec, {"ML-DSA-65": SEED_ML}, "2026-12-19T00:00:00Z")
        self.assertIn("needs the `cryptography` package", str(e.exception))
        with tempfile.TemporaryDirectory() as d:
            for alg in ("Ed448", "ed25519", "", None):
                with self.assertRaises(R.ReceiptRefused):
                    R.keygen(alg, d)
            self.assertEqual(os.listdir(d), [])
        for seeds in ({}, None, 5, ["Ed25519"], "Ed25519"):       # not a mapping of seeds: refused at once, by its name
            with self.assertRaises(R.ReceiptRefused) as e:
                R.sign_receipt(rec, seeds)
            self.assertIn("seeds:", str(e.exception))
        ok = R.sign_receipt(rec, {"Ed25519": SEED_ED, "ML-DSA-65": SEED_ML}, "2036-01-01T00:00:00Z")
        self.assertEqual(R.verify_receipt(ok, year=2036)["verdict"], R.VALID)


@unittest.skipUnless(CRYPTO, "cryptography with ML-DSA absent: CI installs it (requirements/ci.txt)")
class TestCommandLine(unittest.TestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = R.main(list(argv))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_keygen_sign_verify(self):
        with tempfile.TemporaryDirectory() as d:
            code, out, _ = self.run_main("keygen", "Ed25519", d)
            self.assertEqual(code, 0)
            ed = json.loads(out)
            code, out, _ = self.run_main("keygen", "ML-DSA-65", d)
            ml = json.loads(out)
            for k in (ed, ml):
                if os.name == "posix":
                    self.assertEqual(os.stat(k["seed_file"]).st_mode & 0o777, 0o600)
                with open(k["seed_file"], "rb") as f:
                    self.assertRegex(f.read(), rb"\A[0-9a-f]{64}\n\Z")
            recf = os.path.join(d, "record.json")
            with open(recf, "w") as f:
                json.dump(self.record(), f)
            code, out, err = self.run_main("sign", recf, "--key", "Ed25519=" + ed["seed_file"], "--key",
                                           "ML-DSA-65=" + ml["seed_file"], "--signed-at", "2026-12-19T09:00:00Z")
            self.assertEqual(code, 0, err)
            rf = os.path.join(d, "receipt.json")
            with open(rf, "w") as f:
                f.write(out)
            code, out, _ = self.run_main("verify", rf, "--year", "2030")
            self.assertEqual((code, json.loads(out)["verdict"]), (0, R.VALID))
            code, out, _ = self.run_main("verify", rf, "--trust", ed["key_id"], "--trust", ml["key_id"])
            self.assertEqual((code, json.loads(out)["pinned"]), (0, True))
            code, out, _ = self.run_main("verify", rf, "--trust", ed["key_id"])
            self.assertEqual((code, json.loads(out)["verdict"]), (1, R.INVALID))
            code, _, err = self.run_main("verify", os.path.join(d, "missing.json"))
            self.assertEqual(code, 2)
            with open(rf, "a") as f:
                f.write("x")
            self.assertEqual(self.run_main("verify", rf)[0], 2)
            for bad in (["--key", "Ed25519"], ["--key", "Ed448=" + ed["seed_file"]],
                        ["--key", "Ed25519=" + ed["seed_file"], "--key", "Ed25519=" + ed["seed_file"]],
                        ["--key", "Ed25519=" + recf]):
                code, _, err = self.run_main("sign", recf, *bad)
                self.assertEqual(code, 2, bad)
                if bad[-1] != "Ed25519=" + recf:                 # refused by the form of --key, not by a file read
                    self.assertIn("expected ALG=SEEDFILE", err, bad)
            self.assertNotEqual(self.run_main("verify")[0], 0)

    def record(self):
        return fixture("hybrid")["record"]

    @unittest.skipUnless(FLINT, "python-flint absent")
    def test_recompute(self):
        with tempfile.TemporaryDirectory() as d:
            rf = os.path.join(d, "receipt.json")
            with open(rf, "w") as f:
                json.dump(fixture("hybrid"), f)
            code, out, _ = self.run_main("verify", rf, "--recompute")
            got = json.loads(out)
            self.assertEqual(got["recomputed"]["verdict"], "REPRODUCED")
            self.assertEqual(code, 0)

    def test_module_entry_point(self):
        p = subprocess.run([sys.executable, "-m", "rigorous_levels.receipt", "verify",
                            os.path.join(HERE, "data", "receipt_v1_ed25519.json"), "--year", "2036"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn("disallowed", p.stdout)


# the 8 points of small order of edwards25519 (encodings with x >= 0 and their negatives where they differ)
TORSION = ("01" + "00" * 31, "ec" + "ff" * 30 + "7f", "00" * 31 + "80", "00" * 32,
           "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
           "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
           "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
           "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85")


# not points (RFC 8032 5.1.3): x = 0 with the sign bit set (the neutral point, the point of order 2), y = p
NOT_POINTS = ("01" + "00" * 30 + "80", "ec" + "ff" * 31, "ed" + "ff" * 30 + "7f")


def _encode(pt):
    x, y, z, _ = pt
    zi = pow(z, _ed25519.P - 2, _ed25519.P)
    x, y = x * zi % _ed25519.P, y * zi % _ed25519.P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


class TestNemesis20261219(unittest.TestCase):
    """NEMESIS 2026-12-19: a key of small order signs every message; a FIFO blocked the command line."""

    def test_identity_key_forges_nothing(self):
        rec = fixture("ed25519")
        a, s = bytes.fromhex(TORSION[0]), 987654321           # no secret key: R = [s]B fits every message under A = 0
        sig = _encode(_ed25519._mul(s, _ed25519.G)) + s.to_bytes(32, "little")
        self.assertTrue(_ed25519.verify(a, b"any message", sig))          # RFC 8032 accepts it: the receipt must not
        rec["signatures"][0].update(public_key=a.hex(), key_id=hashlib.sha256(a).hexdigest(), signature=sig.hex())
        with self.assertRaisesRegex(R.ReceiptRefused, r"^signatures\[0\]\.public_key: a point of small order"):
            R.verify_receipt(rec, year=2026)

    def test_every_point_of_small_order(self):
        """0.6.0: the check is omega-nucleo-comune 0.7.0 ed25519_order (in _nucleo/): the eight points of small order
        are refused as such; the two encodings of x = 0 with the sign bit and a y >= p are not points (RFC 8032 5.1.3)
        and are refused as not points (until 0.6.0 they reached the equation: INVALID, not refused)."""
        decoded = 0
        for h in TORSION + NOT_POINTS:
            a = bytes.fromhex(h)
            rec = fixture("ed25519")
            rec["signatures"][0].update(public_key=h, key_id=hashlib.sha256(a).hexdigest())
            if _ed25519._decompress(a) is None:
                self.assertEqual(ed25519_order.key_problem(a), "key_not_decodable", h)
                with self.assertRaisesRegex(R.ReceiptRefused, r"public_key: not a point"):
                    R.verify_receipt(rec, year=2026)
                continue
            decoded += 1
            self.assertEqual(ed25519_order.key_problem(a), "small_order_key", h)
            with self.assertRaisesRegex(R.ReceiptRefused, "small order"):
                R.verify_receipt(rec, year=2026)
        self.assertEqual(decoded, len(TORSION))
        rng = random.Random(20261219)
        for _ in range(20):                                    # points of large order are not refused
            p = _ed25519._mul(rng.randrange(1, _ed25519.L), _ed25519.G)
            self.assertIsNone(ed25519_order.key_problem(_encode(p)))
        for name in ("ed25519", "hybrid"):
            self.assertEqual(R.verify_receipt(fixture(name), year=2026)["verdict"], R.VALID)

    def test_mixed_order_key_and_small_order_r(self):
        """0.6.0 (nucleo 0.7.0): a key of mixed order (a key plus a point of order 8) is refused with the form; an R
        of small order makes the receipt INVALID with its reason; until 0.6.0 the receipt saw only keys of small
        order."""
        rec = fixture("ed25519")
        pk = bytes.fromhex(rec["signatures"][0]["public_key"])
        t8 = ed25519_order.decode(bytes.fromhex(TORSION[4]))           # a point of order 8
        mixed = ed25519_order.encode(ed25519_order.add(ed25519_order.decode(pk), t8))
        bad = fixture("ed25519")
        bad["signatures"][0].update(public_key=mixed.hex(), key_id=hashlib.sha256(mixed).hexdigest())
        with self.assertRaisesRegex(R.ReceiptRefused, r"^signatures\[0\]\.public_key: a point of mixed order"):
            R.verify_receipt(bad, year=2026)
        sig = bytes.fromhex(rec["signatures"][0]["signature"])
        bad = fixture("ed25519")
        bad["signatures"][0]["signature"] = (bytes.fromhex(TORSION[0]) + sig[32:]).hex()
        got = R.verify_receipt(bad, year=2026)                        # a signature, not the form: INVALID with its reason
        self.assertEqual(got["verdict"], R.INVALID)
        self.assertIn("Ed25519: R is a point of small order", got["reasons"])

    def test_small_order_r_with_a_true_equation(self):
        """R = the neutral point and S = k*a under the good key of the fixture: the cofactorless equation holds (this
        package and, when installed, cryptography accept the signature), and the receipt is INVALID by the R alone."""
        rec = fixture("ed25519")
        h = hashlib.sha512(SEED_ED).digest()
        a = (int.from_bytes(h[:32], "little") & ((1 << 254) - 8)) | (1 << 254)
        pk = bytes.fromhex(rec["signatures"][0]["public_key"])
        self.assertEqual(_encode(_ed25519._mul(a, _ed25519.G)), pk)          # the fixture's key is SEED_ED's
        r_enc, msg = bytes.fromhex(TORSION[0]), R.message(rec)
        k = int.from_bytes(hashlib.sha512(r_enc + pk + msg).digest(), "little") % _ed25519.L
        sig = r_enc + (k * a % _ed25519.L).to_bytes(32, "little")
        self.assertTrue(_ed25519.verify(pk, msg, sig))
        self.assertIn(R._native("Ed25519", pk, msg, sig), (True, None))
        rec["signatures"][0]["signature"] = sig.hex()
        got = R.verify_receipt(rec, year=2026)
        self.assertEqual((got["verdict"], got["reasons"]), (R.INVALID, ["Ed25519: R is a point of small order"]))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "no FIFO on this system (Windows named pipes: not covered here)")
    def test_fifo_and_devices_refused_at_once(self):
        with tempfile.TemporaryDirectory() as d:
            fifo = os.path.join(d, "fifo")
            os.mkfifo(fifo)
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(R.__file__))]
                                                              + [x for x in [os.environ.get("PYTHONPATH")] if x]))
            for args in (["-m", "rigorous_levels.receipt", "verify", fifo],
                         ["-m", "rigorous_levels.receipt", "sign", fifo, "--key", "Ed25519=" + fifo],
                         ["-m", "rigorous_levels.record", "check", fifo]):
                p = subprocess.run([sys.executable, "-B"] + args, capture_output=True, text=True, timeout=60, env=env)
                self.assertEqual(p.returncode, 2, (args, p.stdout, p.stderr))
                self.assertIn("not a regular file", p.stderr, args)
            for bad in (d, os.devnull):
                with self.assertRaisesRegex(R.ReceiptRefused, "not a regular file"):
                    R._read(bad, 10)

    def test_a_file_that_grows_while_read_is_refused(self):
        real = os.fstat

        def smaller(fd):
            st = list(real(fd))
            st[6] -= 5                                         # st_size: the file grew by 5 bytes after fstat
            return os.stat_result(st)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f")
            with open(p, "wb") as f:
                f.write(b"x" * 20)
            self.assertEqual(R._read(p, 20), b"x" * 20)
            with unittest.mock.patch.object(os, "fstat", smaller), \
                    self.assertRaisesRegex(R.ReceiptRefused, "changed while being read"):
                R._read(p, 100)

    def test_keygen_closes_its_descriptor_when_fdopen_fails(self):
        from rigorous_levels._nucleo import files
        got = []
        real = files.create_private

        def spy(*a, **k):
            fd, path = real(*a, **k)
            got.append(fd)
            return fd, path
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(files, "create_private", spy), \
                unittest.mock.patch.object(R, "_private", lambda alg, seed: None), \
                unittest.mock.patch.object(R, "_raw_public", lambda key: b"\x00" * 32), \
                unittest.mock.patch.object(R.os, "fdopen", side_effect=OSError("no wrapper")):
            with self.assertRaises(OSError):
                R.keygen("Ed25519", d)
        self.assertEqual(len(got), 1)
        with self.assertRaises(OSError):
            os.fstat(got[0])                                   # closed: EBADF

class TestNemesisSurvivors20261219(unittest.TestCase):
    """Tests for the mutants that ~/mutanti_diff.py left alive on 9d63c51 (NEMESIS 2026-12-19)."""

    def test_ed25519_lengths_and_types_of_the_answer(self):
        k = bytes.fromhex(fixture("ed25519")["signatures"][0]["public_key"])
        self.assertIs(_ed25519.verify(k[:31], b"", b"\x00" * 64), False)        # False, not None
        self.assertIs(_ed25519.verify(k, b"", b"\x00" * 63), False)
        if CRYPTO:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            key = Ed25519PrivateKey.from_private_bytes(SEED_ED)
            pub = key.public_key().public_bytes_raw()
            for i in range(4000):                               # a signature whose last byte is 0: cut, it must fail
                m = i.to_bytes(4, "little")
                sig = key.sign(m)
                if sig[-1] == 0:
                    self.assertTrue(_ed25519.verify(pub, m, sig))
                    self.assertIs(_ed25519.verify(pub, m, sig[:63]), False)
                    break
            else:
                self.fail("no signature ending in 0 among 4000")

    def test_ed25519_negative_zero_is_not_a_point(self):
        for y in (1, _ed25519.P - 1):                            # x = 0 with the sign bit: refused (RFC 8032 5.1.3)
            self.assertIsNone(_ed25519._decompress((y | (1 << 255)).to_bytes(32, "little")))
            self.assertIsNotNone(_ed25519._decompress(y.to_bytes(32, "little")))

    def test_ed25519_a_point_is_not_its_negative(self):
        g, minus_g = _ed25519.G, ((-_ed25519.G[0]) % _ed25519.P, _ed25519.G[1], 1, (-_ed25519.G[3]) % _ed25519.P)
        self.assertTrue(_ed25519._eq(g, g))
        self.assertFalse(_ed25519._eq(g, minus_g))               # same y, other x
        q = (_ed25519.G[0], (-_ed25519.G[1]) % _ed25519.P, 1, 0)
        self.assertFalse(_ed25519._eq(g, q))                     # same x, other y

    def test_reason_names_the_length(self):
        rec = fixture("ed25519")
        rec["signatures"][0]["public_key"] = rec["signatures"][0]["public_key"][:-2]
        with self.assertRaisesRegex(R.ReceiptRefused, r"public_key: expected 64 lowercase hex digits"):
            R.verify_receipt(rec, year=2026)

    def test_sign_refuses_a_bad_record_before_anything_else(self):
        with self.assertRaisesRegex(R.ReceiptRefused, r"^record: "):
            R.sign_receipt({"not": "a record"}, {})

    def test_command_line_refusals(self):
        run = TestCommandLine.run_main
        code, _, _ = run(self)
        self.assertEqual(code, 2)                                # no subcommand: argparse, not a traceback
        with tempfile.TemporaryDirectory() as d:
            rec = os.path.join(d, "r.json")
            with open(rec, "wb") as f:
                f.write(b"{not json")
            code, _, _ = run(self, "sign", rec)                  # --key is required
            self.assertEqual(code, 2)
            seed = os.path.join(d, "s")
            with open(seed, "wb") as f:
                f.write(SEED_ED.hex().encode() + b"\n")
            code, out, err = run(self, "sign", rec, "--key", "Ed25519=" + seed)
            self.assertEqual((code, out), (2, ""))
            self.assertIn("refused: record: ", err)

    def test_receipt_file_limit_is_two_mib(self):
        body = json.dumps(fixture("hybrid")).encode()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "r.json")
            for size, ok in ((2 << 20, True), ((2 << 20) + 1, False)):
                with open(p, "wb") as f:
                    f.write(body + b" " * (size - len(body)))
                code, _, err = TestCommandLine.run_main(self, "verify", p, "--year", "2026")
                if ok:
                    self.assertEqual(code, 0, err)
                else:
                    self.assertEqual(code, 2)
                    self.assertIn(f"over {2 << 20} bytes", err)


if __name__ == "__main__":
    unittest.main()
