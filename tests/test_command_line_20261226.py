# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""0.6.1: the command lines of `receipt` and `record` are closed. Every option of the parsers that `main` builds is
tried empty, as `--opt=--`, twice and abbreviated: each is a usage error (exit 2) and writes nothing. In 0.6.0 the last
of two `--year` or `--signed-at` won in silence, and `--append=--` or `keygen Ed25519 ""` wrote a file."""
import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from rigorous_levels import receipt, record

RECEIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "receipt_v1_hybrid.json")
VALUES = {"--key": "Ed25519=seed", "--signed-at": "2026-01-01T00:00:00Z", "--trust": "0" * 64, "--year": "2026",
          "--append": "ledger.jsonl"}
REPEATABLE = {"--key", "--trust"}
POSITIONALS = {"sign": ["r.json"], "verify": [RECEIPT], "make": ["s.json"], "check": ["r.json"],
               "keygen": ["Ed25519", "."]}


def parser_of(main):
    """The parser `main` builds, taken at its own call of parse_args."""
    got = []

    def taken(self, *a, **kw):
        got.append(self)
        raise SystemExit(99)
    with mock.patch.object(argparse.ArgumentParser, "parse_args", taken), contextlib.suppress(SystemExit):
        main([])
    return got[0]


def commands(main):
    sub = next(a for a in parser_of(main)._actions if isinstance(a, argparse._SubParsersAction))
    return sub.choices.items()


def run(main, argv):
    """(exit status, standard error, files left) of a call in a new empty folder."""
    err, old = io.StringIO(), os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                try:
                    rc = main(argv)
                except SystemExit as e:
                    rc = e.code
            left = os.listdir(d)
        finally:
            os.chdir(old)
    return rc, err.getvalue(), left


class TestClosedCommandLine(unittest.TestCase):
    def refused(self, main, argv, word):
        rc, err, left = run(main, argv)
        self.assertEqual((rc, left), (2, []), (argv, err))
        self.assertIn(word, err, argv)
        self.assertIn("usage: ", err, argv)

    def options(self):
        seen = set()
        for main in (receipt.main, record.main):
            for cmd, p in commands(main):
                for a in p._actions:
                    for o in a.option_strings:
                        if o.startswith("--") and o != "--help":
                            seen.add(o)
                            yield main, cmd, o, a.nargs != 0
        self.assertEqual(seen, set(VALUES) | {"--recompute"})       # a new option must be added to this test

    def test_empty_values(self):
        for main, cmd, o, takes in self.options():
            if takes:
                for argv in ([o, ""], [o, "  "], [o + "="], [o + "=--"]):
                    with self.subTest(argv=argv):
                        self.refused(main, [cmd, *POSITIONALS[cmd], *argv], o)

    def test_given_twice(self):
        for main, cmd, o, takes in self.options():
            if takes and o not in REPEATABLE:
                with self.subTest(option=o):
                    self.refused(main, [cmd, *POSITIONALS[cmd], o, VALUES[o], o, VALUES[o]], "more than once")

    def test_abbreviated(self):
        for main, cmd, o, takes in self.options():
            for n in range(3, len(o)):
                with self.subTest(option=o[:n]):
                    self.refused(main, [cmd, *POSITIONALS[cmd], o[:n], *([VALUES[o]] if takes else [])], o[:n])

    def test_the_last_year_does_not_win(self):
        self.refused(receipt.main, ["verify", RECEIPT, "--year", "2036", "--year", "2026"], "--year given more than once")

    def test_year_is_four_ascii_digits(self):
        for text in (" 2036", "2036 ", "+2036", "2_036", "02036", "\u0662\u0660\u0663\u0666", "2036.0"):
            with self.subTest(text=text):
                self.refused(receipt.main, ["verify", RECEIPT, "--year", text], "--year")

    def test_keygen_wants_a_folder(self):
        """Refused before a key is made, so also without `cryptography`."""
        for folder in ("", "  "):
            rc, err, left = run(receipt.main, ["keygen", "Ed25519", folder])
            self.assertEqual((rc, left), (2, []), err)
            self.assertIn("folder: expected", err)

    def test_right_calls_still_pass(self):
        """Positive control: the same options, once and with a value."""
        with open(RECEIPT, encoding="utf-8") as f:
            ids = [s["key_id"] for s in json.load(f)["signatures"]]
        argv = ["verify", RECEIPT, "--year", "2036"] + [x for k in ids for x in ("--trust", k)]
        self.assertEqual(run(receipt.main, argv)[0], 0)
        self.assertEqual(run(receipt.main, argv[:-2])[0], 1)        # one of the two keys not named: INVALID


if __name__ == "__main__":
    unittest.main()
