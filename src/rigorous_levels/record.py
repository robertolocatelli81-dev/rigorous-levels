# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels/record.py — a record of a guaranteed computation that anyone can recompute, and the ledger entry
that carries it to a signed transparency log (pq-scitt).

    python -m rigorous_levels.record make SPEC.json [--append LEDGER]   # SPEC = {"computation": …, "input": {…}}
    python -m rigorous_levels.record check FILE                         # a record (JSON) or a ledger (JSONL)

A record ("rigorous-levels-record/1") names one of the guaranteed computations of this package (COMPUTATIONS), its
inputs (floats as their Python repr: exact and reversible), the version that produced it and the result: the
decimal strings of the enclosures (Fractions as "p/q" where the package keeps no strings). `check` refuses anything
outside that closed form, then recomputes with this installed version:

- REPRODUCED      the recomputed result is identical, member for member;
- CONTRADICTED    an enclosure of the record is disjoint from the recomputed one: one of the two is wrong;
- NOT_REPRODUCED  any other difference (a different state, a label proven on one side only, ...), with the
                  reasons; for each enclosure it says whether the record's interval contains the recomputed one.

With any of the three verdicts, when the record names another version of this package or of python-flint than the
installed ones, the first reasons name the two (a REPRODUCED record of another version has only those reasons).

`producer` is declared by whoever wrote the record, not proven: only the result is recomputed. Its package must be
"rigorous-levels"; its two versions are 1 to 64 printable ASCII characters without spaces.

Exit 0 for REPRODUCED, 1 for NOT_REPRODUCED and CONTRADICTED, 2 for a refused input. To reproduce a record exactly,
recompute it with the version it names (`producer.version`).

A ledger entry is {idx, ts, data, prev_hash, self_hash} with self_hash = SHA-256 of the canonical JSON (sort_keys,
separators ',' ':') of the entry without self_hash, the form `pq-scitt verify-ledger` checks and `pq-scitt export`
signs. The signature says who logged the record; the guarantee comes from recomputing it, not from the signature.
`make --append` reads, checks and extends the ledger under the writers' lock of pq-scitt and OMEGA (the file
LEDGER.scrittori.lock, which stays next to the ledger): two appends at the same time wait for each other."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
from decimal import Decimal
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Tuple

from rigorous_levels._nucleo.files import ReadRefused, read_regular

SCHEMA = "rigorous-levels-record/1"
REPRODUCED, NOT_REPRODUCED, CONTRADICTED = "REPRODUCED", "NOT_REPRODUCED", "CONTRADICTED"
GENESIS = "0" * 64
MAX_BYTES = 1 << 20          # one record, or one ledger line
MAX_LEDGER = 64 << 20
MAX_DEPTH = 32
CHECK_SECONDS = 300.0        # deadline of one recomputation in `check`
LOCK_SECONDS = 120.0         # `make --append` waits this long for the writers' lock
WRITERS_LOCK = ".scrittori.lock"      # the suffix pq-scitt (anchors.keytool.writers_lock) and OMEGA use

# The form of guaranteed_intervals._decimal ("5e-1" when the end is a one-digit decimal). The exponent has at most
# 4 digits: with 6, Fraction(Decimal("1.0e+999999")) is an integer of a million digits, and a 20 kB record of 600
# such intervals kept read_record busy for 232 s and 575 MB before any deadline (NEMESIS 2026-12-09).
_DEC = re.compile(r"\A(0|-?[1-9](\.[0-9]{1,64})?e[+-][0-9]{1,4})\Z")
_FRAC = re.compile(r"\A-?(0|[1-9][0-9]{0,2047})(/[1-9][0-9]{0,2047})?\Z")
_TS = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
_HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")
_VER = re.compile(r"\A[!-~]{1,64}\Z")          # a declared version: printable ASCII, no space, no control character
_ENTRY = {"idx", "ts", "data", "prev_hash", "self_hash"}


class RecordRefused(ValueError):
    """The input is not a record of this form; the message names the reason."""


# ── a closed schema language ────────────────────────────────────────────────
# "f" canonical float repr · "int" · "str" (≤ 512 chars) · "ver" · "dec" decimal string · "frac" "p/q" in lowest terms ·
# ("enum", values) · ("list", spec, max) · ("tuple", [specs]) · ("null|", spec) · ("oneof", [dict specs]) · dict = closed
def _check(x, spec, where: str):
    if isinstance(spec, dict):
        if not isinstance(x, dict):
            raise RecordRefused(f"{where}: expected an object")
        if set(x) != set(spec):
            extra, missing = sorted(set(x) - set(spec)), sorted(set(spec) - set(x))
            raise RecordRefused(f"{where}: " + "; ".join(([f"unknown keys {extra}"] if extra else [])
                                                       + ([f"missing keys {missing}"] if missing else [])))
        for k, s in spec.items():
            _check(x[k], s, f"{where}.{k}")
        return
    if spec == "f":
        if not isinstance(x, str):
            raise RecordRefused(f"{where}: expected a float as a string")
        try:
            v = float(x)
        except ValueError:
            raise RecordRefused(f"{where}: not a number") from None
        if not math.isfinite(v) or repr(v) != x:               # one text per float: no "0.20", "+1.0", "1e0"
            raise RecordRefused(f"{where}: not the canonical repr of a finite float")
    elif spec == "int":
        if isinstance(x, bool) or not isinstance(x, int) or abs(x) > 1 << 53:
            raise RecordRefused(f"{where}: expected an integer")
    elif spec == "str":
        if not isinstance(x, str) or not 0 < len(x) <= 512:
            raise RecordRefused(f"{where}: expected a string of 1 to 512 characters")
    elif spec == "ver":
        if not isinstance(x, str) or not _VER.match(x):
            raise RecordRefused(f"{where}: expected a version of 1 to 64 printable ASCII characters without spaces")
    elif spec == "dec":
        if not isinstance(x, str) or not _DEC.match(x):
            raise RecordRefused(f"{where}: expected a decimal string in the form of Intervals.strings")
    elif spec == "frac":
        if not isinstance(x, str) or not _FRAC.match(x) or str(Fraction(x)) != x:
            raise RecordRefused(f"{where}: expected a fraction p/q in lowest terms")
    elif spec[0] == "enum":
        if not isinstance(x, str) or x not in spec[1]:
            raise RecordRefused(f"{where}: expected one of {list(spec[1])}")
    elif spec[0] == "list":
        if not isinstance(x, list) or len(x) > spec[2]:
            raise RecordRefused(f"{where}: expected a list of at most {spec[2]} items")
        for i, y in enumerate(x):
            _check(y, spec[1], f"{where}[{i}]")
    elif spec[0] == "tuple":
        if not isinstance(x, list) or len(x) != len(spec[1]):
            raise RecordRefused(f"{where}: expected a list of {len(spec[1])} items")
        for i, (y, s) in enumerate(zip(x, spec[1])):
            _check(y, s, f"{where}[{i}]")
    elif spec[0] == "null|":
        if x is not None:
            _check(x, spec[1], where)
    elif spec[0] == "oneof":
        if not isinstance(x, dict):
            raise RecordRefused(f"{where}: expected an object")
        for s in spec[1]:
            if set(x) == set(s):
                return _check(x, s, where)
        raise RecordRefused(f"{where}: keys {sorted(x)} match none of the allowed forms")
    else:                                                       # pragma: no cover - a defect of the table below
        raise AssertionError(spec)


def _f(s: str) -> float:
    return float(s)


def _ft(x) -> str:
    return repr(float(x))


def _fr(x: Fraction) -> str:
    x = Fraction(x)
    # 6800 bits < 2048 digits, the bound of _FRAC; beyond 4300 digits str(int) raises ValueError (n_g = 1e-300 in
    # guaranteed_matrix_element gave exact ends of that size: a traceback, not a refusal; NEMESIS 2026-12-09)
    if max(x.numerator.bit_length(), x.denominator.bit_length()) > 6800:
        raise RecordRefused("result: an exact end has more than 2048 digits, outside the form of a record")
    return str(x)


# ── the computations ────────────────────────────────────────────────────────
STATE = ("enum", ("GUARANTEED", "WIDE"))
IVS = ("list", ("tuple", ["dec", "dec"]), 4096)
HARM = ("list", ("tuple", ["int", "f"]), 64)
ROTOR = {"E_C": "f", "n_g": "f", "cosines": HARM}
PAIR = ("tuple", ["f", "f"])


def _rotor(d):
    from rigorous_levels import Rotor
    return Rotor(_f(d["E_C"]), {m: _f(c) for m, c in _harm(d["cosines"])}, n_g=_f(d["n_g"]))


def _harm(h):
    ms = [m for m, _ in h]
    if ms != sorted(set(ms)):
        raise RecordRefused("cosines: harmonics must be distinct and in increasing order")
    return h


def _rotor_text(r) -> Dict:
    if any(s != 0.0 for _, s in r.sines):
        raise RecordRefused("input: sin(mφ) terms are outside the domain of the guaranteed computations")
    return {"E_C": _ft(r.E_C), "n_g": _ft(r.n_g), "cosines": [[m, _ft(c)] for m, c in r.cosines]}


def _iv_result(iv, extra=()) -> Dict:
    out = {"state": iv.state, "intervals": [list(s) for s in iv.strings], "N": iv.N, "prec": iv.prec}
    for name in extra:
        out[name] = getattr(iv, name)
    return out


def _iv_encl(res) -> Dict:
    return {f"level {j}": (Fraction(Decimal(a)), Fraction(Decimal(b))) for j, (a, b) in enumerate(res["intervals"])}


def _levels(d, dl):
    from rigorous_levels import guaranteed_levels
    return _iv_result(guaranteed_levels(_rotor(d["rotor"]), d["k"], _f(d["width"]), deadline=dl))


def _coupled(d, dl):
    from rigorous_levels import guaranteed_coupled_levels
    return _iv_result(guaranteed_coupled_levels(_rotor(d["rotor"]), _f(d["Omega"]), _f(d["G"]), d["k"], _f(d["width"]),
                                                deadline=dl), ("K",))


def _dressed(d, dl):
    from rigorous_levels import DressedLevel, guaranteed_dressed_levels
    labels = [tuple(x) for x in d["labels"]]
    if len(set(labels)) != len(labels):
        raise RecordRefused("input.labels: a label is repeated")
    got = guaranteed_dressed_levels(_rotor(d["rotor"]), _f(d["Omega"]), _f(d["G"]), labels, _f(d["width"]), deadline=dl)
    out = []
    for lab in labels:
        v = got[lab]
        if isinstance(v, DressedLevel):
            out.append({"label": list(lab), "index": v.index, "interval": [_fr(v.low), _fr(v.high)],
                        "overlap_low": _ft(v.overlap_low)})
        else:
            out.append({"label": list(lab), "refused": v.reason})
    return {"labels": out}


def _dressed_encl(res) -> Dict:
    return {f"label {tuple(e['label'])}": (Fraction(e["interval"][0]), Fraction(e["interval"][1]))
            for e in res["labels"] if "interval" in e}


def _box(d, dl):
    from rigorous_levels import RotorBall, guaranteed_levels_over_box
    b = d["ball"]
    ms = [m for m, _ in b["cosines"]]
    if ms != sorted(set(ms)):
        raise RecordRefused("ball.cosines: harmonics must be distinct and in increasing order")
    ball = RotorBall((_f(b["E_C"][0]), _f(b["E_C"][1])), {m: (_f(lo), _f(hi)) for m, (lo, hi) in b["cosines"]},
                     (_f(b["n_g"][0]), _f(b["n_g"][1])))
    return _iv_result(guaranteed_levels_over_box(ball, d["k"], _f(d["width"]), deadline=dl))


def _fluxonium(d, dl):
    from rigorous_levels import Fluxonium, guaranteed_fluxonium_levels
    f = Fluxonium(_f(d["E_C"]), _f(d["E_J"]), _f(d["E_L"]), _f(d["flux"]))
    return _iv_result(guaranteed_fluxonium_levels(f, d["k"], _f(d["width"]), deadline=dl))


def _sphere(d, dl):
    from rigorous_levels import SphericalRotor, guaranteed_sphere_levels
    r = SphericalRotor(_f(d["B"]), _f(d["dE"]), d["M"], _f(d["Dc"]))
    return _iv_result(guaranteed_sphere_levels(r, d["k"], _f(d["width"]), deadline=dl))


_MOLECULE_F = ("B", "D", "c1", "c2", "c3", "c4", "eQq1", "eQq2", "z_N", "z1", "z2", "dE")


def _molecule(d, dl):
    from rigorous_levels import SigmaMolecule, guaranteed_molecule_levels
    m = d["molecule"]
    mol = SigmaMolecule(m["two_I1"], m["two_I2"], **{k: _f(m[k]) for k in _MOLECULE_F})
    return _iv_result(guaranteed_molecule_levels(mol, d["two_MF"], d["k"], _f(d["width"]), deadline=dl))


def _mathieu(d, dl):
    from rigorous_levels import mathieu_value
    v = mathieu_value(d["kind"], d["r"], _f(d["q"]), _f(d["width"]), deadline=dl)
    return {"state": v.state, "interval": list(v.strings), "K": v.K, "prec": v.prec}


def _mathieu_encl(res) -> Dict:
    return {"value": (Fraction(Decimal(res["interval"][0])), Fraction(Decimal(res["interval"][1])))}


def _element(d, dl):
    from rigorous_levels import guaranteed_matrix_element
    e = guaranteed_matrix_element(_rotor(d["rotor"]), d["i"], d["j"], d["operator"], d["m"], d["k"], _f(d["width"]),
                                  deadline=dl)
    return {"interval": [_fr(e.low), _fr(e.high)], "N": e.N, "levels": _iv_result(e.intervals)}


def _element_encl(res) -> Dict:
    out = {"element": (Fraction(res["interval"][0]), Fraction(res["interval"][1]))}
    out.update({f"levels: {k}": v for k, v in _iv_encl(res["levels"]).items()})
    return out


_IV_RES = {"state": STATE, "intervals": IVS, "N": "int", "prec": "int"}
# name → (input schema, result schema, compute(input, deadline) → result, enclosures(result) → {name: (lo, hi)})
COMPUTATIONS: Dict[str, Tuple[Dict, Dict, Callable, Callable]] = {
    "guaranteed_levels": ({"rotor": ROTOR, "k": "int", "width": "f"}, _IV_RES, _levels, _iv_encl),
    "guaranteed_coupled_levels": ({"rotor": ROTOR, "Omega": "f", "G": "f", "k": "int", "width": "f"},
                                  dict(_IV_RES, K="int"), _coupled, _iv_encl),
    "guaranteed_dressed_levels": ({"rotor": ROTOR, "Omega": "f", "G": "f", "width": "f",
                                   "labels": ("list", ("tuple", ["int", "int"]), 64)},
                                  {"labels": ("list", ("oneof", [
                                      {"label": ("tuple", ["int", "int"]), "index": "int", "interval": ("tuple", ["frac", "frac"]),
                                       "overlap_low": "f"},
                                      {"label": ("tuple", ["int", "int"]), "refused": "str"}]), 64)},
                                  _dressed, _dressed_encl),
    "guaranteed_levels_over_box": ({"ball": {"E_C": PAIR, "n_g": PAIR, "cosines": ("list", ("tuple", ["int", PAIR]), 64)},
                                    "k": "int", "width": "f"}, _IV_RES, _box, _iv_encl),
    "guaranteed_fluxonium_levels": ({"E_C": "f", "E_J": "f", "E_L": "f", "flux": "f", "k": "int", "width": "f"},
                                    _IV_RES, _fluxonium, _iv_encl),
    "guaranteed_sphere_levels": ({"B": "f", "dE": "f", "M": "int", "Dc": "f", "k": "int", "width": "f"},
                                 _IV_RES, _sphere, _iv_encl),
    "guaranteed_molecule_levels": ({"molecule": dict({"two_I1": "int", "two_I2": "int"}, **{k: "f" for k in _MOLECULE_F}),
                                    "two_MF": "int", "k": "int", "width": "f"}, _IV_RES, _molecule, _iv_encl),
    "mathieu_value": ({"kind": ("enum", ("a", "b")), "r": "int", "q": "f", "width": "f"},
                      {"state": STATE, "interval": ("tuple", ["dec", "dec"]), "K": "int", "prec": "int"},
                      _mathieu, _mathieu_encl),
    "guaranteed_matrix_element": ({"rotor": ROTOR, "i": "int", "j": "int", "operator": ("enum", ("n", "cos", "sin")),
                                   "m": "int", "k": ("null|", "int"), "width": "f"},
                                  {"interval": ("tuple", ["frac", "frac"]), "N": "int", "levels": _IV_RES},
                                  _element, _element_encl),
}
_PRODUCER = {"package": ("enum", ("rigorous-levels",)), "version": "ver", "python-flint": "ver"}


# ── strict JSON ─────────────────────────────────────────────────────────────
def canonical(obj) -> bytes:
    """The bytes pq-scitt hashes: JSON with sorted keys and compact separators (ASCII)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _no_dup(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise RecordRefused(f"duplicate key {k!r}")
        out[k] = v
    return out


def _no_constant(name):
    raise RecordRefused(f"{name} is not JSON")


def loads(text, max_bytes: int = MAX_BYTES):
    """Strict JSON: over max_bytes, not UTF-8, duplicate keys, NaN/Infinity, nesting beyond MAX_DEPTH are refused."""
    if isinstance(text, str):
        text = text.encode("utf-8", "surrogatepass")
    if len(text) > max_bytes:
        raise RecordRefused(f"over {max_bytes} bytes")
    try:
        s = text.decode("utf-8")
    except UnicodeDecodeError:
        raise RecordRefused("not UTF-8") from None
    # Brackets inside strings are skipped: counting them let a string of "]" lower the depth and pass 60 levels.
    # Exact on valid JSON; on invalid JSON json.loads refuses anyway.
    depth, in_str, esc = 0, False, False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise RecordRefused(f"nested beyond {MAX_DEPTH} levels")
        elif ch in "]}":
            depth -= 1
    try:
        return json.loads(s, object_pairs_hook=_no_dup, parse_constant=_no_constant)
    except RecordRefused:
        raise
    except (ValueError, RecursionError) as e:
        raise RecordRefused(f"not JSON: {type(e).__name__}") from None


# ── record ──────────────────────────────────────────────────────────────────
def _versions() -> Dict[str, str]:
    from rigorous_levels import __version__
    try:
        import flint
        fv = str(getattr(flint, "__version__", "?"))
    except ImportError:
        fv = "absent"
    return {"package": "rigorous-levels", "version": __version__, "python-flint": fv}


def _run(name: str, inp: Dict, deadline: Optional[float]) -> Dict:
    from rigorous_levels.guaranteed_intervals import DeadlineExceeded, OutOfDomain
    from rigorous_levels.rotor_spectrum import InputRejected
    try:
        return COMPUTATIONS[name][2](inp, deadline)
    except (OutOfDomain, InputRejected) as e:
        raise RecordRefused(f"input: {e}") from None
    except DeadlineExceeded:
        raise RecordRefused(f"computation beyond {deadline} s") from None


def make_record(computation: str, inp: Dict, deadline: Optional[float] = None) -> Dict:
    """Run `computation` on `inp` (the record's input form: floats as repr strings) and return its record."""
    if not isinstance(computation, str) or computation not in COMPUTATIONS:
        raise RecordRefused(f"computation: expected one of {sorted(COMPUTATIONS)}")
    _check(inp, COMPUTATIONS[computation][0], "input")
    res = _run(computation, inp, deadline)
    rec = {"schema": SCHEMA, "computation": computation, "producer": _versions(), "input": inp, "result": res}
    read_record(rec)                      # what we write must pass our own reader
    return rec


def rotor_input(rotor) -> Dict:
    """The record form of a Rotor (cos(mφ) terms only)."""
    return _rotor_text(rotor)


def read_record(rec) -> None:
    """Closed-form check of a record, no computation; raises RecordRefused with the reason."""
    keys = {"schema", "computation", "producer", "input", "result"}
    if not isinstance(rec, dict) or set(rec) != keys:
        raise RecordRefused(f"record: expected an object with the keys {sorted(keys)}")
    if rec["schema"] != SCHEMA:
        raise RecordRefused(f"schema: expected {SCHEMA}")
    if not isinstance(rec["computation"], str) or rec["computation"] not in COMPUTATIONS:
        raise RecordRefused(f"computation: expected one of {sorted(COMPUTATIONS)}")
    ins, outs, _, _ = COMPUTATIONS[rec["computation"]]
    _check(rec["producer"], _PRODUCER, "producer")
    _check(rec["input"], ins, "input")
    _check(rec["result"], outs, "result")
    inp, res = rec["input"], rec["result"]
    if "intervals" in res and inp.get("k") is not None and len(res["intervals"]) != inp["k"]:
        raise RecordRefused(f"result.intervals: expected {inp['k']} intervals (input.k)")
    if "labels" in res and [e["label"] for e in res["labels"]] != inp["labels"]:
        raise RecordRefused("result.labels: expected the labels of input.labels, in the same order")
    encl = COMPUTATIONS[rec["computation"]][3](rec["result"])
    for name, (lo, hi) in encl.items():
        if lo > hi:
            raise RecordRefused(f"result: {name}: low above high")


def check_record(rec, deadline: Optional[float] = CHECK_SECONDS) -> Dict:
    """Recompute a record. Returns {"verdict", "reasons"}; raises RecordRefused for anything outside the form."""
    read_record(rec)
    name = rec["computation"]
    got = _run(name, rec["input"], deadline)
    here, there = _versions(), rec["producer"]
    other = []
    if there["version"] != here["version"]:
        other.append(f"produced by {there['version']}, recomputed with {here['version']}")
    if there["python-flint"] != here["python-flint"]:
        other.append(f"produced with python-flint {there['python-flint']}, recomputed with {here['python-flint']}")
    if got == rec["result"]:
        return {"verdict": REPRODUCED, "reasons": other}
    mine, theirs = COMPUTATIONS[name][3](rec["result"]), COMPUTATIONS[name][3](got)
    disjoint, notes = [], []
    for key in mine:
        if key not in theirs:
            notes.append(f"{key}: proven in the record, not by the recomputation")
            continue
        (lo, hi), (lo2, hi2) = mine[key], theirs[key]
        if max(lo, lo2) > min(hi, hi2):
            disjoint.append(f"{key}: the record's interval is disjoint from the recomputed one")
        elif (lo, hi) != (lo2, hi2):
            notes.append(f"{key}: " + ("the record's interval contains the recomputed one" if lo <= lo2 and hi2 <= hi
                                       else "the intervals overlap; the record's does not contain the recomputed one"))
    notes += [f"{key}: proven by the recomputation, not in the record" for key in theirs if key not in mine]
    if disjoint:
        return {"verdict": CONTRADICTED, "reasons": other + disjoint + notes}
    notes[:0] = other
    for k in rec["result"]:
        if k in got and k not in ("intervals", "interval", "labels", "levels") and rec["result"][k] != got[k]:
            notes.append(f"{k}: {rec['result'][k]!r} in the record, {got[k]!r} recomputed")
    return {"verdict": NOT_REPRODUCED, "reasons": notes or ["the results differ"]}


# ── ledger ──────────────────────────────────────────────────────────────────
def ledger_entry(record: Dict, prev: Optional[Dict] = None, ts: Optional[str] = None) -> Dict:
    """Next ledger entry carrying `record` after `prev` (None: the first entry, prev_hash = 64 zeros)."""
    read_record(record)
    if ts is None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not isinstance(ts, str) or not _TS.match(ts):
        raise RecordRefused("ts: expected YYYY-MM-DDTHH:MM:SSZ")
    if prev is None:
        idx, prev_hash = 0, GENESIS
    else:
        if not isinstance(prev, dict) or set(prev) != _ENTRY:
            raise RecordRefused(f"previous entry: expected the keys {sorted(_ENTRY)}")
        idx, prev_hash = prev["idx"], prev["self_hash"]
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < 1 << 53:
            raise RecordRefused("previous entry idx: expected an integer >= 0")
        if not isinstance(prev_hash, str) or not _HEX64.match(prev_hash):
            raise RecordRefused("previous entry self_hash: expected 64 lowercase hex digits")
        idx += 1
    e = {"idx": idx, "ts": ts, "data": record, "prev_hash": prev_hash}
    e["self_hash"] = hashlib.sha256(canonical(e)).hexdigest()
    return e


def read_ledger(data: bytes) -> List[Dict]:
    """Entries of a JSONL ledger of records, with the chain checked (idx, prev_hash, self_hash, ts, record form)."""
    if len(data) > MAX_LEDGER:
        raise RecordRefused(f"ledger over {MAX_LEDGER} bytes")
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    out, prev = [], GENESIS
    for i, line in enumerate(lines):
        e = loads(line)
        if not isinstance(e, dict) or set(e) != _ENTRY:
            raise RecordRefused(f"line {i + 1}: expected the keys {sorted(_ENTRY)}")
        if type(e["idx"]) is not int or e["idx"] != i:          # 0.0 == 0 and True == 1: the type first
            raise RecordRefused(f"line {i + 1}: idx, expected {i}")
        if e["prev_hash"] != prev:
            raise RecordRefused(f"line {i + 1}: prev_hash does not match the previous self_hash")
        body = {k: v for k, v in e.items() if k != "self_hash"}
        if e["self_hash"] != hashlib.sha256(canonical(body)).hexdigest():
            raise RecordRefused(f"line {i + 1}: self_hash does not match the entry")
        if not isinstance(e["ts"], str) or not _TS.match(e["ts"]):
            raise RecordRefused(f"line {i + 1}: ts: expected YYYY-MM-DDTHH:MM:SSZ")
        try:
            read_record(e["data"])
        except RecordRefused as why:
            raise RecordRefused(f"line {i + 1}: {why}") from None
        out.append(e)
        prev = e["self_hash"]
    if not out:
        raise RecordRefused("empty ledger")
    return out


# ── command line ────────────────────────────────────────────────────────────
def _read_file(path: str, limit: int) -> bytes:
    """A regular file of at most `limit` bytes: omega-nucleo-comune `read_regular` (a FIFO, a device or a folder
    refused without blocking; a file that grows, shrinks or is rewritten while read refused; read twice)."""
    try:
        return read_regular(path, limit)
    except ReadRefused as e:
        raise RecordRefused(str(e)) from None


@contextlib.contextmanager
def _writers_lock(ledger: str, wait_s: float = LOCK_SECONDS):
    """Exclusive lock on `<real path of the ledger>.scrittori.lock` (POSIX flock; Windows msvcrt.locking on its first
    byte), as pq-scitt 0.2.1 `anchors.keytool.writers_lock` and OMEGA's PersistentLedger take it. Without it two
    `make --append` at once read the same last entry and wrote the same idx twice: exit 0 from both and a ledger
    that every later `check` and `--append` refused (2 ledgers of 8 with 6 processes, NEMESIS 2026-12-09)."""
    path = os.path.realpath(ledger) + WRITERS_LOCK
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)    # classe-ok: C112 the lock file stays empty: nothing in it to keep private
    try:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                if os.name == "nt":                         # pragma: no cover - run by test_record in the Windows job
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, PermissionError):
                if time.monotonic() >= deadline:
                    raise RecordRefused(f"{path}: the writers' lock was not taken in {wait_s:g} s") from None
                time.sleep(0.01)
        yield path
    finally:
        os.close(fd)                                        # closing the descriptor releases the lock


def _needs_a_value(parser, option_string, values) -> None:
    """`--append ""` (an unset variable in a script) and `--append=--` (argparse gives [] for it before Python 3.12)."""
    if values in ([], "--") or isinstance(values, str) and not values.strip():
        parser.error(f"{option_string}: expected a value, not an empty one")


class _Once(argparse.Action):
    """An option given twice, or with an empty value, is refused (argparse would keep the last one in silence)."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"{option_string} given more than once")
        _needs_a_value(parser, option_string, values)
        setattr(namespace, self.dest, values)


class _More(argparse.Action):
    """A repeatable option, each time with a value that is not empty."""

    def __call__(self, parser, namespace, values, option_string=None):
        _needs_a_value(parser, option_string, values)
        setattr(namespace, self.dest, (getattr(namespace, self.dest) or []) + [values])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m rigorous_levels.record", allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", allow_abbrev=False,
                       help='compute SPEC ({"computation": name, "input": {...}}) and print its record, or append it')
    m.add_argument("spec")
    m.add_argument("--append", metavar="LEDGER", action=_Once)
    c = sub.add_parser("check", allow_abbrev=False, help="recompute a record (JSON) or every record of a ledger (JSONL)")
    c.add_argument("file")
    a = p.parse_args(argv)
    try:
        if a.cmd == "make":
            spec = loads(_read_file(a.spec, MAX_BYTES))
            if not isinstance(spec, dict) or set(spec) != {"computation", "input"}:
                raise RecordRefused('spec: expected {"computation": …, "input": {…}}')
            if not isinstance(spec["computation"], str):
                raise RecordRefused("spec.computation: expected a string")
            rec = make_record(spec["computation"], spec["input"])
            if a.append is None:
                sys.stdout.write(json.dumps(rec, sort_keys=True, indent=1) + "\n")
                return 0
            with _writers_lock(a.append):         # read, check and append as one step
                old = _read_file(a.append, MAX_LEDGER) if os.path.exists(a.append) else None
                prev = None if old is None else read_ledger(old)[-1]
                # a ledger whose last line has no newline is valid: the new entry must not be glued to that line
                sep = "" if old is None or old.endswith(b"\n") else "\n"
                with open(a.append, "a", encoding="utf-8", newline="\n") as f:
                    f.write(sep + json.dumps(ledger_entry(rec, prev), sort_keys=True, separators=(",", ":")) + "\n")
            print(f"appended entry {0 if prev is None else prev['idx'] + 1} to {a.append}")
            return 0
        data = _read_file(a.file, MAX_LEDGER)
        try:                                  # a ledger has one entry per line; a record may span several lines
            head = loads(data.split(b"\n", 1)[0])
        except RecordRefused:
            head = None
        if isinstance(head, dict) and set(head) == _ENTRY:
            records = [e["data"] for e in read_ledger(data)]
        else:
            records = [loads(data)]
        worst = 0
        for i, rec in enumerate(records):
            v = check_record(rec)
            print(json.dumps({"record": i, **v}))     # ASCII: the reasons quote strings of the record
            worst = max(worst, 0 if v["verdict"] == REPRODUCED else 1)
        return worst
    except RecordRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"refused: {type(e).__name__}: {e.strerror}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
