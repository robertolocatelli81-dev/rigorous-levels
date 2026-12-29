# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels/receipt.py — a record of a guaranteed computation signed with Ed25519 and ML-DSA-65, checkable
offline by this package alone (format "rigorous-levels-receipt/1", docs/RECEIPT.md: the rule, written first).

    python -m rigorous_levels.receipt keygen {Ed25519,ML-DSA-65} FOLDER       # a new seed file, mode 0600
    python -m rigorous_levels.receipt sign RECORD.json --key ALG=SEEDFILE [--key ...] [--signed-at T]
    python -m rigorous_levels.receipt verify RECEIPT.json [--trust KEY_ID ...] [--year Y] [--recompute]

The signature says who signed the record; that the intervals hold comes only from recomputing it (--recompute).
Verification uses the standard library (_ed25519.py, _mldsa_verify.py) and, when `cryptography` is installed, asks it
too: a signature counts only if every verifier asked accepts it. Signing needs `cryptography` (Ed25519, ML-DSA)."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from rigorous_levels import _ed25519, _mldsa_verify
from rigorous_levels._nucleo import ed25519_order
from rigorous_levels._nucleo.canonical import canonical_json_sorted_ascii
from rigorous_levels._nucleo.registry import DEFAULT as REGISTRY, DISALLOWED
from rigorous_levels.record import (CHECK_SECONDS, MAX_BYTES, RecordRefused, _More, _Once, _read_file, check_record,
                                    loads, read_record)

FORMAT = "rigorous-levels-receipt/1"
DOMAIN = (FORMAT + "\n").encode("ascii")
SUITES = (("Ed25519", "ML-DSA-65"), ("ML-DSA-65",), ("Ed25519",))
SIZES = {"Ed25519": (32, 64), "ML-DSA-65": (1952, 3309)}       # public key, signature bytes (RFC 8032; FIPS 204 Table 2)
MAX_RECEIPT = 2 << 20                    # docs/RECEIPT.md §2: more than 2 MiB is refused
_MEMBERS = {"format", "registry", "suite", "signed_at", "record", "record_sha384", "signatures"}
_SIG_MEMBERS = {"alg", "public_key", "key_id", "signature"}
_TS = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
_HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")
_HEX96 = re.compile(r"\A[0-9a-f]{96}\Z")
VALID, INVALID = "VALID", "INVALID"


class ReceiptRefused(ValueError):
    """The input is not a receipt of this format (or not a usable key); the message names the reason."""


def canonical(obj) -> bytes:
    return canonical_json_sorted_ascii(obj)


def record_sha384(record) -> str:
    return hashlib.sha384(canonical(record)).hexdigest()


def _when(ts, what="signed_at") -> datetime.datetime:
    if not isinstance(ts, str) or not _TS.match(ts):
        raise ReceiptRefused(f"{what}: expected YYYY-MM-DDTHH:MM:SSZ")
    try:
        return datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ReceiptRefused(f"{what}: not a date that exists") from None


def _hex(s, size: int, where: str) -> bytes:
    if not isinstance(s, str) or len(s) != 2 * size or not re.fullmatch(r"[0-9a-f]*", s):
        raise ReceiptRefused(f"{where}: expected {2 * size} lowercase hex digits")
    return bytes.fromhex(s)


def message(receipt) -> bytes:
    """The bytes every signature of the receipt signs (docs/RECEIPT.md §3)."""
    body = {k: receipt[k] for k in ("format", "registry", "suite", "signed_at", "record", "record_sha384")}
    body["key_ids"] = [s["key_id"] for s in receipt["signatures"]]
    return DOMAIN + canonical(body)


def read_receipt(rec) -> None:
    """Closed-form check (docs/RECEIPT.md §2), no signature and no computation; raises ReceiptRefused."""
    if not isinstance(rec, dict) or set(rec) != _MEMBERS:
        raise ReceiptRefused(f"receipt: expected an object with exactly the members {sorted(_MEMBERS)}")
    if rec["format"] != FORMAT:
        raise ReceiptRefused(f"format: expected {FORMAT}")
    if not REGISTRY.reads(rec["registry"]):
        raise ReceiptRefused(f"registry: expected {REGISTRY.version}")
    if not isinstance(rec["suite"], list) or tuple(rec["suite"]) not in SUITES:
        raise ReceiptRefused(f"suite: expected one of {[list(s) for s in SUITES]}")
    _when(rec["signed_at"])
    try:
        read_record(rec["record"])
    except RecordRefused as e:
        raise ReceiptRefused(f"record: {e}") from None
    if not isinstance(rec["record_sha384"], str) or not _HEX96.match(rec["record_sha384"]):
        raise ReceiptRefused("record_sha384: expected 96 lowercase hex digits")
    if rec["record_sha384"] != record_sha384(rec["record"]):
        raise ReceiptRefused("record_sha384: not the SHA-384 of the canonical record")
    sigs = rec["signatures"]
    if not isinstance(sigs, list) or len(sigs) != len(rec["suite"]):
        raise ReceiptRefused("signatures: expected one entry for each algorithm of the suite")
    for i, (s, alg) in enumerate(zip(sigs, rec["suite"])):
        where = f"signatures[{i}]"
        if not isinstance(s, dict) or set(s) != _SIG_MEMBERS:
            raise ReceiptRefused(f"{where}: expected exactly the members {sorted(_SIG_MEMBERS)}")
        if s["alg"] != alg:
            raise ReceiptRefused(f"{where}.alg: expected {alg}, the algorithm of the suite at this place")
        pk = _hex(s["public_key"], SIZES[alg][0], f"{where}.public_key")
        if alg == "Ed25519":    # omega-nucleo-comune, rule "Ed25519 keys and R" (docs/RECEIPT.md §2)
            why = ed25519_order.key_problem(pk)
            if why is not None:
                raise ReceiptRefused(f"{where}.public_key: {_WHY[why]}")
        _hex(s["signature"], SIZES[alg][1], f"{where}.signature")
        if not isinstance(s["key_id"], str) or not _HEX64.match(s["key_id"]):
            raise ReceiptRefused(f"{where}.key_id: expected 64 lowercase hex digits")
        if s["key_id"] != hashlib.sha256(pk).hexdigest():
            raise ReceiptRefused(f"{where}.key_id: not the SHA-256 of the public key")


# the answers of ed25519_order.strict_problem, in the words of a refusal
_WHY = {"key_not_decodable": "not a point (RFC 8032 5.1.3)",
        "small_order_key": "a point of small order (a fixed signature fits every message)",
        "mixed_order_key": "a point of mixed order (outside the subgroup of order L)",
        "r_not_decodable": "R is not a point (RFC 8032 5.1.3)",
        "small_order_r": "R is a point of small order"}


def _native(alg: str, pk: bytes, msg: bytes, sig: bytes) -> Optional[bool]:
    """`cryptography`'s answer, or None when the package or the algorithm is not here."""
    if alg == "ML-DSA-65":
        return _mldsa_verify._native(65, pk, msg, sig, b"")
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        return None
    try:
        Ed25519PublicKey.from_public_bytes(pk).verify(sig, msg)   # classe-ok: C146 read_receipt has refused the key
    except (InvalidSignature, ValueError):      # classe-ok: C9 a key it cannot read is a signature it does not accept
        return False
    return True


def _ours(alg: str, pk: bytes, msg: bytes, sig: bytes) -> bool:
    return _ed25519.verify(pk, msg, sig) if alg == "Ed25519" else _mldsa_verify.verify(65, pk, msg, sig)


def suite_status(suite: Sequence[str], year: int) -> Tuple[str, Optional[int]]:
    """(status, last year not disallowed or None) of a suite in `year`: every algorithm must verify, so the suite
    holds as long as its strongest algorithm (the most favourable status of its algorithms)."""
    order = ("acceptable", "deprecated", "disallowed")
    best = min((REGISTRY.signature_status(a, year) for a in suite), key=order.index)
    ends = [REGISTRY.allowed_until(a) for a in suite]
    return best, None if None in ends else max(ends)


def verify_receipt(rec, trusted: Optional[Sequence[str]] = None, year: Optional[int] = None,
                   recompute: bool = False, deadline: Optional[float] = CHECK_SECONDS) -> Dict:
    """Verify a receipt (docs/RECEIPT.md §4). Raises ReceiptRefused for anything outside the form; otherwise
    {"verdict": VALID|INVALID, "pinned", "suite", "key_ids", "verifiers", "calendar", "reasons", "recomputed"}."""
    read_receipt(rec)
    if trusted is not None:
        if isinstance(trusted, str) or not all(isinstance(t, str) and _HEX64.match(t) for t in trusted):
            raise ReceiptRefused("trusted: expected a list of key ids (64 lowercase hex digits)")
        trusted = set(trusted)
    if year is None:
        year = datetime.datetime.now(datetime.timezone.utc).year
    if type(year) is not int or not 1970 <= year <= 9999:
        raise ReceiptRefused("year: expected an integer 1970..9999")
    msg = message(rec)
    reasons: List[str] = []
    verifiers = []
    for s in rec["signatures"]:
        alg, pk, sig = s["alg"], bytes.fromhex(s["public_key"]), bytes.fromhex(s["signature"])
        ours, theirs = _ours(alg, pk, msg, sig), _native(alg, pk, msg, sig)
        verifiers.append([alg, "python" if theirs is None else "python+cryptography"])
        if theirs is not None and theirs is not ours:
            reasons.append(f"{alg}: the verifiers disagree (this package: {ours}, cryptography: {theirs})")
        elif not ours:
            reasons.append(f"{alg}: signature invalid")
        r_why = ed25519_order.r_problem(sig) if alg == "Ed25519" else None   # nucleo: an R the equation may pass
        if r_why is not None:
            reasons.append(f"{alg}: {_WHY[r_why]}")
    ids = [s["key_id"] for s in rec["signatures"]]
    untrusted = [] if trusted is None else [k for k in ids if k not in trusted]
    reasons += [f"key {k} is not among the trusted keys" for k in untrusted]
    status, until = suite_status(rec["suite"], year)
    if status == DISALLOWED:
        reasons.append(f"suite {'+'.join(rec['suite'])} is disallowed in {year} ({REGISTRY.version}: "
                       f"NIST IR 8547, allowed until {until})")
    out = {"verdict": INVALID if reasons else VALID, "pinned": trusted is not None and not untrusted, "suite": list(rec["suite"]), "key_ids": ids, "verifiers": verifiers,
        "calendar": {"year": year, "status": status, "allowed_until": until, "registry": REGISTRY.version},
        "reasons": reasons, "recomputed": None}
    if recompute:
        try:
            out["recomputed"] = check_record(rec["record"], deadline=deadline)
        except RecordRefused as e:
            out["recomputed"] = {"verdict": "REFUSED", "reasons": [str(e)]}
    return out


# ── signing (needs `cryptography`) ──────────────────────────────────────────
def _private(alg: str, seed: bytes):
    if not isinstance(seed, bytes) or len(seed) != 32:
        raise ReceiptRefused(f"{alg}: a seed is 32 bytes")
    try:
        if alg == "Ed25519":
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            return Ed25519PrivateKey.from_private_bytes(seed)
        from rigorous_levels._nucleo.mldsa import mldsa_private_class
        cls = mldsa_private_class(65)
    except ImportError:
        cls = None
    if cls is None:
        raise ReceiptRefused(f"signing with {alg} needs the `cryptography` package with it; verifying does not")
    return cls.from_seed_bytes(seed)


def _raw_public(key) -> bytes:
    return key.public_key().public_bytes_raw()           # cryptography >= 40 (the extra asks for >= 48)


def sign_receipt(record, seeds: Dict[str, bytes], signed_at: Optional[str] = None,
                 suite: Optional[Sequence[str]] = None) -> Dict:
    """A receipt of `record` signed with the seeds given ({"Ed25519": 32 bytes, "ML-DSA-65": 32 bytes}); the suite is
    the algorithms of `seeds` in the order of SUITES unless given. What is returned passes verify_receipt."""
    try:
        read_record(record)
    except RecordRefused as e:
        raise ReceiptRefused(f"record: {e}") from None
    if not isinstance(seeds, dict) or not seeds:
        raise ReceiptRefused("seeds: expected {algorithm: 32-byte seed}")
    if suite is None:
        suite = next((s for s in SUITES if set(s) == set(seeds)), None)
    if suite is None or tuple(suite) not in SUITES or set(suite) != set(seeds):
        raise ReceiptRefused(f"suite: the algorithms of the seeds must be one of {[list(s) for s in SUITES]}")
    if signed_at is None:
        signed_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    when = _when(signed_at)
    status, until = suite_status(suite, when.year)
    if status == DISALLOWED:
        raise ReceiptRefused(f"suite {'+'.join(suite)} signs nothing after {until} ({REGISTRY.version})")
    keys = [(alg, _private(alg, seeds[alg])) for alg in suite]
    pubs = [_raw_public(k) for _, k in keys]
    rec = {"format": FORMAT, "registry": REGISTRY.version, "suite": list(suite), "signed_at": signed_at,
           "record": record, "record_sha384": record_sha384(record),
           "signatures": [{"alg": alg, "public_key": pk.hex(), "key_id": hashlib.sha256(pk).hexdigest(),
                           "signature": ""} for (alg, _), pk in zip(keys, pubs)]}
    msg = message(rec)
    for entry, (alg, key), pk in zip(rec["signatures"], keys, pubs):
        sig = key.sign(msg)
        if not _ours(alg, pk, msg, sig):                    # nothing is printed that this package would not read
            raise RuntimeError(f"internal: the {alg} signature made does not verify here")
        entry["signature"] = sig.hex()
    got = verify_receipt(rec, year=when.year)
    if got["verdict"] != VALID:                              # a defect of this code, never a receipt
        raise RuntimeError(f"internal: the receipt made does not verify: {got['reasons']}")
    return rec


# ── command line ────────────────────────────────────────────────────────────
def _read(path: str, limit: int) -> bytes:
    """record._read_file: a regular file of at most `limit` bytes (a FIFO, a device or a folder refused)."""
    try:
        return _read_file(path, limit)
    except RecordRefused as e:
        raise ReceiptRefused(str(e)) from None


def read_seed(path: str) -> bytes:
    data = _read(path, 66)
    text = data[:-1] if data.endswith(b"\n") else data
    if not re.fullmatch(rb"[0-9a-f]{64}", text):
        raise ReceiptRefused(f"{path}: a seed file holds 64 lowercase hex digits and at most one newline")
    return bytes.fromhex(text.decode("ascii"))


def keygen(alg: str, folder: str) -> Tuple[str, str]:
    """A new seed in a new private file in `folder`; returns (path, key_id). Needs `cryptography` for the key id."""
    import secrets
    from rigorous_levels._nucleo.files import create_private
    if alg not in SIZES:
        raise ReceiptRefused(f"algorithm: expected one of {sorted(SIZES)}")
    if not isinstance(folder, str) or not folder.strip():   # "" was the current folder: a seed where nobody looks for it
        raise ReceiptRefused("folder: expected the path of a folder, not an empty string")
    seed = secrets.token_bytes(32)
    kid = hashlib.sha256(_raw_public(_private(alg, seed))).hexdigest()
    fd, path = create_private(folder, "rl-%s-" % alg.lower(), ".seed")
    try:
        f = os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise
    with f:
        f.write(seed.hex().encode("ascii") + b"\n")
    return path, kid


def _year(text: str) -> int:
    """Four ASCII digits: int() alone also takes " 2026", "+2026", "2_026" and the digits of other scripts."""
    if len(text) != 4 or not (text.isascii() and text.isdigit()):
        raise ValueError(text)
    return int(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rigorous_levels.receipt", description=__doc__.split("\n\n")[0],
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("keygen", allow_abbrev=False)
    g.add_argument("alg", choices=sorted(SIZES))
    g.add_argument("folder")
    s = sub.add_parser("sign", allow_abbrev=False)
    s.add_argument("record")
    s.add_argument("--key", action=_More, required=True, metavar="ALG=SEEDFILE")
    s.add_argument("--signed-at", action=_Once)
    v = sub.add_parser("verify", allow_abbrev=False)
    v.add_argument("receipt")
    v.add_argument("--trust", action=_More, metavar="KEY_ID")
    v.add_argument("--year", type=_year, action=_Once)
    v.add_argument("--recompute", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "keygen":
            path, kid = keygen(a.alg, a.folder)
            print(json.dumps({"seed_file": path, "alg": a.alg, "key_id": kid}))
            return 0
        if a.cmd == "sign":
            seeds = {}
            for item in a.key:
                alg, sep, path = item.partition("=")
                if not sep or alg not in SIZES or alg in seeds:
                    raise ReceiptRefused(f"--key {item!r}: expected ALG=SEEDFILE, ALG one of {sorted(SIZES)}, once each")
                seeds[alg] = read_seed(path)
            try:
                record = loads(_read(a.record, MAX_BYTES), MAX_BYTES)
            except RecordRefused as e:
                raise ReceiptRefused(f"record: {e}") from None
            print(json.dumps(sign_receipt(record, seeds, a.signed_at), sort_keys=True, indent=1))
            return 0
        try:
            rec = loads(_read(a.receipt, MAX_RECEIPT), MAX_RECEIPT)
        except RecordRefused as e:
            raise ReceiptRefused(f"receipt: {e}") from None
        out = verify_receipt(rec, a.trust, a.year, a.recompute)
        print(json.dumps(out, indent=1))
        ok = out["verdict"] == VALID and (not a.recompute or out["recomputed"]["verdict"] == "REPRODUCED")
        return 0 if ok else 1
    except (ReceiptRefused, OSError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
