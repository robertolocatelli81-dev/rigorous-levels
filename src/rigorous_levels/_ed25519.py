# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""Ed25519 signature VERIFICATION, RFC 8032 section 5.1.7, by the standard library alone (hashlib's SHA-512).

Derived from agent-payment-chain (same author, Apache-2.0), apc_solana.py at commit 55fee9a, sha256
d01f2467705aa476ded40f726e69cbdcd05c176b30a73fbb19e3e6c7d6bdd047: the edwards25519 arithmetic and the rule "rfc8032"
of `ed25519_verify`, unchanged; the chains' lax rules, base58 and signing left out (signing holds a key and stays with
an audited library: `cryptography`, rigorous_levels.receipt). Candidate for the common core (nucleo): the same code is
in agent-payment-chain.

Why it is here: a receipt (docs/RECEIPT.md) must be checkable in 2046 by a reader who has this file and a Python,
whatever became of a binary wheel. False for every input that is not a valid signature; it reads public data only."""
import hashlib

P = 2 ** 255 - 19
L = 2 ** 252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)


def _decompress(b):
    """RFC 8032 5.1.3; None when the 32 bytes are not the canonical encoding of a point."""
    if len(b) != 32:
        return None
    y = int.from_bytes(b, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    if y >= P:
        return None
    u, v = (y * y - 1) % P, (D * y * y + 1) % P
    x = (u * pow(v, 3, P) * pow(u * pow(v, 7, P), (P - 5) // 8, P)) % P
    if (v * x * x - u) % P:
        if (v * x * x + u) % P:
            return None
        x = x * SQRT_M1 % P
    if x == 0 and sign:
        return None
    if x & 1 != sign:
        x = P - x
    return (x, y, 1, x * y % P)


def _add(p, q):
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a, b = (y1 - x1) * (y2 - x2) % P, (y1 + x1) * (y2 + x2) % P
    c, dd = t1 * 2 * D * t2 % P, z1 * 2 * z2 % P
    e, f, g, h = b - a, dd - c, dd + c, b + a
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def _mul(s, p):
    q = (0, 1, 1, 0)
    while s:
        if s & 1:
            q = _add(q, p)
        p = _add(p, p)
        s >>= 1
    return q


def _eq(p, q):
    return (p[0] * q[2] - q[0] * p[2]) % P == 0 and (p[1] * q[2] - q[1] * p[2]) % P == 0


_GY = 4 * pow(5, P - 2, P) % P
G = _decompress(_GY.to_bytes(32, "little"))


def small_order(pub: bytes) -> bool:
    """True when `pub` encodes a point of order 1, 2, 4 or 8 ([8]A is the identity). RFC 8032 does not refuse such a
    key, and with one a fixed signature verifies for every message (the identity 01 00..00: R = [S]B); a receipt
    refuses it (docs/RECEIPT.md §2). False for bytes that are not a point (verify says False for those)."""
    a = _decompress(pub) if isinstance(pub, bytes) else None
    return a is not None and _eq(_mul(8, a), (0, 1, 1, 0))


def verify(pub, msg, sig) -> bool:
    """RFC 8032 5.1.7: the cofactorless equation [S]B = R + [k]A, S < L, A and R canonical encodings of points.
    TypeError for an argument that is not bytes."""
    if not all(isinstance(x, bytes) for x in (pub, msg, sig)):
        raise TypeError("public key, message and signature are bytes")
    if len(pub) != 32 or len(sig) != 64:
        return False
    a, r = _decompress(pub), _decompress(sig[:32])
    s = int.from_bytes(sig[32:], "little")
    if a is None or r is None or s >= L:
        return False
    k = int.from_bytes(hashlib.sha512(sig[:32] + pub + msg).digest(), "little") % L
    return _eq(_mul(s, G), _add(r, _mul(k, a)))
