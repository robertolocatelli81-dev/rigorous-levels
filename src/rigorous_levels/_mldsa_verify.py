"""agent-payment-chain, SPEC 36.4: ML-DSA signature VERIFICATION (FIPS 204, August 2024), Python 3.9+ standard library
only (hashlib's SHAKE128 and SHAKE256). Verification only: it reads public data (a public key, a message, a signature)
and holds no secret, so no timing of it can leak one; signing, which holds a key, is not here and stays with an audited
library (apc_report.py asks `cryptography` for it, SPEC 36.3).

  import apc_mldsa
  apc_mldsa.verify(65, public_key, message, signature, context=b"")   -> True or False

Why a second implementation beside `cryptography`: a signed report must be checkable in 2046 by a reader who has this
file and a Python, whatever became of a binary wheel and of the OpenSSL under it (SPEC 36.2). The two are compared on
every verification when both are present (apc_report.py: a disagreement is an internal error, never a verdict).

The algorithm numbers are those of FIPS 204: Algorithm 3 (ML-DSA.Verify, the external interface with a context
string), 8 (Verify_internal), 21 (HintBitUnpack), 23 (pkDecode), 27 (sigDecode), 28 (w1Encode), 29 (SampleInBall),
30 (RejNTTPoly), 32 (ExpandA), 36 (Decompose), 40 (UseHint), 41 (NTT), 42 (NTT inverse). Checked against NIST's ACVP
vectors and against `cryptography` (tests/test_mldsa_20261218.py). False for every input that is not a valid
signature of the right lengths; TypeError only for an argument that is not bytes, ValueError for a parameter set
that is not 44, 65 or 87 or a context longer than 255 bytes (FIPS 204 Algorithm 3, line 1).
"""
import hashlib

Q = 8380417
D = 13
N = 256
# parameter set -> (k, l, tau, lambda, gamma1, gamma2, beta, omega); FIPS 204 Table 1
PARAMS = {
    44: (4, 4, 39, 128, 1 << 17, (Q - 1) // 88, 78, 80),
    65: (6, 5, 49, 192, 1 << 19, (Q - 1) // 32, 196, 55),
    87: (8, 7, 60, 256, 1 << 19, (Q - 1) // 32, 120, 75),
}
PK_BYTES = {44: 1312, 65: 1952, 87: 2592}       # FIPS 204 Table 2
SIG_BYTES = {44: 2420, 65: 3309, 87: 4627}


def _bitrev8(x):
    return int("{:08b}".format(x)[::-1], 2)


ZETAS = [pow(1753, _bitrev8(i), Q) for i in range(256)]
F_INV = 8347681                                  # 256^-1 mod q (Algorithm 42, line 21)
assert F_INV * 256 % Q == 1


def _ntt(w):
    w = list(w)
    m, ln = 0, 128
    while ln >= 1:
        start = 0
        while start < N:
            m += 1
            z = ZETAS[m]
            for j in range(start, start + ln):
                t = z * w[j + ln] % Q
                w[j + ln] = (w[j] - t) % Q
                w[j] = (w[j] + t) % Q
            start += 2 * ln
        ln //= 2
    return w


def _ntt_inv(w):
    w = list(w)
    m, ln = 256, 1
    while ln < N:
        start = 0
        while start < N:
            m -= 1
            z = -ZETAS[m]
            for j in range(start, start + ln):
                t = w[j]
                w[j] = (t + w[j + ln]) % Q
                w[j + ln] = z * (t - w[j + ln]) % Q
            start += 2 * ln
        ln *= 2
    return [F_INV * x % Q for x in w]


def _unpack(data, bits):
    """SimpleBitUnpack: 256 integers of `bits` bits each, little-endian bit order (Algorithm 18)."""
    v = int.from_bytes(data, "little")
    mask = (1 << bits) - 1
    return [(v >> (bits * i)) & mask for i in range(N)]


def _rej_ntt_poly(seed):
    """Algorithm 30: a polynomial in the NTT domain from SHAKE128 by rejection."""
    out, want = [], 3 * 280
    while True:
        buf = hashlib.shake_128(seed).digest(want)
        out = []
        for i in range(0, len(buf) - 2, 3):
            z = buf[i] | (buf[i + 1] << 8) | ((buf[i + 2] & 0x7F) << 16)
            if z < Q:
                out.append(z)
                if len(out) == N:
                    return out
        want *= 2                               # not enough accepted values: squeeze more (the stream is a prefix)


def _sample_in_ball(c_tilde, tau):
    """Algorithm 29: the challenge polynomial, tau coefficients of +-1."""
    want = 8 + 4 * N
    while True:
        buf = hashlib.shake_256(c_tilde).digest(want)
        signs = int.from_bytes(buf[:8], "little")
        c, pos, ok = [0] * N, 8, True
        for i in range(N - tau, N):
            while True:
                if pos >= len(buf):
                    ok = False
                    break
                j = buf[pos]
                pos += 1
                if j <= i:
                    break
            if not ok:
                break
            c[i] = c[j]
            c[j] = -1 if (signs >> (i + tau - N)) & 1 else 1
        if ok:
            return c
        want *= 2


def _hint_unpack(y, k, omega):
    """Algorithm 21: the hint, or None when the encoding is not the canonical one."""
    h = [[0] * N for _ in range(k)]
    index = 0
    for i in range(k):
        end = y[omega + i]
        if end < index or end > omega:
            return None
        first = index
        while index < end:
            if index > first and y[index - 1] >= y[index]:
                return None
            h[i][y[index]] = 1
            index += 1
    for i in range(index, omega):
        if y[i] != 0:
            return None
    return h


def _use_hint(h, r, gamma2):
    """Algorithms 36 and 40 on one coefficient."""
    m = (Q - 1) // (2 * gamma2)
    rp = r % Q
    r0 = rp % (2 * gamma2)
    if r0 > gamma2:
        r0 -= 2 * gamma2
    if rp - r0 == Q - 1:
        r1, r0 = 0, r0 - 1
    else:
        r1 = (rp - r0) // (2 * gamma2)
    if h == 1:
        return (r1 + 1) % m if r0 > 0 else (r1 - 1) % m
    return r1


def verify_internal(level, pk, m_prime, sig):
    """Algorithm 8 on the formatted message M'. True or False."""
    if level not in PARAMS:
        raise ValueError("ML-DSA is 44, 65 or 87")
    for name, v in (("public key", pk), ("message", m_prime), ("signature", sig)):
        if not isinstance(v, (bytes, bytearray)):
            raise TypeError("%s: bytes" % name)
    pk, m_prime, sig = bytes(pk), bytes(m_prime), bytes(sig)
    k, ell, tau, lam, gamma1, gamma2, beta, omega = PARAMS[level]
    if len(pk) != PK_BYTES[level] or len(sig) != SIG_BYTES[level]:
        return False
    rho = pk[:32]
    t1 = [_unpack(pk[32 + 320 * i:32 + 320 * (i + 1)], 10) for i in range(k)]         # pkDecode: 10 bits a coefficient
    cl = lam // 4
    zbits = gamma1.bit_length()                                                       # 18 or 20 bits a coefficient
    zlen = 32 * zbits
    c_tilde = sig[:cl]
    z = [[gamma1 - x for x in _unpack(sig[cl + zlen * i:cl + zlen * (i + 1)], zbits)] for i in range(ell)]
    h = _hint_unpack(sig[cl + zlen * ell:], k, omega)
    if h is None:
        return False
    if max(abs(x) for p in z for x in p) >= gamma1 - beta:
        return False
    tr = hashlib.shake_256(pk).digest(64)
    mu = hashlib.shake_256(tr + m_prime).digest(64)
    c_hat = _ntt(_sample_in_ball(c_tilde, tau))
    z_hat = [_ntt(p) for p in z]
    w1 = bytearray()
    wbits = ((Q - 1) // (2 * gamma2) - 1).bit_length()                                # 6 or 4 bits a coefficient
    for r in range(k):
        acc = [0] * N
        for s in range(ell):
            a = _rej_ntt_poly(rho + bytes((s, r)))
            zs = z_hat[s]
            for j in range(N):
                acc[j] += a[j] * zs[j]
        t_hat = _ntt([x << D for x in t1[r]])
        w = _ntt_inv([(acc[j] - c_hat[j] * t_hat[j]) % Q for j in range(N)])
        hr = h[r]
        v = 0
        for j in range(N):
            v |= _use_hint(hr[j], w[j], gamma2) << (wbits * j)
        w1 += v.to_bytes(32 * wbits, "little")
    return hashlib.shake_256(mu + bytes(w1)).digest(cl) == c_tilde


def verify(level, pk, message, sig, context=b""):
    """Algorithm 3, ML-DSA.Verify (the external interface, pure: no pre-hash). True or False."""
    if not isinstance(context, (bytes, bytearray)):
        raise TypeError("context: bytes")
    if len(context) > 255:
        raise ValueError("context longer than 255 bytes")
    if not isinstance(message, (bytes, bytearray)):
        raise TypeError("message: bytes")
    return verify_internal(level, pk, bytes((0, len(context))) + bytes(context) + bytes(message), sig)


class Disagreement(Exception):
    """The two implementations of ML-DSA.Verify gave different answers on the same input: an internal error of the
    verifier (SPEC 36.4), never a verdict."""


def _native(level, pk, message, sig, context):
    """`cryptography`'s answer (True or False), or None when the package or its ML-DSA is not here."""
    try:
        from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
        from cryptography.hazmat.primitives.asymmetric import mldsa
    except ImportError:
        return None
    cls = getattr(mldsa, "MLDSA%dPublicKey" % level, None)
    if cls is None:
        return None
    try:
        key = cls.from_public_bytes(pk)
        if context:
            key.verify(sig, message, context)
        else:
            key.verify(sig, message)
    except InvalidSignature:
        return False
    except UnsupportedAlgorithm:
        return None
    except ValueError:                           # a public key of another length
        return False
    return True


def verify_checked(level, pk, message, sig, context=b""):
    """-> (True or False, 'python' or 'python+cryptography'). The answer is this file's; when `cryptography` has
    ML-DSA here its answer is asked too and must be the same, else Disagreement. The package can therefore turn an
    answer into an error and never into another answer (SPEC 36.4)."""
    ours = verify(level, pk, message, sig, context)
    theirs = _native(level, bytes(pk), bytes(message), bytes(sig), bytes(context))
    if theirs is None:
        return ours, "python"
    if theirs is not ours:
        raise Disagreement("ML-DSA-%d: this file says %s, cryptography says %s" % (level, ours, theirs))
    return ours, "python+cryptography"
