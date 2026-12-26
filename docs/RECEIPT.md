# Signed receipt of a guaranteed computation — format `rigorous-levels-receipt/1`

Written before the code (prototype of 2026-12-19; released in 0.6.0). `src/rigorous_levels/receipt.py` follows this text;
where the two differ, the code is wrong.

## 1. What a receipt says, and what it does not

A receipt is a record (`rigorous-levels-record/1`, `src/rigorous_levels/record.py`) signed by one or two keys. The
signature says **who** put their name under that record, and that the record has not changed since. It does not say
that the intervals hold: that comes only from recomputing the record (`verify --recompute`, or `record check`), which
any reader can do offline with this package. `signed_at` is declared by the signer and proven by nothing; a time
proof comes from a timestamp (RFC 3161) or a transparency log over `record_sha384` (for example pq-scitt), outside
this format.

## 2. The object

A JSON object with exactly these members (any other member, a missing one, a duplicate key, NaN or Infinity, more
than 2 MiB or 32 levels of nesting: refused; the command line reads regular files only, a FIFO or a device is refused):

| member | value |
|---|---|
| `format` | `"rigorous-levels-receipt/1"` |
| `registry` | `"omega-registry/1"`: the version of the closed list of algorithms (common core `nucleo/registry.py`, 0.6.0) that names the algorithms below and their dates |
| `suite` | one of `["Ed25519", "ML-DSA-65"]`, `["ML-DSA-65"]`, `["Ed25519"]` (closed list; the first is the default) |
| `signed_at` | `YYYY-MM-DDTHH:MM:SSZ`, a date that exists, UTC; declared by the signer |
| `record` | a record that passes `record.read_record` (closed form, no computation) |
| `record_sha384` | SHA-384 of the canonical form (§3) of `record`, 96 lowercase hex digits; it must match |
| `signatures` | a list with one entry for each algorithm of `suite`, in the same order: `{"alg", "public_key", "key_id", "signature"}` exactly, `alg` = that algorithm, `public_key` and `signature` lowercase hex of the exact length (Ed25519: 32 and 64 bytes, RFC 8032; ML-DSA-65: 1952 and 3309 bytes, FIPS 204 Table 2), `key_id` = SHA-256 of the public key bytes, lowercase hex, and it must match; an Ed25519 public key that RFC 8032 5.1.3 does not decode, that encodes a point of small order ([8]A = identity: with it a fixed signature verifies for every message) or of mixed order ([L]A not the identity) is refused (from 0.6.0 the rule "Ed25519 keys and R" of omega-nucleo-comune, copied in `_nucleo/`); an R that is not a point or is of small order makes the receipt INVALID with that reason (§4) |

SHA-384 for `record_sha384` because the identifier of something that must hold over 20 years is taken at 384 bits or
more (ETSI TS 119 312 V2.1.1, 2026-06, clause 5.2.2).

## 3. What is signed

Every signature of the suite signs the same bytes:

    b"rigorous-levels-receipt/1\n" + canonical({"format", "registry", "suite", "signed_at", "record",
                                                "record_sha384", "key_ids": [the key_id of each entry, in order]})

`canonical` = JSON with sorted keys, separators `,` and `:`, every non-ASCII character as `\uXXXX`, NaN and Infinity
refused (`nucleo/canonical.py`, `canonical_json_sorted_ascii`). Ed25519: RFC 8032 (pure, no context). ML-DSA-65:
FIPS 204 Algorithm 2/3 with the empty context. Because the suite and all the key ids are inside the signed bytes, one
signature taken out of a two-algorithm receipt is not a valid one-algorithm receipt, and a signature of another key
does not fit.

## 4. Verification

1. Form (§2): anything outside it is a refusal with the reason, exit 2, never a verdict.
2. Each signature is checked by the code of this package, standard library only (`_ed25519.py`, RFC 8032 5.1.7;
   `_mldsa_verify.py`, FIPS 204 Algorithm 3). When `cryptography` is installed and has the algorithm, it is asked too;
   the signature counts as valid only if every verifier asked says so (a disagreement is named in the reasons and
   makes the receipt INVALID: never an exception, never a vote). For Ed25519, an R (the first 32 bytes of the
   signature) that is not a point or is of small order adds its reason and makes the receipt INVALID, whatever the
   equation says (omega-nucleo-comune `r_problem`; from 0.6.0).
3. Every algorithm of the suite must verify (NIST IR 8547, October 2026, section 3.2.2: "the verification of the
   dual signature requires all of the component signatures to be successfully verified").
4. Keys: with trusted key ids given (`--trust`), every key of the receipt must be one of them, else INVALID; without
   them the result says `pinned: false` (the signature is valid for the key the receipt carries, whoever that is).
5. Calendar: the suite is judged at the year of the verification (default: the current UTC year; `--year`) with the
   registry: a suite with ML-DSA-65 has no end year; `["Ed25519"]` alone is `deprecated` after 2030 and `disallowed`
   after 2035 (NIST IR 8547 Table 2). `disallowed` makes the receipt INVALID; `deprecated` is said and is not a
   refusal. `sign` refuses a suite disallowed in the year of `signed_at`.
6. `--recompute`: the record is recomputed (`record.check_record`) and its verdict is given beside the signature's.

Exit status of `verify`: 0 VALID (and, with `--recompute`, REPRODUCED), 1 INVALID or not reproduced, 2 refused.

Command line (from 0.6.1): `--year` and `--signed-at` are given at most once, `--key` and `--trust` once for each key;
an empty value, a second value and a shortened option name are usage errors, exit 2. In 0.6.0 the last value won.

## 5. Keys

`keygen ALG FOLDER` (an empty folder name is refused from 0.6.1) writes a new 32-byte seed as 64 lowercase hex digits and a newline, in a new file of mode 0600
(on Windows an access list with this user alone), never over an existing file. `sign` reads such a file. Signing is
done by `cryptography` (Ed25519; ML-DSA-65 from its 32-byte seed, FIPS 204 Algorithm 1), never by the verification
code of this package; what is signed is verified again by this package before it is printed.

## 6. Versions

A change of this format, of the list of suites or of the registry version it reads is a new format name
(`rigorous-levels-receipt/2`), written here first. A receipt of version 1 stays readable by later versions.
