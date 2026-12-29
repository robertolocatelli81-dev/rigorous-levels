# Changelog

All dates are from the author's system clock (Europe/Rome). Releases: 0.3.0 on 2026-11-12 (GitHub release with attested wheel and sdist; on PyPI since 2026-11-14, the same files) and
0.3.1 on 2026-11-22 (GitHub release with wheel and sdist; on PyPI since the same day, the same files). 0.1.0 and 0.2.0
were never released. 0.4.0 on 2026-12-08 (GitHub release; on PyPI the same day, the same files). 0.5.0 on 2026-12-10
(GitHub release; on PyPI the same day, the same files). 0.5.1 on 2026-12-14 (GitHub release; on PyPI). 0.5.2 on 2026-12-20 (GitHub release; on PyPI the same day, the same files). 0.6.0 on 2026-12-20 (GitHub release;
on PyPI the same day, the same files). 0.6.1 is dated 2026-12-28; it is released when the tag `v0.6.1` has its GitHub
release.

## Unreleased

- **`guaranteed_levels(..., method="lehmann")`** (opt-in): two-sided bounds from float eigenvectors, exact Gram matrices and
  one proven eigenvalue count (Lehmann 1949; `docs/PROOF.md`, "Bounds from trial vectors"). Same guarantee, truncation
  included. On 200 transmons with E_J/E_C from 1 to 1e5: median 2.2 ms against 32 ms with "bisect", total 0.57 s against
  11.4 s (`bench/speed_lehmann_20261229.py`). The default method, and with it every record, is unchanged.
- **Two transmons coupled by g·n₁n₂** (`rigorous_levels.coupled_rotors`): `guaranteed_two_rotor_levels` and
  `guaranteed_zz`, the static ZZ shift as an interval with its four labels proven; equal qubits, whose labels are not
  defined, are refused. Domain g² < 64·E_C1·E_C2. Not covered: a fluxonium in the pair, three bodies, records of these results.
- **`guaranteed_from_scqubits`** also takes a `TunableTransmon` and a two-body `HilbertSpace` (two transmons, or one and an
  `Oscillator`) with one interaction of a closed list, recognised by the values of its operators; anything else is refused.
  For the transmons it now uses "lehmann": the ends differ from those of 0.6.1, both enclose the levels, and may be
  wider than those of 0.6.1 within the requested width.
- `rigorous_levels.receipt verify --year` takes four ASCII digits only; 0.6.1 also took `+2036`, `2_036` and digits of other scripts.
- `multiport.compare` and `assert_inside` accept the joint levels of a coupled system.
- CI: four macOS jobs instead of eleven: ARM64 with Python 3.10 and 3.14, macOS 15 on Intel with 3.12, macOS 26 on Intel with 3.14; the author runs
  3.10 to 3.14 on a Mac before a release. Linux and Windows are unchanged.

## 0.6.1 — 2026-12-28

No interval, record or receipt changes; the command lines refuse what they read in silence.

- **`rigorous_levels.receipt`**: `--year` and `--signed-at` given twice are a usage error (exit 2); in 0.6.0 the last
  one won, so `verify --year 2036 --year 2026` judged the suite in 2026. An option name cut short (`--yea`) is refused
  (0.6.0 read it as `--year`). `--key=--` ended in a traceback, exit 1, on Python 3.11. `keygen Ed25519 ""` wrote the
  seed in the current folder: an empty folder name is refused before a key is made.
- **`rigorous_levels.record`**: `make --append=--` and `--append " "` are refused; 0.5.0 to 0.6.0 opened a ledger with
  that name (on Python 3.11 `--append=--` was a traceback).
- **CI**: every week, and when `SOURCES.json` changes, the job `sources-drift` compares four of the pins of the CI and of
  the package (gitleaks, ruff, pq-scitt, the copied omega-nucleo-comune) with what their authors publish, and turns red when one has
  moved or cannot be read. The other versions pinned in `requirements/` are not among them: they are updated by hand.
  ruff is 0.17.8 (was 0.15.12).
- `tests/test_command_line_20261226.py` takes the parsers that `main` builds and tries every option empty, as `--opt=--`,
  twice and at every shorter length, and checks that nothing is written; a new option must be added to its table.
- **Common core copied**: omega-nucleo-comune 0.10.0 (tag `v0.10.0`, commit 4794457) in place of 0.7.0. This package
  verifies no time-stamp token and no RSA key, so it calls none of the functions added since (weak keys of a
  certificate path, `rsa_key_problem`, `token_time`); `ed25519_order` uses PyNaCl for the subgroup check when installed.
- The files the sandbox engines and the benches write as text have `\n` line ends on every system.
- CI: Python 3.10, 3.11 and 3.13 also on Windows, Linux ARM64 and macOS (there on `macos-latest`, ARM64; macOS 15 and the
  Intel runners stay at 3.12 and 3.14), which ran 3.12 and 3.14 alone. New: Windows on Arm, Python 3.12 to 3.14
  (numpy, scipy and qutip have no wheels there before 3.12); cryptography in the tests is 51.0.1 (was 50.0.1) and pq-scitt 0.5.0 (was 0.2.1).
- CI: at most 5 of the 11 macOS jobs at a time (`max-parallel`); the Windows jobs end after 120 minutes, as the macOS ones.
  The CI also runs every Thursday without a push.

## 0.6.0 — 2026-12-20

The prototype of 2026-12-19 (branch `prototipo-20261219`), with the common core 0.7.0 in place of the two checks it
wrote again.

- **Signed receipt** (`rigorous_levels.receipt`, format `rigorous-levels-receipt/1`, rule written first in
  `docs/RECEIPT.md`): a record signed with Ed25519 + ML-DSA-65 (or one of them); every signature covers the suite and
  all key ids, so one signature taken out of a hybrid is not a valid smaller receipt; `record_sha384` (ETSI TS 119 312
  V2.1.1 §5.2.2: 384 bits for over 20 years). Verification offline by the standard library (`_ed25519.py`, derived
  from agent-payment-chain; `_mldsa_verify.py`, copied from it) and, when installed, by `cryptography` too: a
  signature counts only if every verifier asked accepts it, a disagreement is INVALID with its reason, never an
  exception. The suite is judged at the year of the verification with the registry `omega-registry/1` of the common
  core (NIST IR 8547, October 2026: Ed25519 alone deprecated after 2030, refused after 2035). CLI `keygen` (seed file
  0600, never over an existing file), `sign`, `verify [--trust] [--year] [--recompute]`; exit 0 / 1 / 2.
- **Common core copied**: `src/rigorous_levels/_nucleo/` = omega-nucleo-comune 0.7.0 (tag `v0.7.0`, commit
  c4f8a55), by its `nucleo_sync.py`. The wheel carries it (`rigorous_levels._nucleo` with LICENSE, NOTICE, manifest).
- **Ed25519 keys and R of a receipt** (docs/RECEIPT.md §2): the core's `ed25519_order`, not a list of this package.
  A public key that RFC 8032 5.1.3 does not decode, of small order or of mixed order (a key plus a point of order 8)
  is refused with the form; the prototype refused the eight points of small order, left a key that RFC 8032 does
  not decode (x = 0 with the sign bit set, y >= p) to the equation (INVALID there, not refused), and read a key of mixed
  order. An R that is not a point or is of small order adds its reason to an INVALID verdict.
- **Files the command line reads** (`record._read_file`, also for `receipt`): the core's `read_regular`: a FIFO, a
  device or a folder refused without blocking; a file that grows, shrinks or is rewritten while read is refused (the
  prototype saw only growth); the bytes are read twice.
- `pyproject.toml`: the extra `receipt` asks for `cryptography>=50.0.0` (was 48.0.0): versions before 49.0.0 and
  50.0.0 are named by GHSA-jwv3-5hgf-82ww, GHSA-m2h6-j472-rp4c and GHSA-g6cj-pr64-35w5; the CI already installs
  50.0.1.
- **Speed, same results**: `_round_dyadic` finds its exponent from the bit lengths instead of one Fraction per step;
  on 120 seeded transmons (40 device regime, 40 wide range as cos φ, 40 as cos 2φ) the strings, N, prec and state are
  those of 0.5.2 in 120 of 120 (`bench/speed_20261219.py`, Python 3.14, the trees run old, new, new, old; median
  0.141 s against 0.163 s, total 70.4 s against 76.2 s), and the determinism hash is unchanged (`d566c74e…`). An empty interval there now raises ValueError (0.5.2 looped for ever; no caller reaches it).
- **`guaranteed_levels(method="predicted")`**, opt-in: the bisection is walked with the float estimates and only its
  first bracket and final cell are proven by counts; a walk that a count contradicts falls back to the bisection.
  Same guarantee; the same ends as the default when the bisection meets no uncertain count (measured: 120 of 120, and
  the same `prec`); `prec` may otherwise be lower. Median 0.065 s on the same 120, total unchanged (71.0 s): the
  slowest cases spend their time outside the bisection. The default stays "bisect", whose results the records compare.
- **Competitors measured on 2026-12-19** (`bench/competitors_20261219.py`, table in the README): scqubits 5.0,
  QuTiP 5.4.0, numpy, mpmath 1.4.1 and python-flint's rigorous `acb_mat.eig` at ncut 30 are wrong by more than
  1e-6 GHz on 50 of 240 levels; Arb's enclosure of the truncated matrix excludes the truth on 71 of 240.
- `check_tree.py`: a relative import inside `src/` is resolved against its package and checked like an absolute one
  (outside `src/` or above the package root it stays a defect; 3 new cases in the positive control); kind `copy` used
  for the common core and `_mldsa_verify.py`; `qutip` allowed for the bench only; git and gitleaks found by a relative path (Windows looks in the current folder first) are never run;
  FILE_LIST.tsv and the copies of the positive control are written with `\n` on every system.
- CI: the two test files are in every job, and each job checks that the signing tests ran.

## 0.5.2 — 2026-12-20

Security fix, Windows only: a program left in the folder from which a run is started could run outside the sandbox,
as `icacls.exe` (the `appcontainer` engine) or as `podman.exe`, `docker.exe`, `bwrap.exe` or `wasmtime.exe` (the engines
looked for in PATH).

- To grant the AppContainer SID access to the files of a run, `isolation._icacls` ran `["icacls", ...]`. For a bare
  name Windows looks in the folder of python.exe and in the current folder before System32, so a program named
  `icacls.exe` left in the folder from which a run is started would have run instead, with the caller's rights and
  outside the sandbox. Present since 0.3.0. icacls is now the one of the system directory, by its full path
  (`_icacls_exe`, GetSystemDirectoryW; if that directory cannot be read the engine is refused as missing). Other
  systems are not affected.
- The engine executables were looked for with `shutil.which`, which on Windows looks in the current folder before
  PATH (Python documentation of `shutil.which`), and on Windows the executable found is not checked for its owner: with
  `engine="auto"`, the default, `podman` is the first one tried, so a `podman.exe` left in that folder would have been
  started, with the caller's rights and outside the sandbox; so would a `docker.exe` or a `bwrap.exe` when the engines
  before them in the order are not usable (the probe of `bwrap` starts what was found, on any system; one that
  answers 0 is then taken as the engine), and a `wasmtime.exe` where the `wasm` engine is set up
  (`RIGOROUS_LEVELS_PYTHON_WASM`) and reached. Present since 0.3.0.
  Now `isolation._which`, the only place that looks for an engine: a result that is not a full path is set aside and
  `<engine>.exe` is looked for only in the folders of PATH that are full paths; none there is "not found", as before.
  Other systems are unchanged: there PATH is the caller's and the executable must be root-owned or listed in
  `RIGOROUS_LEVELS_TRUSTED_ENGINES`.
- `tests/test_multiport.py`, `TestIcaclsFullPath20261217`, on every system (the process, `GetSystemDirectoryW`,
  `os.name` and `shutil.which` are replaced): the icacls command starts with what `_icacls_exe` returns and a refusing
  icacls still raises; the path is the system directory + `icacls.exe` and a call that fails is SandboxMissing; an
  engine in the current folder is never the one returned. On Windows also the real icacls path (an absolute path to an
  existing file) and the real `shutil.which` with the four programs in the current folder. All four tests fail on
  0.5.1.
- README and CITATION.cff: the Zenodo DOI of 0.5.1, 10.5281/zenodo.25207188.

## 0.5.1 — 2026-12-14

The installed package changes only in its version number; the sdist also carries the new bench.

- CI and test requirements: on macOS x86-64 the tests used cryptography 48.0.1, which has
  CVE-2026-69247, CVE-2026-69248 and CVE-2026-69249 (fixed in 49.0.0 and 50.0.0). They now use 50.0.1 there too, built by
  pip from the sdist: cryptography has no macOS x86-64 wheel since 49.0.0.
- New bench `bench/bell_witness_exact.py` (in the sdist, not in the installed package): exact certificates for the two
  linear-cluster witnesses of Li, Hu, Deng, Scarani, "Cluster-State Witnesses of Finite-Speed Hidden Influences",
  arXiv 2608.05271v1 (2026-08-05), eq. 5 and 6. With the observables of the paper the largest eigenvalue of the Bell
  operator is 4+2*sqrt2 (LC4) and 6+4*sqrt2 (LC5): exact LDL^T in Q(sqrt 2), and (L - 1e-6)*I - W is not semidefinite.
  The bounds over their hidden-influence set (no-signalling distributions in which B and C are local given the early
  parties) are 6 and 10: the LP is solved in floats only to find a rational primal and a rational dual, and both are
  checked with fractions. A term outside the grammar (unknown party, setting other than 0 or 1, a party named twice, a
  coefficient that is not an integer), a matrix that is not symmetric and an LP that was not solved are refused, and
  the script exits with 1 if a certificate fails. `tests/test_bell_witness_exact.py` is in the jobs linux, linux-arm,
  macos, windows and free-threaded (3.14t, where numpy and scipy install from wheels) of ci.yml.

## 0.5.0 — 2026-12-10

### Fixed: the decimal strings of five modules could lie inside their interval (0.3.0, 0.3.1, 0.4.0)

`guaranteed_fluxonium_levels`, `guaranteed_sphere_levels`, `guaranteed_molecule_levels`, `guaranteed_levels_over_box`
and `mathieu_value` (`mathieu_a`, `mathieu_b`) wrote `Intervals.strings` / `MathieuValue.strings` as `str(float(end))`:
the shortest repr of the nearest float, whose decimal value can be above the exact low end or below the exact high
end. Measured on 2026-12-09 on 74 enclosures of these modules (seeded, `tests/test_strings_outward.py`): 83 of
their 148 strings lay inside the exact interval, in 54 of the 74 enclosures. A reader of the strings could get an
interval without the true value (by less than one unit in the last place of a float). The exact ends `low` and
`high` (Fractions) were right, and no verdict on levels read the strings (the multiport, the scqubits checks and
`assert_inside` compare with the exact ends; `reproduce` read an 8-character prefix of one Mathieu string).
The five modules now write the outward 24-digit decimals of `guaranteed_levels` (`2.15634009668066717531414e+0`, not
`2.156340096680667`): the format of these strings changes. 0 of the same 148 strings lie inside; the test fails on
0.4.0. On 51 seeded inputs of the five modules (GUARANTEED and WIDE) every other field of the result is identical
to 0.4.0. Consequences: the determinism hash of `reproduce --hash` changes (of the five modules only the sphere
enters it through its strings:
`d566c74e…`, was `4d7d61cd…`), `tests/test_determinism.py` fixes the new sphere strings, and the Mathieu claim of
`reproduce` reads the float of the low end instead of a prefix of the string. Found by the closed reader of the new
`record` module, which refused the strings of these modules.

### Fixed: `guaranteed_molecule_levels` with a small D > 0 did not return and ignored `deadline` (0.3.0, 0.3.1, 0.4.0)

With a centrifugal constant D > 0 the check that the outer bound g(N) is increasing looked at every N from L + 1 to
N_phys = max{N : N(N+1) < B/(2D)}, in exact arithmetic and without looking at the deadline: with B = 490 173 994.326
and D = 1e-12 (N_phys = 15 655 254 617) a call with `deadline=5` had not returned after 60 s on 0.4.0 (measured on
2026-12-09). The increment is a concave cubic on each side of the Zeeman step, so three values decide (the first N,
the last N before the step, the last N): the answer is the same on 203 748 seeded cases compared with the
step-by-step check (142 297 true, 61 451 false), and the call above returns GUARANTEED in 0.6 s. With the constants
of RbCs (N_phys = 1072) the enclosure of the determinism hash is unchanged.

### Fixed: `DressedLevel.overlap_low` could be above the proven bound when the caller had raised flint's precision (0.4.0)

`guaranteed_dressed_levels` returned `float()` of the lower end of the proven overlap: the nearest double. At
flint's default precision (53 bits) that lower end is a double and the value was exact (0 of 60 proven labels above
the bound, measured on 2026-12-09); with `flint.ctx.prec` set to 64, 128 or 200 by the caller it was above the bound
in 10 of 20 labels each, by less than one unit in the last place. The proof of the label (overlap above 1/√2) is
made in Arb and was not affected. The value is now a double not above the bound.

### Fixed: on macOS a port could fail because of the folder the caller was in (sandbox-exec)

The sandboxed process started in the caller's working folder. When that folder is in a home, which the sandbox hides,
an import that needs the current folder got `PermissionError` and the port answered ERROR: `scqubits_transmon` with
scqubits 5.0, on all 8 macOS jobs of CI run 48453266764 (2026-12-10), the first with scqubits on macOS (qutip, which
scqubits imports, puts a relative folder on the import path when it cannot write in the home; reproduced on Linux on
2026-12-10 with `os.getcwd` made to fail). The process now starts in its own scratch folder, as it starts in /tmp under
bwrap, and its profile lets it read that folder when TMPDIR is in a home too (the rule is checked by a test; a run
with TMPDIR in a home was not made on macOS); `isolation.run` makes `work` and `out_path` absolute first.

### A record of a guaranteed computation, recomputable, for a signed ledger (pq-scitt)

New module `record` (standard library and this package only): `make_record(name, input)` runs one of the nine guaranteed
computations (`guaranteed_levels`, `guaranteed_coupled_levels`, `guaranteed_dressed_levels`,
`guaranteed_levels_over_box`, `guaranteed_fluxonium_levels`, `guaranteed_sphere_levels`, `guaranteed_molecule_levels`,
`mathieu_value`, `guaranteed_matrix_element`) and returns a record `rigorous-levels-record/1`: the inputs (floats as
their Python repr, exact and reversible), the producing version and the result (the decimal strings of the enclosures;
Fractions as `p/q` where the package keeps no strings; the label, index, interval and proven overlap of each dressed
label, or its refusal). The form is closed: an unknown or missing key at any level, a float that is not its canonical
repr, a fraction not in lowest terms, a wrong type, a repeated JSON key, NaN, nesting beyond 32 (brackets inside strings
not counted) or more than 1 MiB is refused with the reason; `producer` is declared, not proven: its package must be
`rigorous-levels`, its two versions (this package, python-flint) 1 to 64 printable ASCII characters without spaces.
`check_record` recomputes with the installed version: `REPRODUCED` (identical), `CONTRADICTED` (an enclosure disjoint
from the recomputed one) or `NOT_REPRODUCED` (anything else, with the reasons, among them whether each interval of the
record contains the recomputed one); with any of the three, a record that names another version of this package or of
python-flint has the two versions in its first reasons. `ledger_entry` / `read_ledger` write and check the
hash-chained JSONL entries {idx, ts, data, prev_hash, self_hash} that `pq-scitt verify-ledger` checks and `pq-scitt
export` signs (idx is an integer: 0.0 is refused, as pq-scitt fails it). Command line: `python -m
rigorous_levels.record make SPEC [--append LEDGER]`, `check FILE` (exit 0 REPRODUCED, 1 otherwise, 2 refused; the
output is ASCII). `make --append` reads, checks and extends the ledger under the writers' lock that pq-scitt 0.2.1
takes (`LEDGER.scrittori.lock`, which stays next to the ledger): two appends at the same time wait for each other.

Measured on 2026-12-09 (preregistered criteria): the nine computations REPRODUCED; a ledger of their nine records `PASS`
with pq-scitt 0.2.1 and its ML-DSA-65 export verified (10 leaves), one bit changed at 6 positions of each leaf refused
60 times of 60 (`firma_receipt_non_valida` 40, `cbor_tag_ignoto` 10, `header_protetto_fuori_profilo` 10), one interval
changed in the ledger `FAIL`; a shifted interval `CONTRADICTED`, a widened one `NOT_REPRODUCED` with "contains"; of 600
random mutations of records the reader refused 509 and raised nothing else, and the 17 mutated results that kept the
form were recomputed, none `REPRODUCED`. Six `make --append` started at once on one ledger, 8 rounds: 48 exits 0 and 8
valid ledgers of 6 entries (without the lock: 2 of the 8 ledgers had the same idx twice, with exit 0 from the writers,
and were refused by every later `check` and `--append`). 792 ledgers with one field of one entry changed (chain
recomputed or not): none accepted by `read_ledger` that `pq-scitt verify-ledger` fails (5 before the type of idx was
checked). 1 188 inputs at the edges of the form (in every numeric field integers from −2^53 to 2^53 and floats from
5e-324 to 1.8e308; 64 harmonics, 64 labels) with a deadline of 5 s: 366 results and 822 refusals on 2026-12-09 (the
refusals of the deadline are among them, so the split depends on the machine), no other exception, none more than 2 s
beyond the deadline. The decimal strings of a record have an exponent of at most 4 digits and its fractions at most 2048
digits per term (a result with a longer exact end is refused by `make`: a matrix element with n_g = 1e-300). The CI
installs pq-scitt 0.2.1 from its release wheel (sha256 of its SHA256SUMS, attestation checked) and runs the signed round
trip on Linux, macOS, Windows and in the free-threaded job (cryptography 50.0.1 has cp314t wheels); a job fails if the
round trip was skipped.
The CI also has macOS 15 (macos-15, ARM64) and macOS on Intel (macos-15-intel and macos-26-intel), each with Python
3.12 and 3.14; macos-latest is macOS 26 on ARM64 only. On Intel cryptography is 48.0.1: from 49.0.0 on there is no
macOS x86-64 wheel. pq-scitt 0.2.1 declares cryptography>=50.0.1, so there it is installed with `--no-deps`.
The first run on macOS 15 Intel (48398610886) was red on one test, `test_remove_tree_top_folder_never_through_a_link`: the
test renames a folder of mode 000 to put a link in its place, and macOS 15 refuses to rename a folder whose owner has
no write permission (modes 000 and 0500: `PermissionError`, on ARM64 and Intel; macOS 26 and Linux allow it; measured
on 2026-12-10). The link was never put there, and `remove_tree`, which never raises, hid the error. The test now
removes the empty folder instead of renaming it, and fails if the swap did not happen. `remove_tree` is
unchanged: it gives a folder the owner's rwx before it renames it.
Unused imports and one unused variable removed (5 modules, 3 test files); `test_fluxonium.py` and `test_mathieu.py` had
a class after `unittest.main()`, which `python tests/test_mathieu.py` did not run (the CI, with `-m unittest`, did). The
CI runs `ruff check` (0.15.12) with the rules of `pyproject.toml`.
The CI tests scqubits 5.0 (released on 2026-12-07) on Python 3.11 and later, on macOS too (4.3.1 required scipy ≤ 1.13.1
there and its tests were skipped), and 4.3.1 on Python 3.10; a Linux x86-64, macOS or Windows job fails if the
scqubits tests were skipped. The counts of the README on scqubits, measured again with
5.0, are the same. `docs/PROOF.md`: prior art searched again on 2026-12-10.
The sdist now holds `examples/` and `CITATION.cff`: `tests/test_examples.py` runs the scripts of `examples/`, which the
sdist of 0.4.0 did not have (file list of the sdist on PyPI read on 2026-12-10), so that test failed from the unpacked
archive.

## 0.4.0 — 2026-12-08

### A transmon coupled to a resonator: guaranteed joint levels and proven dressed labels (2026-12-06)

New module `coupled_resonator`: H = 4E_C(n − n_g)² + Σ c_m cos mφ + Ω a†a + G n(a + a†), the model of Willsch et al.
(Nat. Phys. 20, 815 (2024); dataset doi:10.26165/JUELICH-DATA/LGRHUH, CC0). `guaranteed_coupled_levels` encloses the
lowest joint levels with the truncation of both the charge and the photon basis included; `guaranteed_dressed_levels`
gives the level carrying a label (photons, j) only with a proof that its true eigenvector overlaps the true bare state
by more than 1/√2 (the argmax label of their code, unique), otherwise a `Refusal` with the reason. The argument is in
docs/PROOF.md, "Transmon coupled to a resonator": Rayleigh–Ritz above; Young on the pairs that cross the border and the
completion of the square εΩa†a + Gn(a + a†) ≥ −(G²/εΩ)n² below (domain: 4E_C > G²/(εΩ), ε = 1/8); LDLᵀ counts in Arb.
Outside that domain the call is refused at once with the reason (for G²/Ω > 4E_C the operator is not bounded below);
`N`, `K`, `deadline`, `k` and the labels are closed like the other entry points (anything else is `OutOfDomain`, an
overflow of a float estimate included). The condition is necessary, not a promise of speed: on the devices measured
below 8G²/Ω is at most 5 % of 4E_C; at E_C 0.3, E_J 15, Ω 6, four levels, width 1e-6, G = 0.5 (28 % of the limit)
takes 2 s and G = 0.7 (54 %) does not end within 120 s.

Measured on 2026-12-06 on the 24 devices of that dataset, three potential models each (E_J; E_J, E_J2; E_J…E_J4),
n_g = 0 and ½ (preregistered before the measurements):

- 144 of 144 calls GUARANTEED, 16 joint levels each, 0 of 2304 levels outside a numpy reference on |n| ≤ 40 and 40
  photons; widths ≤ 2.5e-10 GHz; median 10.7 s, at most 19 s per call (one core).
- Labels f01…f07 and fres1…fres7 (15 labels, 72 models, two n_g): 2159 of 2160 proven; every transition built from
  them, averaged over the two n_g as in the article, holds the value of the published model at high truncation (0
  outside; widths ≤ 5e-10 GHz; the transition that needs the refused label is not built). The one refused:
  model E_J…E_J4 of IBM9 at n_g = ½, label (1, 4), a level mixed over several states (true overlap 0.58).
- The two lemmas of the lower bound on 1188 parameter boxes: 0 violations; three mutants of the proof (the photon
  Young term with the wrong sign, L_out without −γn², the photon region without the cosine bound) break them in 1188,
  26 and 454 cases (tests/test_coupled_resonator.py keeps a smaller grid with two of these mutants, pins `_l_out`
  term by term to the formula and the matrices of the counts to H and B at bases where the border terms matter).
- scqubits 4.3.1 `HilbertSpace` (Transmon + Oscillator), the same H, model E_J, devices KIT, ENS and IBM0, the 14
  transitions f01…f07 and fres1…fres7 averaged over n_g = 0 and ½ as in the article: at the truncation of the article
  (ncut 14, 9 Fock states, 12 bare levels) 7, 9 and 5 of 14 lie outside the guaranteed intervals (largest distance
  5.5 kHz, 35 kHz, 0.16 kHz), at ncut 10, 5 Fock states, 8 levels 13 of 14 (up to 32 MHz), at ncut 30, 20 Fock
  states, 20 levels none; scqubits gave no warning in any run. At the
  article's truncation the distances are far below the measurement uncertainty (about 1 MHz); what the intervals add
  is the bound itself, which a converged-looking float result does not carry.

### The host watchdog's peak is the run's own, not the host's (2026-12-04)

`isolation.run_watched` (the memory cap of the sandbox-exec engine) read the peak after the exit from `wait4` on the
process it started. On Linux that peak starts at the resident size of the process that forked it, the host: measured
here on Python 3.11, a host holding 300 MiB made `python -c pass` give "memory: peak 366 MiB resident over the mem_mib
cap of 200 MiB". A big host refused small runs; nothing over the cap was let through. On macOS, where this engine
runs, the same was not measured. Now a small launcher (`python -I -S`) starts the command, waits for it and writes its
`wait4` peak to a pipe the command does not inherit; its exit code or signal (SIGKILL and SIGPIPE too) becomes the
launcher's, and the command gets the environment the caller gave, entry by entry (Python adds `LC_CTYPE` to its own),
and the default action of SIGPIPE and SIGXFSZ, which Python ignores.
The launcher's own resident size (about 10 MiB) remains a floor of the peak and is counted in the sampled group. No
report (the launcher killed) gives "memory: no peak reported by the launcher (host watchdog)"; a command that cannot
be started gives return code 127 and "launcher: the command could not be started (host watchdog)", where the earlier
code raised `OSError`; a timeout stays a timeout (no peak is read after it).
Tests: the same run under a 300 MiB host is accepted, a short peak that no sample sees is still caught from the
report, signals 15, 9, 13 and 25 are passed on, a missing command is refused with and without a cap, a timeout under a
cap is a timeout, the environment and the open descriptors of the command are the caller's, none is left open in the
host. Mutant: a launcher that reports 0 fails the test.

### Tests that could not fail, or failed for the machine (2026-12-04)

- `test_stdout_illimitato_non_entra_in_memoria` compared the peak before and after; after an earlier test had
  raised the peak, the difference was 0 whatever happened (measured: 300 MiB allocated after a 400 MiB peak, delta 0).
  On Linux the peak is now reset first (`/proc/self/clear_refs`) and read from `VmHWM`; same case, delta 299 MiB.
- `test_s2_scrittura_e_home_bloccate` failed where the user site-packages is under the home: bwrap creates that path
  inside its `/home` tmpfs, so the home is listable though none of its files is there. The test no longer mounts a
  site-packages under the home (this port needs none). Mutant: the real home bound read-only makes it fail.
- `test_generative_inputs` did not load without python-flint (`GI` used in a class body); it uses
  `MP.OutOfDomain`, the same class.

## 0.3.1 — 2026-11-22

Defects of the multiport's isolation corrected (below). The public API (`rigorous_levels.__all__`), the request and
output files of the port contract and its name "rigorous-levels-port/0.3" are those of 0.3.0; what changes for a
port is §6.7 of `docs/PORT_CONTRACT.md`: a run that changes its read-only work folder now gives `ERROR`.

### The work folder must be unchanged after the run, otherwise the outputs are ERROR (2026-11-20)

Rule written first in `docs/PORT_CONTRACT.md` §6.7. Up to this change an entry in the work folder that the library did
not put there (the folder is read-only for the port) was ignored and then removed by `shutil.rmtree`, and the port's
output was accepted. Measured on the code before this change with the engine replaced (`_run_engine` writes a valid
output, then plants or changes something in the work folder, as a run able to write into `/work` would): 22 of 22
cases gave `OK`, as the control with nothing planted (a file, a hidden file, a name that is not UTF-8, a folder, a folder with a file, a symbolic link to a
file of the user, a dangling one, one to a folder, a hard link to a file of the user, a FIFO, a socket, the mode of
`port_runner.py` and of the folder changed, `request.json` rewritten with the same size and time or made longer, its
time changed, a second name made for it outside, `output.json` removed, `port_runner.py` replaced, `stderr.txt`
replaced by a link, an entry created and removed, the same with the folder's time set back). Now `isolation.run`
records the folder before the run and reads it again after it: 21 of the 22 give `ERROR` with the reason
"work folder changed during the run (it is read-only for the port): " followed by the entries named (kind, mode,
inode, number of names, owner, size, time, content; up to 20, the others counted), for every output of a batch,
before the timeout and the host caps; the last one, with the folder's time set back by the port, stayed `OK` in that
first version and gives `ERROR` since the review below; the control stays `OK`. Script: `prova_D1.py` in the author's
notes of 2026-11-20.

Same class, found on the way and changed: `_copy_run_stderr` wrote the wasm run's standard error into
`<work>/stderr.txt` with `open(dst, "wb")`, which follows a link: with that name replaced by a symbolic link to a file
of the user, the file's content was replaced by the run's standard error (measured on the code before this change).
Now it opens it with `O_NOFOLLOW` and without `O_TRUNC`, writes only into a regular file with one name, and truncates
through the descriptor. And the wasm engine sets back, after the run, the modes it recorded before it, each only on the
file it was recorded for (before: 0644 on every file and 0755 on the folder, which is created 0700).

In that first version `tests/test_multiport.py` `TestWorkFolderClosed20261120` had 13 tests (every kind of entry and change named, 23 kinds on
Linux; batch, timeout and cap precedence; 57 entries, 20 named and 37 counted, the same reason whatever order the
folder is listed in; 60 seeded random sets of changes and names; the time-set-back limit; a folder that cannot be read
again; the content read only from the file recorded; the wasm modes, twice; the copy of stderr; the real engines
available leave the folder unchanged). On the code before this change 11 of the 13 fail (the control and the
real-engine test pass); 25 mutants of the changed lines of `isolation.py`, 25 killed (2 alive at the first round, the
order of the listing and the identity of the hashed file: covered by the two tests added for them). Two earlier tests changed: `test_vouched_engine_named_in_the_description` now gives `run()` a
real folder, and the stderr test with `O_NOFOLLOW` counts the second `os.open` (the copy) and no longer reuses the
copy of the call before. Not measured: Windows, macOS and the container engines (CI jobs); whether a WASI guest under
wasmtime can write into `/work` (wasmtime is not installed where this was measured).

Review of that change (2026-11-21), measured on its code with the engine replaced, then on the code of this review
(Python 3.11, Linux, btrfs; §6.7 revised before the code):
- six changes gave `OK`: an extended attribute on `request.json` and on the folder, the content of `port_runner.py`
  changed and set back with its times, a second name of `request.json` made and removed, an entry created and removed
  with the folder's time set back, the access time of `request.json` changed. They all move the status-change time
  (`st_ctime`), which a process cannot set: on POSIX it is now recorded for the folder and every entry but
  `stderr.txt`, the record ends when the file system clock has passed it, and the six give `ERROR` ("status-change
  time changed …"); for `wasm` it is recorded after the engine's own chmod and read before the modes are set back.
- `request.json` made a sparse file of 1 GiB / 4 GiB: the check read it all (1.10 s / 4.35 s); now a recorded file is
  hashed only at its recorded size and never beyond it (0.00 s).
- the last 600 bytes of `stderr.txt` for the reason of an output without levels were read by name after the check:
  with the name swapped for a link to a file of the user right after the check, that file's end was in the reason;
  now `read_stderr_tail` reads a regular file with one name only, the same inode as its `lstat`.
- where `O_NOFOLLOW` is missing (Windows, simulated by setting it to 0) the copy of the wasm run's standard error
  wrote through a link at `stderr.txt` into the file of the user; now the `lstat` decides and a link is not opened.
- removal: a work folder left 000, 0300, 0400 or 0500, or holding a folder left 000 or 0500, stayed in the temporary
  directory (6 of 6), and on Python 3.11 a tree of 1 200 or 5 000 folders one inside the other made `shutil.rmtree`
  raise `RecursionError` out of `run_port`. `isolation.remove_tree` removes them all without recursion and without
  following links (5 000 levels: 2.3 s), and tries again after 0.05, 0.1 and 0.2 s: with a process that outlived the
  run and kept writing in the folder for 0.25 s, one try left the folder in 103 of 150 runs, the tries in 0 of 150.
`TestWorkFolderClosed20261120` now has 24 tests: one of the 13 (the time-set-back limit, which now gives `ERROR`)
replaced, 12 added (the six changes above, a change made right after the record, the wasm status time, the size of
what is hashed, the tail of `stderr.txt` in `run_port` and `run_ports`, the copy of stderr without `O_NOFOLLOW` and
with a second name made after the `lstat`, the folder time without status time, the removal cases, the removal tried
again, the walk stopping when `..` is another folder). On the code before this review the 12 added fail (22
failures and 9 errors with the sub-cases), the 12 others pass. Mutants of the changed lines of `isolation.py` and `multiport.py`: 50
run, 46 killed at the first round; the 4 alive (no new try of the removal, the number of names of the copy's
destination, the tail and the removal in `run_ports`) killed after the tests named above were added or changed.

Second review (2026-11-21) of `isolation.remove_tree`, measured on the code of the first review (Linux, btrfs; the
cases on Python 3.11 to 3.14, the timed and the concurrent runs on 3.11; §6.7 revised first):
- a process that outlived the run and kept making folders one inside the other was followed down for as long as it
  ran: the removal returned 8.5 s after its start with such a process of 3 s, 19.5 s with one of 9 s (`run_port`
  with the engine replaced: 8.2 s with the one of 3 s). Now the whole removal stops 30 s after it began
  (`REMOVE_SECONDS`, checked at each folder and each entry) and the folder stays: 30.0 s with such a process of 20 s.
- the top folder left 000 got the owner's rwx with a chmod by name after an `lstat`: with the name swapped for a link
  between the two (it takes a process able to write in the temporary directory; measured with the swap injected), the
  folder of the user the link named got the rwx. Now, on Linux, through an `O_PATH` descriptor opened with
  `O_NOFOLLOW`, as for the folders inside (macOS has no `O_PATH`: `fchmodat` by name without following a link, §6.7;
  not measured).
- a path given with a final `/` or `/.`, the top being a link to a folder of the user: what that folder held was
  removed (`shutil.rmtree` does the same; `run_port` and `run_ports` pass `mkdtemp` paths, which end with a name).
  Now a path whose last part is not a name is not removed.
Measured on the code of the first review and unchanged: nothing outside the tree was changed in 22 cases (links to a
folder and to a file of the user, hard links, a FIFO, a socket, modes 000 to 0600 at three levels, 3 000 folders one
inside the other, 20 000 files and 2 000 folders, a folder swapped for a link at its open, at its `O_PATH` open and
before its chmod, a folder moved out while the walk was below it) nor in 400 runs with a process swapping folders
for links, moving them out or taking their permissions away meanwhile; the status-change time gave no `ERROR` in 6 000 clean runs with
the engine replaced (bwrap, wasm) and in 480 `run_port` and 80 `run_ports` with the real `bwrap`, and saw all of
12 000 changes made and undone right after the record.
`TestWorkFolderClosed20261120` now has 29 tests: 5 added (the three changes above; a folder without permissions
swapped for a link at the `O_PATH` open and the modes given; `..` on another device) and one adapted to the new
argument. On the code of the first review the first three of the five fail; the other two cover lines of that code
whose mutants were alive (the `O_PATH` open without `O_NOFOLLOW`, rwx given to everyone, `..` compared by inode
alone). Mutants of the lines of the removal and of the status time: 24 run, 23 killed; the one alive (the clock wait
on the folder's time alone) is equivalent where `run()` calls it: no entry had a status time later than the folder's
in 3 000 runs and in the 259 records made by the tests.

Linux without `/proc` (2026-11-21, §6.7 first): there a folder left 000 (the top or one inside) stayed, because the
only way to give it rwx without following a link was an `O_PATH` descriptor through `/proc/self/fd` (`os.chmod` is
not in `os.supports_follow_symlinks` on Linux: Python 3.11 to 3.14, measured). Now `fchmodat2` with
`AT_SYMLINK_NOFOLLOW` (Linux 6.6 and later; x86-64 measured here on 6.6.147, arm64 by the same system call number,
not measured) through ctypes: measured with `/proc` hidden from the code, the top and an inner folder left 000 are
removed, a link swapped in before that call is not followed (`EOPNOTSUPP`, the folder of the user stays 0500), and
without `fchmodat2` either the folder stays and nothing raises (`test_removal_without_proc`,
`test_owner_rwx_without_proc_exactly`: 0700 exactly on a folder 000, a file left as it is, `EOPNOTSUPP` on a link;
`TestWorkFolderClosed20261120` has 31 tests). Mutants of the lines of this change and of the second review (the time
cap, the path check, `fchmodat2`): 14 run, 11 killed at the first round; the 3 alive (the error of `fchmodat2`
ignored, rwx given to all, a file given rwx) killed by the second of those tests.

Third review (2026-11-21), same paragraph of §6.7: `fchmodat2` was called by name after an `lstat`. A link put
there in between was refused (`EOPNOTSUPP`), but a second name of a file of the user put there in between took the
mode (measured with the swap injected, with `/proc` hidden and in a bubblewrap sandbox without `/proc`: 0640 became
0700, and 0777 when the folder had been left 077). Now the folder is opened with `O_PATH | O_DIRECTORY | O_NOFOLLOW`
and `fchmodat2` is called on that descriptor (`AT_EMPTY_PATH`), as with `/proc`: with the same swaps the file and
the folder of the user keep their modes. Without ctypes the call raised `ImportError` out of `remove_tree`: now the
folder stays and nothing raises. The system call number 452 was read in the tables of the kernel (kernel.org,
2026-11-21): x86-64, i386, the generic table (arm64) and 32-bit arm have it; the code runs it only where the machine
is `x86_64` or `aarch64` (`test_fchmodat2_only_where_its_number_was_read`). `test_removal_without_proc` and
`test_owner_rwx_without_proc_exactly` rewritten for this; `TestWorkFolderClosed20261120` has 32 tests. Those two
tests are skipped where `fchmodat2` does not work (a kernel before 6.6: before this they failed there, measured with
the call made to fail with `ENOSYS`), and the `linux` and `linux-arm` jobs of `ci.yml` fail if
`test_removal_without_proc` is skipped there.

The tests left temporary homes in TMPDIR: the 20 modules of the CI on Python 3.11 in an empty TMPDIR left 12 folders
(7 `home_prova_*` from `runner_direct` in `test_multiport.py`, 5 `home_example_*` from `test_examples.py`; measured on
the tree before this change), and leave 0 now. The `linux` job of `ci.yml` runs the tests in an empty TMPDIR and fails
if anything is left there but the folders podman makes for itself when it finds no runtime directory
(`containers-user-<uid>`, `podman-run-<uid>`, `storage-run-<uid>`: names read in the sources of podman 4.9.3 and of
containers/storage 1.51.0 and 1.53.0; not measured, podman here has a runtime directory).

### The wasm engine no longer changes the mode of what a link in the work folder names (2026-11-20)

`isolation._run_wasm` made the files of the work folder read-only for the run (0444) and writable after it (0644)
with `os.chmod` on every name `os.walk` lists among the files. `os.walk` lists a symbolic link to a file among the
files and `os.chmod` follows it. Measured on 0.3.0 with the engine replaced (probe and `_run` substituted, the link
planted the way a run able to write into `/work` would plant it): a link in the work folder to a 0600 file of the user
left that file 0644; a dangling link made the run end with `FileNotFoundError`. The work folder is made 0555 for the
run, so a run under a user without the right to write there cannot plant a link; a run as root can.

Now the mode is changed only for a regular file: the name is checked with `lstat`, opened with `O_NOFOLLOW` and
`O_NONBLOCK`, and changed with `fchmod` on the descriptor only if it is the same regular file (device and inode);
a link, a FIFO, a socket or a device is left as it is (`lstat` + `chmod` where `O_NOFOLLOW` or `os.fchmod` is
missing: Windows). `tests/test_multiport.py` `TestWasmChmodNoFollow20261120`: six kinds of entry planted before or
during the run, four names swapped in after the check, and the calls made (3 tests; on the code of 0.3.0 the 12
cases of the first give 2 failures, the link to a file, and 2 errors, the dangling link, and the other two fail
because the checked change does not exist there). 11 mutants of the changed lines, 11 killed.

Review of the same day, with the engine replaced in the same way. A hard link is a regular file: a hard link in the work
folder to a 0600 file of the user still left that file 0644 with the change above, so a file with more than one name
(`st_nlink != 1`, at the `lstat` and at the `fstat`) is left as it is too; the files the library puts in the work folder
have one name. And `_run_wasm` copied `stderr.txt` out of the folder the run can write (`/out`) with `shutil.copy`: with
that name replaced by a symbolic link to a file of the user, the file's bytes were copied (the last 600 go into the
reason of an output without levels); with the name removed, or replaced by a folder or a FIFO, `FileNotFoundError`,
`IsADirectoryError` or `shutil.SpecialFileError` left `_run_wasm`. Now `_copy_run_stderr` reads it only as a regular
file with one name (`lstat`, `O_NOFOLLOW | O_NONBLOCK`, the same device and inode) and otherwise writes one line, "the
stderr file of the run was not read", with the reason. `TestWasmHardLinkAndStderr20261120` (4 tests: a hard link planted
before or during the run, a second name made after the `lstat`, six replacements of `stderr.txt`, the same without
`O_NOFOLLOW` and with the name swapped after the `lstat`); on the code of the change above the first three
fail (9 failures with the sub-cases: 2, 1 and 6) and the fourth ends in an error (`_copy_run_stderr` is not there). 13
mutants of the lines of this review, 13 killed. Not measured: whether a WASI guest under wasmtime can make such links or
remove that file (wasmtime is not installed where this was measured).

### Fixed after the CI run on fa427b0: Linux and ARM, macOS, Windows (2026-11-22)

CI run 44990914827 on fa427b0: 15 of 16 jobs failed (only free-threaded passed). The causes, measured:

- Code, all platforms: `port_runner.py` was put in the work folder with `shutil.copy`, which copies the mode of the
  installed file as well (0666 on the CI runners, read from the reason of the failure). Now `shutil.copyfile`: the
  content only, the mode the umask gives, as for `request.json` (sentence added to `docs/PORT_CONTRACT.md` §6.7). The
  Linux test changed that mode to 0666, which was no change there, and replaced the file with one made under the
  umask (2 failures on each Linux and ARM job). New test: the installed file 0755, 0666 and 0600 gives the same mode
  as `request.json` (on the code before: 3 failures).
- Code, macOS: the removal of the work folder walked down and back up through `..`, one folder at a time. On macOS
  5 000 folders one inside the other, made by the test through descriptors in 43 s and 53 s (Python 3.14 and 3.12), were
  not removed within the 30 s cap (the walk stopped, the folder stayed), while 1 200 were; on Linux (CI) the whole test,
  all its cases, takes 0.65 s. Now no step is more than two levels below the top and `..` is never opened: each folder inside a folder of
  the top is given the owner's rwx and moved up into the top, then emptied in its turn (§6.7, rule of 2026-11-22). The
  tests of the walk back up through `..` (the parent moved, the parent on another device) are replaced by one that
  counts the levels opened and the `..` opened (on the code before: `..` opened 61 times for the 61 folders of the
  test) and checks that every move goes into the top. 7 mutants of the new lines: 4 killed at once; 1 (no time check
  at each folder of the top) killed after a case added to the test of the 30 s cap; 2 taken out of the code as
  equivalent. One was not:
  the names of the moves were `.rigorous_levels_rm_0`, `_1`, ... counted from 0 in each try, so a top holding only
  `.rigorous_levels_rm_0/x` (names the port can make) stayed: `x` was moved onto the name of its own parent, no round
  removed anything and each try began again from 0 (review of 2026-11-22; on the code before the walk down removed
  it). The names of the moves are now `.rigorous_levels_rm_` and 16 random hexadecimal digits, and a new test plants
  such names. The other (the round counted as progress after a move as well) gave the same folders left on 400 random
  trees with folders that cannot be opened. The review also added a test of a folder of the top that cannot be opened
  (the other folders are still removed) and a case of the 30 s cap checked at each move. Also found on the way:
  listing a folder a second time with `os.scandir` on the same descriptor returned it empty after a change (measured on
  btrfs, Python 3.12), so each listing opens a new descriptor of `.`.
- Code, macOS: whether `os.chmod` can change a name relative to a folder without following a link was read at each
  call; a test that replaces `os.chmod` to record the calls made it false, so the call watched never came. Now read
  once at import (a property of the platform).
- Tests, macOS: APFS counts every entry of a folder in its number of names, so the reason says "the folder: names
  6 -> 63, ..." there (accepted on macOS only); and the test of the top folder left 000 expects on macOS, which has no
  `O_PATH`, the documented `fchmodat` by name without following a link.
- Tests, Windows (19 failures): `os.chmod` there sets only the read-only flag (0600 reads 0666, a folder 0777), so the
  modes expected are now the ones read before the run; the victim file is written in binary (no `\r\n`); the generated
  names no longer end with a space or a period, which Windows drops from a name.
- Tests, every platform: `TestWasmChmodNoFollow20261120` and `TestWasmHardLinkAndStderr20261120` expected 0644 for
  `request.json` after the run, which only umask 022 gives (12 + 1 failures with umask 000 and with 077, measured
  locally); now the mode read before the run.

Measured locally (Linux, btrfs, Python 3.12): the CI list of test modules under umask 000, 022 and 077, 413 tests OK,
100 skipped (no container engines here).

## 0.3.0 — 2026-11-12 (first release; developed on branch dev-0.3 from 7beff99 since 2026-11-11)

### Name (2026-11-12)

The package was developed privately under the working name `qraft-ra` (never released). Before the first release it
is renamed `rigorous-levels`, a name that says what it computes: distribution `rigorous-levels`, module
`rigorous_levels`, environment variables `QRAFT_*` → `RIGOROUS_LEVELS_*` (`RIGOROUS_LEVELS_TRUSTED_ENGINES`,
`RIGOROUS_LEVELS_HOST_LIMITS`, …; `QRAFT_BERSAGLI_VENV` → `RIGOROUS_LEVELS_TARGETS_VENV`), port contract
`qraft-port/0.3` → `rigorous-levels-port/0.3`, AppContainer profile `rigorous-levels-multiport`. No alias for the old
names: nothing was published under them. The entries below keep the names they had when they were written.

Four limits of 0.2.0 were named by the author on 2026-11-11 and are closed or narrowed here (measurements in
README "Measurements" and in the author's report; every number re-measured on this tree, dates and versions stated).

### A. Tests that did not see what the CI saw

0.2.0 shipped two defects found only by GitHub's CI (user namespaces denied by AppArmor; a nesting limit left to
RecursionError, which depends on the stack size on Python 3.14). The class is closed, not the two cases:

- `bench/matrix.sh`: the whole suite against the installed package on every venv given, with the stack at its
  default, unlimited and 1 MiB, with the isolation engines present, with `bwrap` absent from PATH and with a fake
  `bwrap` that fails; every run in a fresh temporary HOME; one summary line per run plus the list of skips with
  reasons.
- CI: Linux x86-64 (3.10–3.14, stack default/unlimited/1 MiB, bwrap + podman + docker engines, each one's S1 test
  required to run), Linux ARM64 (3.12, 3.14; bwrap + docker), macOS (3.12, 3.14; everything that is not a sandbox
  plus the `sandbox-exec` engine, state of that tool measured on the runner), Windows (3.12, 3.14; everything that is
  not a sandbox plus the `appcontainer` engine), free-threaded 3.14t (pure-math modules, dependencies installed only
  from wheels). The jobs run when the branch is pushed: not yet.
- `tests/test_generative_inputs.py`: seeded random attacks on every public entry point (unknown keyword, wrong type,
  NaN/inf, bool, integers beyond float64, unicode, nested containers, numpy scalars) must give exactly the declared
  refusal; a valid input of the same family must pass (positive control); no public function accepts `**kwargs`.
  Defects it found in this tree before the fix (all fixed): `Rotor`, `spectrum`, `guaranteed_levels`,
  `mathieu_value` crashed with OverflowError on an integer beyond float64 instead of refusing it; `spectrum`
  accepted a non-integer `nmax_limit`; `SphericalRotor` accepted any |M| and `guaranteed_sphere_levels` any
  `L_limit`; `guaranteed_levels` accepted any `N_limit`; `mathieu_a/b` took `**kw`. Caps are now declared constants
  (`N_LIMIT`, `L_LIMIT`, `K_LIMIT`, `N_LIMIT` of the fluxonium, `NMAX_LIMIT`).
- Audit of the dependence on interpreter limits (recursion, float conversion of big ints, locale, dict order,
  encoding): no recursion in the parsers (the JSON depth is counted linearly), every float conversion of an input
  goes through a guard, `json.dumps` with `sort_keys` where a canonical form is needed, every file opened with an
  explicit encoding; `resource`, `socket`, `os.fork`, `os.kill` are optional in the runner (Windows, WASI).

### B. English API

Modules, classes, functions, keyword arguments, fields, states and error messages are English. Old → new:
`intervallo_garantito` → `guaranteed_intervals` (`livelli_garantiti` → `guaranteed_levels`, `Intervalli` →
`Intervals` with `low/high/strings/max_width/state/seconds`, `GARANTITO/LARGO` → `GUARANTEED/WIDE`,
`FuoriDominio/ArbAssente/TempoScaduto` → `OutOfDomain/ArbMissing/DeadlineExceeded`); `rotore_spettro` →
`rotor_spectrum` (`Rotore` → `Rotor` with `cosines/sines`, `spettro` → `spectrum`, `Spettro` → `Spectrum` with
`energies/error/floor/state`, `NON_CONVERGENTE` → `NOT_CONVERGED`, `IngressoRifiutato` → `InputRejected`);
`scqubits_adattatore` → `scqubits_adapter` (`spettro_scqubits` → `scqubits_spectrum` with `check=` in
`none/doubling/auto`, `unit=`, `engine=` in `process/sandbox`, states `UNCHECKED`, `OK_FLOAT_FLOOR`, origins
`absolute/relative/user/floor`, rule id `scq-threshold/1.0`); `rotore_sferico_garantito` → `spherical_rotor`
(`RotoreSferico` → `SphericalRotor`, `livelli_sfera_garantiti` → `guaranteed_sphere_levels`, `N_fis` → `N_phys`);
`molecola_iperfine_garantita` → `hyperfine_molecule` (`MolecolaSigma` → `SigmaMolecule` with `two_I1/two_I2`,
`livelli_molecola_garantiti` → `guaranteed_molecule_levels` with `two_MF`, `dimensione_settore` →
`sector_dimension`); `multiporta` → `multiport` (`Richiesta/Uscita/Verdetto` → `Request/Output/Verdict`,
`esegui_porta/confronta/valida_uscita/leggi_uscita` → `run_port/compare/validate_output/read_output`, verdicts
`INSIDE/INSIDE_TOLERANCE/OUTSIDE/NOT_COMPARABLE`, output states `OK/ERROR/INVALID`); `porte_runner` → `port_runner`;
`duffing_vs_transmon` (`errore_duffing` → `duffing_error`, variants `spectrum/koch`, `ErroreDuffing` → `DuffingError`).
The Italian modules remain as deprecated aliases (`qraft_ra._compat`): importing them or using any old name emits a
DeprecationWarning that names the replacement; keyword arguments are translated; the fields of the results have
Italian read-only aliases; `tests/test_deprecated_aliases.py` measures that the old names work and that the
English API is warning-free under `-W error::DeprecationWarning`.
Formats on disk changed with a new version declared first: the port contract is "qraft-port/0.2" (then
"qraft-port/0.3" with the batches of §8, the one accepted by 0.3.0)
(`docs/PORT_CONTRACT.md`, English keys, port names `numpy_rotor`, `test_*`, model types `cos_rotor`,
`sigma_molecule`; "qraft-porta/0.1" is refused); the threshold rule is "scq-threshold/1.0"
(`docs/THRESHOLD_RULE.md`, same content as "soglia-scq/1.0").
Not translated: test method names and test docstrings (prose, not API), kept from 0.2.0.

### C. Isolation beyond Linux (`qraft_ra.isolation`, the same contract for every engine)

- Engines, closed list with a declared order of strength (`ENGINE_ORDER`, docs/PORT_CONTRACT.md §6.0): `podman`,
  `docker` (OCI container: `--network none --read-only --cap-drop ALL --security-opt no-new-privileges`, non-root
  user, tmpfs /tmp, site-packages and work folder read-only, image taken only from the local store, kill on timeout
  from the host), `bwrap` (as in 0.2.0), `sandbox-exec` (macOS, deny-default Seatbelt profile: no network, reads
  everything except the user's homes, writes only the output file), `appcontainer` (Windows: AppContainer process
  through `CreateAppContainerProfile` / `PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES`, read grants to the
  interpreter and site-packages for the container SID, Job Object limits on memory, process count and CPU time),
  `wasm` (wasmtime + a CPython built for WASI: no sockets, only pre-opened folders, interpreter folder required
  read-only, `-W max-memory-size`, `-W timeout`).
- `run_port(request, engine="auto")` picks the first engine of the order whose fail-closed PROBE passes (engine
  executable present; containers: image present locally and, inside, only the `lo` interface, uid ≠ 0, read-only
  root; sandbox-exec/appcontainer/wasm: network closed, root not writable, home not visible); the engine used is
  named in `Output.sandbox`. Nothing degrades silently: no engine → `SandboxMissing` with every reason.
- Tests: the S1–S7 controls run once per engine available (`TestSandbox_<engine>` classes), skipped with the
  probe's reason otherwise; CI requires the S1 test of the expected engines to have run.
- Measured locally (Linux x86-64, 2026-11-11): bwrap 0.8.0 and podman 4.3.1 rootless pass S1–S7 (podman on cgroups
  v1 ignores `--memory`/`--pids-limit` with a warning: not relied upon, the runner's rlimits apply); wasmtime 50.0.1
  + CPython 3.15.2 WASI passes the controls that do not need numpy and has NO numpy, so no solver port can run there
  (declared; `test_s3_memoria`, `s6`, `s7`, scqubits tests skipped with that reason). NOT measured locally:
  docker, sandbox-exec, appcontainer, ARM64 (CI jobs written; they run after the push).
- Runner: `resource`, `socket`, `os.fork`, `os.kill` optional; `QRAFT_OUTPUT_DIR` for engines that cannot bind a
  single file into a read-only folder; `ok_then_crash` ends with `os._exit(137)` when SIGKILL is ignored (PID 1).

### D. Wider field with guaranteed intervals

- `parameter_balls`: E_C and the cosine coefficients as intervals (`RotorBall`, `guaranteed_levels_over_box`): the
  level over the whole box from two guaranteed computations (E_C ↦ λ_j non-decreasing; coefficients ↦ λ_j Lipschitz
  with constant Σ|Δc_m|, Weyl), docs/PROOF.md. Measured 2026-11-11 (`bench/parameter_balls.py`): 200 transmons of
  the device regime with E_C, E_J ± 1 %, 6 levels, 5 inner points each: 0 of 1000 inner point intervals outside the
  box interval; a point with E_J 3 % above the box detected outside in 187 of 200; box width 2.1× the observed
  spread (median; max 5.5×: the Lipschitz bound is rigorous, not tight); 0.11 s per box. n_g as an interval: see below.
- `scqubits_adapter.guaranteed_from_scqubits`: from a `scqubits.Transmon` or `Fluxonium` object, the guaranteed
  intervals of its H and the verdict (`INSIDE` / `INSIDE_TOLERANCE` / `OUTSIDE` per level, tolerance 32·eps·‖H‖) on
  its own `eigenvals()` at its own cutoff; closed list of classes, read by name and attributes.
- The public API is exposed at the package level (`from qraft_ra import Rotor, guaranteed_levels, ...`, `__all__`).
- `examples/` (five scripts run by `tests/test_examples.py` in a fresh interpreter), `CITATION.cff`,
  `bench/compare_tools.py` (time per point against scqubits, scipy, numpy: the other tools are 37–340× faster on
  the inputs of the README table).

- `mathieu`: Mathieu characteristic values a_r(q), b_r(q) (r ≤ 200, any finite q, negative and large included) as
  guaranteed intervals on the four Fourier sectors (Jacobi matrices with (0,1) = √2·q, d_0 = 1 ± q), same proof as
  the rotor (Rayleigh–Ritz above, per-pair Young plus Gershgorin on the outer block below, Sylvester counts in Arb).
  Measured 2026-11-11: r = 0…12, q = −400…400 step 0.5 (40 025 values), median 0.38 ms per value, 40 019
  GUARANTEED at 1e-12 relative and 6 WIDE (valid, wider); scipy 1.17.1 and 1.18.1 give 52 values outside the
  intervals (identical lists; 30 of them equal another order ≤ 12; all 52 confirmed wrong by an independent
  tridiagonal reference at K = 400, which agrees with the intervals in 52 of 52); scipy 2.0.0.dev0+git20261108
  gives 0. scipy is about 100× faster (3.6 µs median) and gives no guarantee.
- `fluxonium`: H = 4E_C n² + (E_L/2)φ² − E_J cos(φ − 2π·flux) in the oscillator basis with the truncation closed by
  a per-site lower bound (Young on every coupling pair, DLMF 18.14.8 tails on the Laguerre couplings) and dense LDLᵀ
  counts in Arb. Measured 2026-11-11 against scqubits 4.3.1 `Fluxonium`: cutoff 110 inside the intervals in every
  level of 4 published parameter sets at flux ½ (`bench/fluxonium_devices.py`) and of 2 of them at flux 0, ¼, ½
  (`tests/test_fluxonium.py`), cutoff 6 outside in at least one (negative control); width
  5e-10 GHz, 0.4–6.5 s per device (N = 54…117). Published devices (parameters as printed, one-mode model): Zhang et
  al. 2021 f01 = 13.8816 MHz guaranteed vs 14 MHz measured; Moskalenko et al. 2022 qubit A f01 = 685.731 MHz vs
  688.224, f12 = 1831.204 MHz vs 1832 (shifts reported, not judged: two-mode fit, printed rounding).
- `matrix_elements`: guaranteed enclosures of ⟨v_i|n|v_j⟩, ⟨v_i|cos mφ|v_j⟩, ⟨v_i|sin mφ|v_j⟩ for the charge-basis
  rotor: the float eigenvectors of H_N are approximations whose distance from the true eigenvectors is bounded by
  the exact residual against the FULL operator over the gap given by the guaranteed enclosures of the neighbouring
  levels (spectral theorem), with ‖n v_j‖ bounded through ⟨(n − n_g)²⟩ ≤ (λ_j + ‖V‖)/4E_C (docs/PROOF.md). Measured
  2026-11-11 (`bench/matrix_elements.py`, `tests/test_matrix_elements.py`): see README "Measurements".
- `parameter_balls`: n_g as an interval too (band functions of Hill's equation monotone on [0, ½]: the extremes
  are at the ends and at the band edges 0, ½ inside the interval; Reed–Simon XIII.89, Eastham 1973 Thm 2.3.1,
  DLMF 28.12(i)); checked against a fine sampling of n_g at E_J/E_C = 5 and a point outside (tests).
- Multiport: `python_rotor` (the reference tridiagonal in pure Python, Sturm bisection) and pure-Python control
  ports, so that every engine, WebAssembly included, runs the full S1–S7 (measured: 16 of 17 tests of
  `TestSandbox_wasm` run, the only skip is the scqubits/diatomic-py solver test); `python_rotor` agrees with
  numpy's `eigvalsh` within 1e-11 GHz.
- `python -m qraft_ra.reproduce`: re-measures the numerical claims of the README offline (one [PASS]/[FAIL] line per
  claim with the measured and the published value; fast set 22 s, `--full` adds the 40 025-value Mathieu grid and the
  200 wide-range transmons, 108 s); `--sabotage` makes the Mathieu solver return the next order of the sector as a positive control (at least one
  FAIL; the first version swapped a_r with b_r, which left r = 0 and every odd r unchanged: 0 FAIL in the fast set);
  `--readme` checks that every published value appears verbatim in README.md and is run by `check_tree.py` (a number
  edited by hand fails the tree check: positive control included); `--hash` prints the sha256 of a fixed set of
  exact enclosures: identical on Python 3.11 (numpy 2.4.6, scipy 1.17.1), 3.12, 3.13 and 3.14 (numpy 2.5.4, scipy
  1.18.1) on Linux x86-64 (c3ae60dd…); the CI jobs print it on every platform.
- Benches inside the tree for every row of the README tables: `bench/readme_numbers.py`, `mathieu_vs_scipy.py` (also
  the fine grid of qiskit-metal #1252), `gregory2016.py` (the 16 RbCs lines), `real_transmons.py` (the 6 transmons of
  arXiv:2407.17407), `duffing_adapter_sphere.py`,
  `fluxonium_devices.py`, `parameter_balls.py`, `matrix_elements.py`, `check_200.py`, `multiport_batch.py`,
  `compare_tools.py`. Re-measured here with the absolute criterion (error > 1e-6 GHz): scqubits at ncut 30 wrong in 70
  of the 200 wide-range transmons (smallest E_J/E_C 5542), all 70 flagged by the adapter, 0 false alarms, 0 missed
  (the 65 at ≥ 7744 of the README of 0.2.0 use the relative criterion of `readme_numbers.py`: both stated).
- `check(scqubits_obj, tolerance=…)` (= `guaranteed_from_scqubits`) and `assert_inside(levels, intervals, tolerance)`
  for other people's regression tests (`examples/regression_assert.py`: fails on scipy's sparse `eigsh` from 1.15.0
  on, which omits the exact zero eigenvalue of 4E_C n², and passes on the dense solver).
- `tests/test_cos4phi_origin.py`: H = h2·n² + c2·cos 4φ of the author's earlier work with a fixed cut Nb = 40: inside
  for three parameter sets, OFF by 1.4e-11 for (h2, c2) = (0.25, 60) (first cut inside between 41 and 60); Nb = 2
  outside for all (positive control).
- Multiport batches (`run_ports`, contract "qraft-port/0.3" §8): 100 requests in one sandbox process: 0.012 s
  (numpy_rotor) and 0.023 s (python_rotor) per case against 1.0–1.1 s per single run (podman), outputs equal to the
  single runs; `site_packages_of("scqubits")` finds the folder to mount (no placeholder in the examples).
- Tests are discoverable (`python -m unittest discover -s tests`); CITATION.cff; examples/ run by the tests.
- Not done: nothing of A–D is deferred. The deprecated Italian aliases stay (cost: one module and one test).

### Other

- `guaranteed_intervals.Intervals.contains(j, value)` (was `valore`); `rotor_spectrum.spectrum` checks that its
  first argument is a `Rotor`.
- `check_tree.py`: unchanged rules; `FILE_LIST.tsv` lists the new files.

### Fixed before release (adversarial review of 0.3.0, 2026-11-12)

Each code fix has a test that fails on the tree before it and passes after it, except the Windows branch of the
root refusal (its test runs in the Windows CI job only); the `--sabotage` change is run by the Linux CI job
(`python -m qraft_ra.reproduce --sabotage`); the CI and text items have no test.

- Isolation: a user-owned `podman` placed first on PATH was chosen by `engine="auto"` and ran the port on the host
  (network reached) while the result named a container: the probe is measured from inside the engine, so a binary
  the user can replace can forge it. Every engine binary on POSIX must now be owned by root and not writable by
  group or others, as `bwrap` already had to be; a user-installed binary is used only if its exact real path is
  listed in `QRAFT_TRUSTED_ENGINES`. `sandbox-exec` and `appcontainer` refuse a readable or granted folder that is a
  user's home, contains one, or is a root (any drive or share). Not covered (declared in README and docs/PORT_CONTRACT.md): a container
  runtime set in the user's own podman/docker configuration, the binary owner on Windows, the AppContainer grants
  that stay on the folders after the run.
- Isolation, second pass: a `QRAFT_TRUSTED_ENGINES` entry vouches only if it is an absolute real path (a relative
  entry was resolved from the current folder); the engine is executed by its real path (a symlink on PATH retargeted
  after the cached probe ran an unlisted binary on the host, network reached, `Output.sandbox` naming wasm); a
  root-owned binary in a folder that is not root-owned or is writable by group or others is refused (a hard link
  with `fs.protected_hardlinks = 0`); a vouched binary is named in `Output.sandbox`.
- Fluxonium: E_C = 1e17 or 2^63 made the oscillator basis grow without a cap (host out of memory); refused when
  √(2E_C/E_L) exceeds `N_LIMIT`.
- Parameter boxes: an n_g beyond 2^53 made the candidate loop endless; the candidates are now computed in exact
  arithmetic. The Lipschitz radius used the exact half-width around a float midpoint that can be rounded (one end
  uncovered by up to 8.9e-16 in 49 914 of 100 000 random boxes; no value was observed outside, the computation
  margins were larger): the radius is now the larger exact distance from the float midpoint to either end.
- Extreme inputs (1e308, 5e-324, q ≥ 1e155) in `guaranteed_levels`, `mathieu_a/b`, `Fluxonium` raised
  OverflowError; they are now refused with `OutOfDomain` and the reason. `assert_inside` with 10**400 now fails with
  its AssertionError and the reason instead of OverflowError; with a unit that is not a string ([1], {}) it refuses
  with `OutOfDomain` instead of TypeError.
- `reproduce --sabotage` gave 0 FAIL in the fast set (swapping a_r with b_r leaves r = 0 and every odd r unchanged);
  it now makes the Mathieu solver return the next order of the sector: 2 FAIL.
- CI: the `unittest discover` step could not fail (`> /dev/null && echo OK`); it now exits with the suite's status.
- Text: the port contract is "qraft-port/0.3" (README and the `multiport` docstring said 0.2); the number of example
  scripts (five) and the fluxonium sets and flux points were corrected.

### Fixed after the first CI run on macOS, Windows and ARM (2026-11-12)

The first run of the branch on GitHub (run 43152525407): 11 of 16 jobs green; Linux ARM64 and free-threaded 3.14t
green; 5 red. Product defects, each with a test that fails on the tree before it:

- `read_output` followed a symlink `output.json` on Windows, where `O_NOFOLLOW` does not exist: the link (and a
  reparse point) is now refused from `lstat`, and the opened file must be the one `lstat` saw.
- docker: the runner's RLIMIT_NPROC of 16 counted every process of the host user (rootful docker, host user
  namespace): "can't start new thread" in the scqubits port on Linux 3.10. docker now caps the container with
  `--pids-limit 16` (the same cap of 16, now counted only inside the container) and the runner leaves RLIMIT_NPROC
  to podman and bwrap.
- Deadlines and elapsed times use `time.perf_counter()`: on Windows with Python 3.12 a deadline of 1e-9 s did not
  raise DeadlineExceeded in `mathieu_a` and `guaranteed_sphere_levels` with the clocks used before (`time.time`,
  `time.monotonic`), whose resolution there is coarse; Windows with Python 3.14 passed.

- macOS (python.org framework build, macOS 26): the interpreter in bin/ is a stub that starts
  `Resources/Python.app/Contents/MacOS/Python` with posix_spawn, which the Seatbelt profile did not allow: the
  sandbox-exec probe failed. That binary is now allowed too (only when it exists next to the interpreter).
- Windows: CreateProcessW in the AppContainer failed with error 203 (ERROR_ENVVAR_NOT_FOUND) on the GitHub runner;
  the environment block is now sorted by name, the error names the variables passed (names only), and the block
  carries the system variables a process needs (SYSTEMDRIVE, WINDIR, COMSPEC, PATHEXT) and LOCALAPPDATA/APPDATA
  pointed at the scratch folder. Sorting alone did not fix it (CI run 43156458790); with the system variables the
  error 203 is gone and the AppContainer probe passes (CI run 43157816967).
- macOS: the sandbox-exec probe asked `os.path.isdir(home)`, which needs only file metadata, allowed everywhere by
  the profile: a false "does not isolate". It now tries to list the home (file-read-data, denied there).
- CI: the check that each engine's S1 test ran matched only the test name format of Python 3.11+; on 3.10 it failed
  although the test had passed. It now matches both formats and still refuses a skipped test.

After run 43157816967 (12 of 16 jobs green; macOS and Windows red in the S1–S7 tests of their engine):

- macOS refuses RLIMIT_AS ("ValueError: current limit exceeds maximum limit"), and the runner set all its rlimits in
  one block: every sandbox-exec run, and the runner outside the sandbox, ended in that error. Each rlimit is now set
  on its own, never above a lower hard limit already in force; a refused limit stops the run with the limit named
  unless the engine enforces it from the host (`QRAFT_HOST_LIMITS`, closed list). sandbox-exec enforces memory from
  the host: a watchdog samples the resident memory of the process group every 20 ms (libproc) and checks the peak
  after the exit (wait4); over `mem_mib` the run is killed and the output is ERROR "memory: … (host watchdog)".
- sandbox-exec and appcontainer have no tmpfs, and Windows has no file-size rlimit: the same watchdog caps one file at
  64 MiB and the writable places at 256 MiB in all, the limits of the other engines (sampled, declared in
  docs/PORT_CONTRACT.md §6); the whole process group (macOS) or job (Windows) is killed at the end of a run.
- Windows: the output file was granted `M`, which includes DELETE: the port removed it and `run_port` raised
  FileNotFoundError. The grant is now `(R,W)`, and a missing output file is INVALID "no output", never an exception.
  sandbox-exec allowed `file-write*` on the output file (unlink and create too): now `file-write-data` only.
- Windows: the AppContainer cannot open the NUL device (scqubits → dill: "Permission denied: 'nul'"); the runner points
  `os.devnull` at an empty file in the scratch folder, only when NUL cannot be opened.
- The `test_write` port reported the real home "visible" from `os.path.isdir`, which Seatbelt allows everywhere
  (metadata); it now lists the folder, as the probe does.

Test fixes for these platforms: the runner outside the sandbox (positive controls) gets the Windows system variables
(WinError 10106 without SYSTEMROOT) and `QRAFT_HOST_LIMITS=memory`; the engine-missing controls make appcontainer
missing through its Windows API, as it has no executable; the peak-memory check of the stdout test reads
PeakWorkingSetSize on Windows and bytes (not KiB) on macOS; the disk controls use the runner's `$WORK` and `$TMP` on
the engines that run on host paths.

Measured by the CI (2026-11-12): macOS refuses RLIMIT_AS, RLIMIT_DATA and RLIMIT_RSS alike ("current limit exceeds
maximum limit"; RLIMIT_FSIZE, RLIMIT_CPU and RLIMIT_NPROC are accepted): the host watchdog is the only memory cap
there. With these fixes both macOS jobs are green and every sandbox-exec S1–S7 test runs (run 43161023860; the
scqubits test is skipped there, scqubits is not installed on macOS). Inside the AppContainer `open('nul')` fails in
`rb`, `wb` and `r+b` (PermissionError), the AppContainer folder is found, and TEMP/TMP/LOCALAPPDATA are rewritten
by Windows to folders that do not exist (run 43163743554). Then, from run 43163743554:

- Windows, Python 3.12: the 2 s CPU control ended at the 7 s wall-clock timeout: Windows checks the Job's CPU-time
  limit only periodically. The host watchdog now reads the Job's user time and stops the run over `seconds`.
- Windows: `python -m qraft_ra.reproduce` stopped with UnicodeEncodeError printing "≤" to the cp1252 console; a
  character the console cannot encode is now printed as a backslash escape.

Earlier, after run 43162320603 (Windows: `$TMP` gave FileNotFoundError inside the AppContainer), the test ports'
`$TMP` placeholder follows `tempfile.gettempdir()` (where a solver's temporary files go) and the disk error names the
folder; the Seatbelt-profile test built POSIX paths that `realpath` changes on Windows (a test defect).

Result: run 43165166338 on commit d93eda1, 16 of 16 jobs green; every S1–S7 test of sandbox-exec (macOS 3.12, 3.14)
and appcontainer (Windows 3.12, 3.14) ran and passed (one skip each for a solver not installed there). The CI also
showed that the determinism hash differs between machines (README, "Determinism"); not investigated in this entry.

Test and CI fixes: tests that need `pwd`, a `sh` fake interpreter or `SIGALRM` are POSIX-only or use a thread with a
time limit; the examples get a fresh `USERPROFILE` on Windows (qutip needs a home); scqubits 4.3.1 is not installed
on macOS, where it requires scipy ≤ 1.13.1 (its scqubits tests are skipped there with the reason).

### Determinism of the published ends (2026-11-12)

Defect, measured on 2026-11-12 (commit f9867d8, Python 3.11.2–3.14.8, Linux x86-64 with AVX2): `reproduce --hash`
gave c3ae60dd… with `OPENBLAS_CORETYPE` Haswell or unset, adfa1368… with Prescott and b99bed48… with Nehalem; in CI
the Linux x86-64 runners alternated between two values and ARM64, macOS and Windows each gave another. Cause: the
float estimates that choose where the exact counts are taken came from numpy/scipy (`eigvalsh`, `eig_banded`,
`eigvalsh_tridiagonal`), whose last bits depend on the BLAS/LAPACK kernel, and the ends of the published intervals
are built from those points (fluxonium, sphere, molecule and Mathieu centre the trial interval on the estimate; the
matrix elements use the float eigenvectors). The intervals were correct on every machine, but not the same. A seeded
probe of 309 inputs over all the guaranteed modules (`gen.py` in the author's report) gave different strings under
Prescott in 29 of them on the code before (8 of 8 fluxonium, 6 of 6 molecule, 15 of 15 matrix elements); the rotor,
sphere and Mathieu cases of the probe happened to agree.

- New `qraft_ra._deterministic`: eigenvalue estimates by bisection on the Sturm count (tridiagonal), Householder then
  the same bisection (dense), bisection on the LDLᵀ inertia (band), and eigenvectors by inverse iteration with banded
  partial pivoting from a fixed start vector (sign fixed by the largest entry, the first one on a tie), using only Python float operations
  whose result IEEE 754 fixes (+ − × ÷, `math.sqrt`, `math.fsum`, `ldexp`/`frexp`, `float()` of an int or a Fraction)
  in a fixed order. No BLAS/LAPACK, no libm transcendental, no builtin `sum()` of floats (changed in Python 3.12).
- Every guaranteed module uses it: `guaranteed_intervals` (estimates and the first-order filter of the basis growth),
  `spherical_rotor`, `hyperfine_molecule`, `mathieu`, `fluxonium`, `matrix_elements`. The other float decisions use
  the same operations: the initial cut of the rotor and the fluxonium (`** 0.25` → two `math.sqrt`), `sum` of floats
  → `math.fsum`; `Fluxonium.phi_zpf` is now √√(2E_C/E_L) by `math.sqrt` (the last bit may differ from before).
- The bisection runs to adjacent floats: as a side effect the Mathieu grid r ≤ 12, |q| ≤ 400 step 0.5 has 0 WIDE
  values of 40 025 (6 before).
- `reproduce --hash` covers three more enclosures (a rotor with cos φ and cos 2φ, its ⟨0|cos φ|1⟩, an RbCs hyperfine
  sector); `reproduce.determinism_parts()` returns them by name.
- `tests/test_determinism.py`: the strings of every hash entry (python-flint 0.9.0; another version is skipped with
  the reason), the fluxonium ends spelled out, the same guaranteed intervals in fresh interpreters under
  `OPENBLAS_CORETYPE` unset, Prescott and Nehalem (where numpy runs on run-time-dispatched OpenBLAS on x86-64;
  skipped elsewhere with the reason), no numpy/scipy eigen-solver called by any guaranteed entry point, the
  estimators against numpy on seeded matrices, the zero-pivot and eigenvector-sign conventions, the overflow refusal,
  φ_zpf and the fluxonium cuts (9 tests). On the code before, the cross-kernel test and the fluxonium test fail by
  assertion (6 more by ImportError of the new names, 1 passes); with numpy's `eigvalsh` put back into the fluxonium
  module (positive control) 4 of 9 fail, under `OPENBLAS_CORETYPE` unset and Prescott alike.
- Mutation testing of the new and changed lines (36 hand mutants, test file of the mutated module first, on a green
  tree): 31 killed. Alive: 3 equivalent, declared — `q <= 0` for the first Sturm pivot (a zero pivot is already
  replaced by −pivmin), a stop tolerance 1e6× larger (still ≈ 1e-302·‖A‖), the scaling exponent + 1 (scaling by a
  power of two commutes with IEEE rounding without under/overflow); and 2 on an overflow re-check that was dead code
  (`math.ldexp` already raises OverflowError), now removed. The first round left 8 alive; the tests for the
  zero-pivot convention, the eigenvector sign, φ_zpf and the fluxonium cut were added and killed 4 of them.
- The CI runs `test_determinism` in every job and the free-threaded job prints the hash too. Run 43177561844 on
  22a5b37: 16 of 16 jobs green, all 16 print `4d7d61cd…` (Linux x86-64, ARM64, macOS, Windows, 3.14t); the
  cross-kernel test ran on the 13 x86-64 jobs and was skipped with its reason on ARM64 and macOS.
- Measured after the change (2026-11-12): the same hash on Python 3.11.2, 3.12.15, 3.13.15, 3.14.8 × `OPENBLAS_CORETYPE`
  unset/Haswell/Prescott/Nehalem (16 of 16 runs); the probe of 309 inputs identical under the three kernels and on
  Python 3.12 and 3.14. Times (README): a Mathieu value 0.38 → 0.50 ms median, the real-transmon bench 5.6 → 8.7 s
  (the cos 8φ fits use the band bisection), the sphere 0.36 → 0.51 ms; the other benches changed by −9 % to +11 %.

Also: `bench/readme_numbers.py` stopped with AssertionError on the state OK_FLOAT_FLOOR (added in 0.3.0) and counted
it as a flag; it now accepts it as an OK state. The watchdog test of the multiport expected the exact size the host
watchdog samples during a 6 MiB write ("6 MiB"); under load it saw 5 MiB: the test now accepts 4–6 MiB.

### Fixed before release (adversarial review of the determinism delta, 2026-11-12)

- Dense and sphere estimates far from 1: `householder_tridiagonal` returned the squared off-diagonal scaled back to the
  input's scale before the bisection rescaled it, so an entry beyond ≈ 1.3e154 overflowed; the sphere squared dE in
  floats. Measured on 4e44e10: molecule B = dE = 1e160 and 1e200, sphere B = dE = 1e200 stopped with a raw
  OverflowError, fluxonium E_C = E_J = E_L = 1e160 with OutOfDomain, where the LAPACK estimates of 36c574d gave
  GUARANTEED. Now `dense_lowest` bisects the scaled tridiagonal and the sphere prescales its exact entries by a power
  of two: the same floats as before wherever nothing overflowed (determinism hash unchanged).
- Deadline: the pure-Python estimates ran without the cooperative deadline check (LAPACK took milliseconds there):
  `guaranteed_levels` with cos φ…cos 24φ at N = 4000 and `deadline=2` stopped after 212 s (8.4 s on 36c574d), cos φ…cos
  8φ at n_g = 900.2 after 17.3 s (8.1 s). The estimators now take the caller's check before every count, every
  Householder column and every 256 eliminated columns: 2.0–2.1 s in the three cases; no number changes.
- `guaranteed_sphere_levels` and `guaranteed_molecule_levels` turn an OverflowError into OutOfDomain like the other
  guaranteed entry points (B = dE = 1.7e308 crashed, before this release too); a NaN entry is refused like an
  infinite one.
- Tests for four live mutants: the tie rule of the eigenvector sign (antisymmetric levels of a symmetric rotor tie
  exactly: the rule fixes the published sign of ⟨0|n|1⟩), φ_zpf by two square roots, `math.fsum` in the molecule
  entries (killed on Python ≤ 3.11, where `sum` is not compensated), the finiteness check.

## 0.2.0 — 2026-11-11 (local, unreleased)

Added (every module carries its proof or its measurement in the docstring; identifiers, states and the docstrings of the
new modules are in Italian, as in the source they were extracted from):

- `rotore_sferico_garantito`: guaranteed intervals for the spherical rotor in a field,
  H = B N(N+1) − D_c [N(N+1)]² − dE cos θ at fixed M (polar molecule, rigid rotor with centrifugal distortion). Same
  argument as the charge-basis rotor: Rayleigh–Ritz above, Young's inequality on the outer block below, Sylvester
  counts in Arb balls.
- `molecola_iperfine_garantita`: guaranteed intervals for a ¹Σ molecule with rotation, centrifugal distortion,
  nuclear spin–rotation (c₁, c₂), scalar (c₄) and tensor (c₃) spin–spin terms, nuclear quadrupoles, Zeeman and Stark
  terms (fields along z, one M_F sector at a time), with the truncation in N closed by the proof. The lower bound of the
  outer block is −(K_T + K_Q) − dE (norms of bounded operators, compression does not increase the norm). The matrix
  elements are built in Arb from exact square roots of rationals (3j symbols by sympy) and agree with diatomic-py 2.1.0
  element by element (relative 6.5e-16 on 23 830 elements) once the sign of the tensor term is mapped: diatomic-py's
  code uses +√6 c₃ T²(C)·T²(I₁,I₂), its paper (eq. 5b) and Aldegunde et al. 2008 the opposite sign; see "Reported".
- `scqubits_adattatore`: the convergence warning now follows the declared threshold rule "soglia-scq/1.0": declared
  unit (GHz/MHz/Hz, covariant), absolute 1e-6 GHz, relative 1e-6 of the span, a float floor
  32·eps·(‖H(ncut)‖₁ + ‖H(2ncut)‖₁) with the origin of the threshold reported (`assoluta`, `relativa`, `utente`,
  `pavimento`) and the state `OK_LIMITE_FLOAT` when the floor decides. Measured on 200 transmons of the device regime:
  0 results marked OK that were outside the threshold (2000 + 1200 runs), and 0 on 1080 runs outside that regime by
  an independent reviewer. The old relative rule (up to 18 kHz in the device regime) is removed. Optional engine
  `motore="sandbox"` runs scqubits through the multiport.
- `multiporta` and `porte_runner` (contract "qraft-porta/0.1", specification v0.2): an external solver runs in a
  bubblewrap sandbox (no network, separate PID/IPC namespaces, only /usr, /lib, /lib64, /bin, /etc, the declared
  site-packages and, for an interpreter outside /usr, its executable, standard library and libpython (never its whole
  prefix) mounted read-only, tmpfs HOME, 256 MiB tmpfs, rlimits, timeout, minimal environment also for bwrap
  itself), returns a JSON validated against a closed schema (unknown key, NaN, duplicate key, wrong length = not
  comparable, with the reason), and is compared level by level with the intervals in exact arithmetic, with a
  declared float tolerance. Ports: numpy reference, scqubits, diatomic-py, qiskit-metal `Hcpb` and `mathieu_level`
  (from their source files, mounted read-only), SQcircuit, pyEPR, CeNTREX-TlF, plus the test ports used as positive
  controls (network, file writes, loops, memory, malformed output). Without bubblewrap, or with a bubblewrap that is
  not root-owned, nothing runs (`SandboxAssente`): no silent fallback.
- `duffing_vs_transmon`: guaranteed per-level error of the Duffing model ω a†a + (α/2) a†a†aa against the full
  transmon, with ω and α taken from the guaranteed intervals of the first three levels ("spettro") or from Koch et al.
  2007 first order ("koch"). On 200 transmons of the device regime |δ_3| ≥ 1 MHz in 200 of 200 (median 34 MHz).

Fixed before publication (adversarial review of 2026-11-11):

- Multiport: an interpreter outside /usr had its whole installation prefix mounted read-only; with a prefix equal to
  `<home>/.local` (Python built with `--prefix=$HOME/.local`), or equal to the home itself when `$HOME` differs from
  the account's home, a port could read the user's hidden folders (measured: a fake keyring file read in 2 of 2 cases).
  Now only the executable, the standard library and libpython are mounted, and the home is taken from both `$HOME` and
  the user database. Tests: `TestPrefissoInterprete` (6 tests, they fail on the previous code). Mutation testing of the
  new lines on Python 3.11 and 3.12: 12 of 15 mutants killed, 3 equivalent (early return for /usr, a redundant
  coherence check, `-I` on the probe), checked by reasoning and on 305 inputs (0 differences; a non-equivalent control
  mutant differs on 8).
- `requirements/ci.txt`: numpy 2.5.4 and scipy 1.18.1 have no wheels for Python 3.10 and 3.11; those two jobs now pin
  numpy 2.2.6 / scipy 1.15.3 (3.10) and numpy 2.4.6 / scipy 1.17.1 (3.11).
- README: numbers of the qiskit-metal example, the CeNTREX-TlF warning at 30 kV/cm, what `TestGregory2016` checks, the
  scipy versions tested, the sandbox test count and the width default corrected; CONTRIBUTING test command; NOTICE;
  provenance hashes in `FILE_LIST.tsv`; license headers of the test files; references to the author's unpublished notes.

Changed:

- `pyproject.toml`: dependency on sympy (3j symbols); optional extra `porte` with the external solvers.
- CI: Python 3.10–3.14 (python-flint 0.9.0 wheels exist for 3.10–3.14); bubblewrap installed on the runner and
  unprivileged user namespaces allowed (Ubuntu 24.04 restricts them through AppArmor); the job fails if the sandbox
  cannot start, so in CI no test is skipped for lack of the sandbox (the CeNTREX and diatomic-py port tests are
  skipped because those packages are not installed there).
- Multiport: the nesting of `[` and `{` in a port's output is limited to 32 levels, counted in one linear pass
  before the JSON parser (`USCITA_MAX_PROFONDITA`). Before, the limit was the parser's RecursionError, which on
  Python 3.14 depends on the stack size: measured on 2026-11-11 with CPython 3.14.8, 10 000 levels accepted with an
  8 MiB stack, 100 000 levels accepted with 64 MiB or unlimited; the first CI run on 3.14.10 accepted 100 000.
- Tests: `test_scqubits_adattatore` and `test_porta_centrex_tlf` decide whether the sandbox is usable with the same probe
  as `test_multiporta` (bwrap started with `--unshare-all`), not with the presence of `bwrap` on PATH: on a runner where
  `bwrap` exists but cannot create namespaces the sandbox test raised an error instead of being skipped.
- `check_tree.py`: the closed list of allowed third-party imports includes sympy and the optional port packages.

Reported upstream (public, by the author, 2026-11-11; the package reproduces each one, see README):

- durham-qlm/diatomic-py #15: sign of the tensor spin–spin term in `tensor_nuclear` (2.1.0) differs from the paper.
- qiskit-community/qiskit-metal #1252: `mathieu_level` returns the value of another order for some (m, q)
  (root cause in `scipy.special.mathieu_a/b`, 522 wrong values on m ≤ 12, |q| ≤ 400 with scipy ≤ 1.18.1; fixed on
  scipy main by PR #25128, milestone 2.0.0).
- scqubits/scqubits #334 (comment): the first scipy release whose sparse `eigsh` omits the zero eigenvalue is 1.15.0
  (bisection 1.10.1 … 1.18.1, independent of the start vector).

Not in this release: the certificate module (removed in 0.1.0), guaranteed Mathieu characteristic values (planned),
fluxonium, matrix elements.

## 0.1.0 — 2026-11-10 (local, unreleased)

First extraction: `rotore_spettro`, `intervallo_garantito`, `scqubits_adattatore` (relative threshold), docs/PROOF.md,
check_tree.py, CI with gitleaks.
