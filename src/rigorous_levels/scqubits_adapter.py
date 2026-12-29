# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""rigorous_levels/scqubits_adapter.py — scqubits as an optional engine, with a convergence check of the cut.

scqubits (BSD-3, https://scqubits.readthedocs.io) diagonalizes the transmon on a charge basis truncated at the `ncut`
chosen by the user; its documentation leaves the convergence check to the user. Here:

  - `available()`: lazy import; if scqubits is missing it says so, and every computation raises `ScqubitsMissing`
    with the reason.
  - `scqubits_spectrum(r, k, ncut, check=...)`:
      check="none"      scqubits' number as it is (state UNCHECKED, error None);
      check="doubling"  also computes at 2·ncut; estimated error = max_j |E_j(ncut) − E_j(2·ncut)|; state
                        NOT_CONVERGED if it exceeds the threshold. The energies returned are those at ncut;
      check="auto"      doubles ncut until the shift is ≤ tol (or NCUT_LIMIT: NOT_CONVERGED).
    Default threshold, rule "scq-threshold/1.0" (docs/THRESHOLD_RULE.md, written before the code on 2026-11-11 as
    "soglia-scq/1.0"; same rule, renamed in 0.3.0): DECLARED unit (`unit` ∈ GHz/MHz/Hz, closed list; the rule is
    covariant); physical = min(1e-6 GHz, 1e-6·(E[k−1]−E[0])) with E at 2·ncut; floor = 32·eps·(‖H(ncut)‖₂+‖H(2ncut)‖₂)
    with ‖H(n)‖₂ ≤ 4E_C(n+|n_g|)²+E_J (Gershgorin); threshold = max(floor, physical or `tol`); which one decided is in
    the field `threshold_origin` (absolute/relative/user/floor); if the floor decides, the state is OK_FLOAT_FLOOR.
    The old relative rule (1e-6·max(1, largest transition), units hidden in the max) was removed in 0.2.0.
  - `engine="process"` imports scqubits IN the process (declared: other people's code, not trusted);
    `engine="sandbox"` runs the port `scqubits_transmon` of rigorous_levels/multiport.py in the sandbox (fail-closed: without a
    sandbox engine no number).
  - `compare(r, k)`: cross-check against our solver (`rotor_spectrum.spectrum`), shift on the transitions E_j − E_0.

Why doubling gives no false alarm: the charge bases are nested, so (Cauchy, Rayleigh–Ritz)
E_j(ncut) ≥ E_j(2·ncut) ≥ true E_j. The shift on doubling is a LOWER bound of the true error: if it exceeds the
threshold, the true error does, provided the scale of the threshold (the transitions at 2·ncut) is the true one,
that is, 2·ncut is enough. The converse (large true error with a small shift) is not excluded by the mathematics: it
is measured on the bench (2000 + 1200 runs in the device regime, 1080 outside it, 0 results marked OK outside the
threshold); at the border, within ±1e-4 relative of the threshold, misses and false alarms exist (reviewer, 2026-11-08).

Domain: only the transmon U = −E_J cos φ with E_J > 0 (`scqubits.Transmon`). Any other `Rotor` = refusal.
Names: this module was `scqubits_adattatore` in 0.2.0 (deprecated aliases in that module).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Optional, Tuple

import numpy as np

from rigorous_levels._compat import add_field_aliases
from rigorous_levels.rotor_spectrum import (NOT_CONVERGED, OK, InputRejected, Rotor, _finite_real,
                                     spectrum as _our_spectrum)

UNCHECKED = "UNCHECKED"                 # 0.2.0: NON_CONTROLLATO
OK_FLOAT_FLOOR = "OK_FLOAT_FLOOR"       # 0.2.0: OK_LIMITE_FLOAT
CHECKS = ("none", "doubling", "auto")   # 0.2.0: nessuno, raddoppio, auto
ENGINES = ("process", "sandbox")        # 0.2.0: processo, sandbox
UNITS = {"GHz": 1.0, "MHz": 1e3, "Hz": 1e9}      # factor GHz → declared unit
NCUT_LIMIT = 1920
RULE = "scq-threshold/1.0"              # 0.2.0: "soglia-scq/1.0", same rule (docs/THRESHOLD_RULE.md)
TOL_ABS_GHZ = 1e-6
TOL_REL = 1e-6
FLOOR_FACTOR = 32
EPS = 2.0 ** -52
ORIGINS = ("absolute", "relative", "user", "floor")   # 0.2.0: assoluta, relativa, utente, pavimento


class ScqubitsMissing(RuntimeError):
    """scqubits is not installed: no number, only the reason."""


def _import_scqubits():
    try:
        import scqubits as sq            # lazy import: optional dependency
    except ImportError as e:
        raise ScqubitsMissing(f"scqubits is not installed ({e}); install scqubits>=4.3.1 or use "
                              f"rigorous_levels.rotor_spectrum.spectrum") from None
    sq.settings.PROGRESSBAR_DISABLED = True
    return sq


def available() -> Dict:
    try:
        sq = _import_scqubits()
    except ScqubitsMissing as e:
        return {"present": False, "version": None, "reason": str(e)}
    return {"present": True, "version": sq.__version__, "reason": None}


@dataclass(frozen=True)
class ScqubitsSpectrum:
    energies: Tuple[float, ...]
    error: Optional[float]         # estimated error (a lower bound of the true one); None if unchecked
    threshold: Optional[float]
    ncut: int
    state: str
    engine: str
    threshold_origin: Optional[str] = None   # absolute | relative | user | floor (None if unchecked)
    floor: Optional[float] = None            # 32·eps·(‖H(ncut)‖₂ + ‖H(2ncut)‖₂), declared unit
    unit: str = "GHz"
    rule: str = RULE


def _transmon(r: Rotor) -> Tuple[float, float, float]:
    if not isinstance(r, Rotor):
        raise InputRejected(f"expected a Rotor, got {type(r).__name__}")
    if r.sines or len(r.cosines) != 1 or r.cosines[0][0] != 1 or not r.cosines[0][1] < 0:
        raise InputRejected("outside the domain of the adapter: only U = −E_J cos φ with E_J > 0 (scqubits.Transmon)")
    return r.E_C, -r.cosines[0][1], r.n_g


def _integer(x, name: str, minimum: int) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < minimum:
        raise InputRejected(f"{name} must be an integer >= {minimum}")
    return int(x)


def _eigenvalues(sq, ec: float, ej: float, ng: float, ncut: int, k: int) -> np.ndarray:
    t = sq.Transmon(EJ=ej, EC=ec, ng=ng, ncut=ncut, truncated_dim=k)
    return np.asarray(t.eigenvals(evals_count=k), dtype=float)


def _eigenvalues_sandbox(ec: float, ej: float, ng: float, ncut: int, k: int, unit: str, seconds: int) -> Tuple[np.ndarray, str]:
    """The port scqubits_transmon of the multiport, in the sandbox. No number if the sandbox or scqubits are missing."""
    from rigorous_levels import multiport as MP
    import site
    import sysconfig
    sp = tuple(p for p in (sysconfig.get_path("purelib"), site.getusersitepackages()) if p and os.path.isdir(p))
    r = MP.Request("scqubits_transmon", {"type": "cos_rotor", "E_C": ec, "E_J": ej, "n_g": ng}, k, {"ncut": ncut},
                   unit=unit, seconds=seconds, mem_mib=4096, site_packages=sp)
    u = MP.run_port(r)
    if u.state != "OK":
        raise ScqubitsMissing(f"port scqubits_transmon: {u.state}: {u.reason}")
    if u.unit != unit or len(u.levels) != k:      # closed contract: the unit and the number of levels requested
        raise ScqubitsMissing(f"port scqubits_transmon: unit {u.unit!r}/{len(u.levels)} levels ≠ {unit!r}/{k}")
    return np.asarray(u.levels, dtype=float), u.solver_version


def norm_H(ec: float, ej: float, ng: float, ncut: int) -> float:
    """Upper bound of ‖H(ncut)‖₂ (Gershgorin on the symmetric tridiagonal): 4E_C(ncut+|n_g|)² + E_J."""
    return 4.0 * ec * (ncut + abs(ng)) ** 2 + ej


def threshold_rule(E2: np.ndarray, ec: float, ej: float, ng: float, ncut: int, tol: Optional[float],
                   unit: str) -> Tuple[float, str, float]:
    """(threshold, origin, floor) by "scq-threshold/1.0". E2 = energies at 2·ncut in the declared unit."""
    u = UNITS[unit]
    floor = FLOOR_FACTOR * EPS * (norm_H(ec, ej, ng, ncut) + norm_H(ec, ej, ng, 2 * ncut))
    if tol is not None:
        physical, origin = tol, "user"
    else:
        absolute = TOL_ABS_GHZ * u
        if len(E2) > 1:
            rel = TOL_REL * float(E2[-1] - E2[0])
            physical, origin = (rel, "relative") if rel < absolute else (absolute, "absolute")
        else:
            physical, origin = absolute, "absolute"
    if floor > physical:
        return floor, "floor", floor
    return physical, origin, floor


def _verdict(E: np.ndarray, E2: np.ndarray, ec, ej, ng, ncut, tol, unit):
    err = float(np.max(np.abs(E - E2)))
    s, origin, floor = threshold_rule(E2, ec, ej, ng, ncut, tol, unit)
    if err > s:
        state = NOT_CONVERGED
    else:
        state = OK_FLOAT_FLOOR if origin == "floor" else OK
    return err, s, origin, floor, state


def scqubits_spectrum(r: Rotor, k: int = 6, ncut: int = 30, *, check: str = "doubling",
                      tol: Optional[float] = None, unit: str = "GHz", engine: str = "process",
                      seconds: int = 120) -> ScqubitsSpectrum:
    """Spectrum of the transmon through scqubits with the convergence warning (rule "scq-threshold/1.0"). Closed inputs."""
    k = _integer(k, "k", 1)
    ncut = _integer(ncut, "ncut", 1)
    if check not in CHECKS:
        raise InputRejected(f"check {check!r} unknown: allowed {CHECKS}")
    if not isinstance(unit, str) or unit not in UNITS:
        raise InputRejected(f"unit {unit!r} unknown: allowed {tuple(UNITS)}")
    if engine not in ENGINES:
        raise InputRejected(f"engine {engine!r} unknown: allowed {ENGINES}")
    seconds = _integer(seconds, "seconds", 1)
    if tol is not None:
        tol = _finite_real(tol, "tol")
        if tol <= 0:
            raise InputRejected("tol must be positive")
    if 2 * ncut + 1 < k:
        raise InputRejected(f"ncut={ncut} gives {2 * ncut + 1} states, fewer than the k={k} requested")
    ec, ej, ng = _transmon(r)
    if engine == "process":
        sq = _import_scqubits()
        engine_str = f"scqubits {sq.__version__} (process)"

        def compute(n):
            return _eigenvalues(sq, ec, ej, ng, n, k)
    else:
        version = {}

        def compute(n):
            E, v = _eigenvalues_sandbox(ec, ej, ng, n, k, unit, seconds)
            version["v"] = v
            return E
        engine_str = None
    E = compute(ncut)
    if engine_str is None:
        engine_str = f"{version['v']} (sandbox)"
    if check == "none":
        return ScqubitsSpectrum(tuple(float(e) for e in E), None, None, ncut, UNCHECKED, engine_str, None, None, unit)
    if check == "doubling":
        E2 = compute(2 * ncut)
        err, s, origin, floor, state = _verdict(E, E2, ec, ej, ng, ncut, tol, unit)
        return ScqubitsSpectrum(tuple(float(e) for e in E), err, s, ncut, state, engine_str, origin, floor, unit)
    while True:                                   # auto
        if 2 * ncut > NCUT_LIMIT:
            s, origin, floor = threshold_rule(E, ec, ej, ng, ncut, tol, unit)
            return ScqubitsSpectrum(tuple(float(e) for e in E), math.inf, s, ncut, NOT_CONVERGED, engine_str, origin, floor, unit)
        E2 = compute(2 * ncut)
        err, s, origin, floor, state = _verdict(E, E2, ec, ej, ng, ncut, tol, unit)
        ncut, E = 2 * ncut, E2
        if state != NOT_CONVERGED:
            return ScqubitsSpectrum(tuple(float(e) for e in E), err, s, ncut, state, engine_str, origin, floor, unit)


@dataclass(frozen=True)
class ScqubitsCheck:
    """Guaranteed intervals for the H of a scqubits object, and the verdict on its own levels at its own cutoff."""

    kind: str                       # "Transmon" | "TunableTransmon" | "Fluxonium" | "HilbertSpace[Transmon, Oscillator]" | ...
    intervals: object               # Intervals, or coupled_resonator.CoupledIntervals for a HilbertSpace
    levels: Tuple[float, ...]       # the object's eigenvals at its cutoff (ncut / cutoff, truncated_dim), GHz
    verdict: object                 # rigorous_levels.multiport.Verdict: INSIDE / INSIDE_TOLERANCE / OUTSIDE per level
    tolerance: float                # float tolerance used (GHz): the adapter's floor rule on the object's cutoff
    cutoff: int


def _tunable_rotor(q) -> Tuple[Rotor, Fraction]:
    """(Rotor with scqubits' float E_J, δ ≥ |E_J(flux) − that float|) for a TunableTransmon, E_J(flux) =
    EJmax·√(cos²πΦ + d² sin²πΦ) of its float64 EJmax, d, flux enclosed in Arb. ‖cos φ‖ = 1, so the levels of the exact
    H and of the H scqubits writes are both within δ of the levels of the Rotor (Weyl)."""
    from rigorous_levels.guaranteed_intervals import _flint
    ec, ng, ejmax, d, flux, ej = (_finite_real(getattr(q, a), a) for a in ("EC", "ng", "EJmax", "d", "flux", "EJ"))
    fl = _flint()
    old = fl.ctx.prec
    try:
        fl.ctx.prec = 256
        x = fl.fmpq(Fraction(flux).numerator, Fraction(flux).denominator)
        square = fl.arb.cos_pi_fmpq(x) ** 2 + (fl.arb(d) * fl.arb.sin_pi_fmpq(x)) ** 2
        lo = square.lower()
        root_lo, root_hi = (lo.sqrt() if lo > 0 else fl.arb(0)), square.upper().sqrt()
        off = max(abs(fl.arb(ejmax) * root - fl.arb(ej)).upper() for root in (root_lo, root_hi))
        delta = Fraction(math.nextafter(float(off), math.inf))
    finally:
        fl.ctx.prec = old
    if delta > Fraction(abs(ejmax)) / 10 ** 9:
        raise InputRejected(f"TunableTransmon: its EJ = {ej!r} is not EJmax*sqrt(cos^2(pi flux) + d^2 sin^2(pi flux)) "
                            f"(off by {float(delta):.3g})")
    return Rotor.transmon(ec, ej, n_g=ng), delta


def _rotor_of(q) -> Tuple[Rotor, Fraction, int]:
    """(rotor, δ, ncut) of a scqubits Transmon or TunableTransmon."""
    if type(q).__name__ == "TunableTransmon":
        r, delta = _tunable_rotor(q)
    else:
        ec, ej, ng = (_finite_real(getattr(q, a), a) for a in ("EC", "EJ", "ng"))
        r, delta = Rotor.transmon(ec, ej, n_g=ng), Fraction(0)
    return r, delta, _integer(q.ncut, "ncut", 1)


def _widened(iv, delta: Fraction, width: float):
    """The enclosures widened by δ on both sides (same class); GUARANTEED only if still within `width`."""
    from dataclasses import replace
    from rigorous_levels.guaranteed_intervals import GUARANTEED, WIDE, _decimal
    if delta == 0:
        return iv
    low, high = tuple(x - delta for x in iv.low), tuple(x + delta for x in iv.high)
    w = max(b - a for a, b in zip(low, high))
    return replace(iv, low=low, high=high, strings=tuple((_decimal(a, False), _decimal(b, True)) for a, b in zip(low, high)),
                   max_width=float(_decimal(w, True)), state=GUARANTEED if w <= Fraction(width) else WIDE)


def _operator_kind(op, sub) -> str:
    """"n", "a", "a+" or "x" (= a + a+) for an operator of an interaction term: recognised by the VALUE of its matrix
    in the subsystem's own basis, and, if callable, only when it is a scqubits method of this same subsystem."""
    name = type(sub).__name__
    if callable(op):
        known = ("n_operator",) if name != "Oscillator" else ("annihilation_operator", "creation_operator")
        if getattr(op, "__self__", None) is not sub or getattr(op, "__name__", None) not in known:
            raise InputRejected(f"interaction: operator {op!r} is not one of {known} of its own {name}")
        op = op()
    matrix = np.asarray(op.toarray() if hasattr(op, "toarray") else op)
    if name != "Oscillator":
        n = int(sub.ncut)
        if matrix.shape == (2 * n + 1,) * 2 and np.array_equal(matrix, np.diag(np.arange(-n, n + 1))):
            return "n"
    else:
        a = np.diag(np.sqrt(np.arange(1, int(sub.truncated_dim))), 1)
        for kind, value in (("a", a), ("a+", a.T), ("x", a + a.T)):
            if matrix.shape == value.shape and np.array_equal(matrix, value):
                return kind
    raise InputRejected(f"interaction: the operator on {name} is not the charge n, a or a+ (nor a + a+ as a matrix)")


def _coupling(hs, subs) -> float:
    """g of the only interaction of a two-body HilbertSpace, as g·n₁n₂ or g·n(a + a⁺); 0.0 without interactions."""
    terms = list(hs.interaction_list)
    if not terms:
        return 0.0
    if len(terms) != 1 or type(terms[0]).__name__ != "InteractionTerm":
        raise InputRejected("HilbertSpace: expected one interaction given as g, op1, op2 (no string, no Qobj), got "
                            f"{[type(t).__name__ for t in terms]}")
    t = terms[0]
    g = complex(t.g_strength)
    if g.imag != 0:
        raise InputRejected("interaction: g must be real")
    ops = list(t.operator_list)
    if sorted(i for i, _ in ops) != [0, 1]:
        raise InputRejected("interaction: expected one operator on each of the two subsystems")
    kinds = sorted(_operator_kind(op, subs[i]) for i, op in ops)
    if not isinstance(t.add_hc, (bool, np.bool_)):
        raise InputRejected("interaction: add_hc must be a boolean")
    if kinds in (["n", "n"], ["n", "x"]):               # already Hermitian: + h.c. doubles it
        return _finite_real(g.real * (2.0 if t.add_hc else 1.0), "g")
    if t.add_hc and kinds in (["a", "n"], ["a+", "n"]):
        return _finite_real(g.real, "g")
    raise InputRejected(f"interaction: {' x '.join(kinds)} with add_hc={t.add_hc} is not g n1 n2 nor g n (a + a+)")


def _hilbert_space(hs, k: int, width: float, deadline):
    """(kind, intervals, float norm bound, cutoff) of a scqubits HilbertSpace of two bodies."""
    subs = list(hs.subsystem_list)
    names = [type(q).__name__ for q in subs]
    transmons = ("Transmon", "TunableTransmon")
    if len(subs) != 2 or not (names[0] in transmons or names[1] in transmons) or \
            any(n not in (*transmons, "Oscillator") for n in names):
        raise InputRejected(f"HilbertSpace: expected two (tunable) transmons, or one and an Oscillator, got {names}")
    if k > int(hs.dimension):
        raise InputRejected(f"k = {k} is beyond the dimension {hs.dimension} of the HilbertSpace")
    g = _coupling(hs, subs)
    kind = f"HilbertSpace[{', '.join(names)}]"
    if "Oscillator" not in names:
        from rigorous_levels.coupled_rotors import guaranteed_two_rotor_levels
        (r1, d1, n1), (r2, d2, n2) = map(_rotor_of, subs)
        iv = guaranteed_two_rotor_levels(r1, r2, g, k, width, deadline=deadline)
        norm = sum(norm_H(r.E_C, r.potential_energy, r.n_g, n) for r, n in ((r1, n1), (r2, n2))) + abs(g) * n1 * n2
        return kind, _widened(iv, d1 + d2, width), norm, max(n1, n2)
    from rigorous_levels.coupled_resonator import guaranteed_coupled_levels
    osc, qubit = subs if names[0] == "Oscillator" else subs[::-1]
    r, delta, n = _rotor_of(qubit)
    omega, photons = _finite_real(osc.E_osc, "E_osc"), int(osc.truncated_dim)
    iv = guaranteed_coupled_levels(r, omega, g, k, width, deadline=deadline)
    norm = norm_H(r.E_C, r.potential_energy, r.n_g, n) + omega * photons + 2 * abs(g) * n * math.sqrt(photons)
    return kind, _widened(iv, delta, width), norm, n


def _overflow_is_a_refusal(fn):
    """An OverflowError (scqubits' own EJ property with d = 1e200, a float conversion) is InputRejected, never a crash."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except OverflowError as e:
            raise InputRejected(f"a value of the object is beyond the float64 range ({e})") from None
    return wrapper


@_overflow_is_a_refusal
def guaranteed_from_scqubits(qubit, k: int = 6, width: float = 1e-10, *, tolerance: Optional[float] = None,
                             deadline: Optional[float] = None) -> ScqubitsCheck:
    """One line from an object the user already has → guaranteed intervals of ITS H without truncation (same
    convention: GHz, h = 1) and the verdict of its own `eigenvals()` against them, with the float tolerance
    32·eps·‖H‖ declared. Accepted, everything else refused with the reason (scqubits is not imported here):

      Transmon(EJ, EC, ng, ncut);  TunableTransmon(EJmax, EC, d, flux, ng, ncut);  Fluxonium(EJ, EC, EL, flux, cutoff);
      HilbertSpace of two (tunable) transmons with one interaction g·n₁n₂, or of one and an Oscillator with one
      interaction g·n(a + a⁺) (given as n and a or a⁺ with add_hc=True), or with no interaction."""
    from rigorous_levels import multiport as MP
    from rigorous_levels.guaranteed_intervals import guaranteed_levels
    name = type(qubit).__name__
    k = _integer(k, "k", 1)
    if name in ("Transmon", "TunableTransmon"):
        r, delta, cut = _rotor_of(qubit)
        iv = _widened(guaranteed_levels(r, k, width, deadline=deadline, method="lehmann"), delta, width)
        norm = norm_H(r.E_C, r.potential_energy, r.n_g, cut)
    elif name == "Fluxonium":
        from rigorous_levels.fluxonium import Fluxonium, guaranteed_fluxonium_levels
        ec, ej, el, flux, cut = (float(getattr(qubit, a)) for a in ("EC", "EJ", "EL", "flux", "cutoff"))
        iv = guaranteed_fluxonium_levels(Fluxonium(E_C=ec, E_J=ej, E_L=el, flux=flux), k, width, deadline=deadline)
        cut = int(cut)
        norm = math.sqrt(8 * el * ec) * (cut + 0.5) + ej                              # Gershgorin: ω(N+½) + E_J
    elif name == "HilbertSpace":
        name, iv, norm, cut = _hilbert_space(qubit, k, width, deadline)
    else:
        raise InputRejected(f"expected a scqubits Transmon, TunableTransmon, Fluxonium or HilbertSpace, got {name}")
    tol = FLOOR_FACTOR * EPS * norm
    if tolerance is not None:
        tol = _finite_real(tolerance, "tolerance")
        if tol < 0:
            raise InputRejected("tolerance must be >= 0")
    levels = tuple(float(x) for x in qubit.eigenvals(evals_count=k))
    out = MP.Output("numpy_rotor", f"scqubits {name} cutoff {cut}", levels, "GHz", "OK", "", 0.0, "process")
    return ScqubitsCheck(name, iv, levels, MP.compare(iv, "GHz", out, tolerance=tol), tol, cut)


check = guaranteed_from_scqubits


def assert_inside(levels, intervals, tolerance: float = 0.0, unit: str = "GHz") -> None:
    """Assertion helper for other people's regression tests: `levels` (any float sequence, in `unit`) must fall
    inside the guaranteed `intervals` (within `tolerance`, same unit as the intervals: GHz); otherwise AssertionError
    with the per-level verdict. Fewer or more levels than intervals is an error too (never a partial pass)."""
    from rigorous_levels import multiport as MP
    try:
        lev = tuple(float(x) for x in levels)
    except (TypeError, ValueError, OverflowError):
        raise AssertionError(f"levels: expected a sequence of numbers, got {type(levels).__name__}") from None
    if not isinstance(unit, str):                     # an unhashable unit ([1], {}) raised TypeError (NEMESIS delta)
        raise MP.OutOfDomain(f"unit: expected a string, got {type(unit).__name__}")
    out = MP.Output("numpy_rotor", "levels", lev, unit, "OK", "", 0.0, "caller")
    v = MP.compare(intervals, "GHz", out, tolerance=tolerance)
    if v.overall not in ("INSIDE", "INSIDE_TOLERANCE"):
        raise AssertionError(f"{v.overall}: {v.reason}; per level {v.per_level}")


def compare(r: Rotor, k: int = 6, *, tol_ours: float = 1e-11, tol_scq: float = 1e-10) -> Dict:
    """Cross-check: scqubits (auto) against our solver. Shift on the transitions E_j − E_0 and on the absolute
    energies, in GHz. If one of the two does not converge, it says so and gives no shift."""
    a = scqubits_spectrum(r, k, check="auto", tol=tol_scq)
    b = _our_spectrum(r, k, tol_ours)
    if a.state not in (OK, OK_FLOAT_FLOOR) or b.state != OK:
        return {"state": NOT_CONVERGED, "scqubits": a.state, "ours": b.state, "threshold_origin": a.threshold_origin,
                "transition_shift": None, "absolute_shift": None}
    ea, eb = np.array(a.energies), np.array(b.energies)
    return {"state": OK, "scqubits": a.state, "ours": b.state, "threshold_origin": a.threshold_origin,
            "transition_shift": float(np.max(np.abs((ea - ea[0]) - (eb - eb[0])))),
            "absolute_shift": float(np.max(np.abs(ea - eb))), "ncut": a.ncut, "nmax": b.nmax,
            "engine": a.engine}


# deprecated Italian field names of 0.2.0 (DeprecationWarning on use; removed in a later release)
add_field_aliases(ScqubitsSpectrum, {"energie": "energies", "errore": "error", "soglia": "threshold", "stato": "state",
                                     "motore": "engine", "soglia_origine": "threshold_origin", "pavimento": "floor",
                                     "unita": "unit", "regola": "rule"})
