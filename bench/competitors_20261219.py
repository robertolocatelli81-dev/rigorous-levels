# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""The same transmons given to every solver installed here, against a known truth (prototype, 2026-12-19).

    python bench/competitors_20261219.py OUT.json [CASES]      # CASES per set, default 20 (2 sets)

Sets (the generators of bench/readme_numbers.py, same seeds): device regime (E_C ~ U(0.05, 1), E_J/E_C = 10^U(0, 3),
n_g ~ U(0, 1)) and wide range (E_C = 1, E_J/E_C = 10^U(-1, 6)); H = 4E_C(n - n_g)^2 - E_J cos(phi), 6 levels.
Truth: mpmath at 50 digits on a basis larger than any here (readme_numbers.reference); it is not proven, so every
truth must also lie inside our guaranteed intervals (checked, a failure stops the run).
Solvers, each at the fixed charge cut NCUT = 30 a user would pick (absent ones are listed, not run): scqubits
Transmon, QuTiP Qobj.eigenenergies, numpy eigvalsh, mpmath eigsy at 30 digits, python-flint acb_mat.eig "rump" (an
enclosure of the eigenvalues of the TRUNCATED matrix), and ours: the float solver `spectrum` (declared error), and
`guaranteed_levels` with method "bisect" (default) and "predicted".
"wrong" = |E_j - truth_j| > 1e-6 (unit of E_C, GHz). Positive controls, in the output: numpy at ncut 3 must be wrong on
some case; a truth moved by 1e-9 must fall outside our intervals on some level.
Timings: median of the per-case times of one call, one BLAS thread advised (OMP_NUM_THREADS=1); for the ratio only."""
import importlib
import json
import math
import platform
import statistics
import sys
import time
from fractions import Fraction

import mpmath
import numpy as np
from mpmath.matrices.eigen_symmetric import tridiag_eigen

import rigorous_levels
from rigorous_levels import Rotor, guaranteed_levels, spectrum

K, NCUT, TOL = 6, 30, 1e-6


def device_regime(n):
    rng = np.random.default_rng(20261108)
    out = []
    for _ in range(200):
        ec = float(rng.uniform(0.05, 1.0))
        rap = float(10 ** rng.uniform(0, 3))
        ng = float(rng.uniform(0, 1))
        out.append((ec, ec * rap, ng))
    return out[:n]


def wide_range(n):
    rng = np.random.default_rng(7)
    for _ in range(200):
        rng.uniform(-1, 6)
        rng.integers(1, 5)
    return [(1.0, float(10 ** rng.uniform(-1, 6)), float(rng.uniform(0, 1))) for _ in range(200)][:n]


def truth(ec, ej, ng):
    """readme_numbers.reference, scaled by E_C: 50 digits, implicit QL on the tridiagonal, a basis of
    |n| <= |n_g| + 40 + 8 (E_J/E_C)^(1/4)."""
    mpmath.mp.dps = 50
    x = mpmath.mpf(ej) / mpmath.mpf(ec)          # at 50 digits: ej / ec in floats moved a level by 3e-16 (first run)
    nc = math.ceil(abs(ng)) + 40 + math.ceil(8 * abs(ej / ec) ** 0.25)
    d = [4 * (mpmath.mpf(n) - mpmath.mpf(ng)) ** 2 for n in range(-nc, nc + 1)]
    e = [-x / 2] * (len(d) - 1) + [mpmath.mpf(0)]
    tridiag_eigen(mpmath.mp, d, e)
    return [Fraction(str(v)) * Fraction(ec) for v in sorted(d)[:K]]


def charge_matrix(ec, ej, ng, ncut):
    n = np.arange(-ncut, ncut + 1, dtype=float)
    return np.diag(4 * ec * (n - ng) ** 2) - ej / 2 * (np.eye(2 * ncut + 1, k=1) + np.eye(2 * ncut + 1, k=-1))


def timed(f):
    t = time.perf_counter()
    r = f()
    return r, time.perf_counter() - t


def solvers():
    out = {}
    try:
        sq = importlib.import_module("scqubits")
        sq.settings.PROGRESSBAR_DISABLED = True
        out["scqubits Transmon"] = (sq.__version__, lambda ec, ej, ng: sq.Transmon(
            EJ=ej, EC=ec, ng=ng, ncut=NCUT, truncated_dim=K).eigenvals(evals_count=K))
    except ImportError:
        out["scqubits Transmon"] = None
    try:
        qt = importlib.import_module("qutip")
        out["QuTiP eigenenergies"] = (qt.__version__, lambda ec, ej, ng: qt.Qobj(charge_matrix(ec, ej, ng, NCUT))
                                      .eigenenergies(eigvals=K))
    except ImportError:
        out["QuTiP eigenenergies"] = None
    out["numpy eigvalsh"] = (np.__version__, lambda ec, ej, ng: np.linalg.eigvalsh(charge_matrix(ec, ej, ng, NCUT))[:K])

    def mp30(ec, ej, ng):
        mpmath.mp.dps = 30
        A = mpmath.matrix(charge_matrix(ec, ej, ng, NCUT).tolist())
        return sorted(mpmath.eigsy(A, eigvals_only=True))[:K]
    out["mpmath eigsy 30 digits"] = (mpmath.__version__, mp30)
    try:
        fl = importlib.import_module("flint")

        def arb(ec, ej, ng):
            fl.ctx.prec = 128
            E = fl.acb_mat(fl.arb_mat(charge_matrix(ec, ej, ng, NCUT).tolist())).eig(algorithm="rump")
            return sorted(E, key=lambda z: float(z.real.mid()))[:K]
        out["python-flint acb_mat.eig rump"] = (fl.__version__, arb)
    except ImportError:
        out["python-flint acb_mat.eig rump"] = None
    return out


def main(path, n):
    cases = device_regime(n) + wide_range(n)
    rows = {name: {"version": v[0] if v else None, "wrong_levels": 0, "cases_wrong": 0, "max_error": 0.0,
                   "times": [], "truth_inside": 0} for name, v in solvers().items()}
    ours = {m: {"times": [], "inside": 0, "max_width": 0.0} for m in ("bisect", "predicted")}
    flt = {"times": [], "wrong_levels": 0, "error_beyond_declared": 0}
    same_ends = same_prec = 0
    control_shift_outside = control_ncut3_wrong = 0
    for ec, ej, ng in cases:
        ref = truth(ec, ej, ng)
        r = Rotor.transmon(ec, ej, n_g=ng)
        ivs = {}
        for m in ours:
            iv, t = timed(lambda: guaranteed_levels(r, K, method=m))
            ivs[m] = iv
            ours[m]["times"].append(t)
            inside = sum(iv.low[j] <= ref[j] <= iv.high[j] for j in range(K))
            if inside != K:
                raise SystemExit(f"truth outside our {m} intervals at {(ec, ej, ng)}: the truth or this code is wrong")
            ours[m]["inside"] += inside
            ours[m]["max_width"] = max(ours[m]["max_width"], iv.max_width)
        same_ends += ivs["bisect"].strings == ivs["predicted"].strings and ivs["bisect"].N == ivs["predicted"].N
        same_prec += ivs["bisect"].prec == ivs["predicted"].prec
        control_shift_outside += any(not ivs["bisect"].low[j] <= ref[j] + Fraction(1, 10 ** 9) <= ivs["bisect"].high[j]
                                     for j in range(K))
        e3 = np.linalg.eigvalsh(charge_matrix(ec, ej, ng, 3))[:K]
        control_ncut3_wrong += any(abs(float(e3[j] - ref[j])) > TOL for j in range(K))
        s, t = timed(lambda: spectrum(r, K))
        flt["times"].append(t)
        for j in range(K):
            err = abs(Fraction(float(s.energies[j])) - ref[j])
            flt["wrong_levels"] += err > TOL
            flt["error_beyond_declared"] += err > Fraction(s.error)
        for name, v in solvers().items():
            if v is None:
                continue
            got, t = timed(lambda: v[1](ec, ej, ng))
            row = rows[name]
            row["times"].append(t)
            bad = 0
            for j in range(K):
                if name.startswith("python-flint"):
                    # the enclosure as floats rounded outwards by one ulp (the comparison is with a 50-digit truth)
                    lo, hi = float(got[j].real.lower()), float(got[j].real.upper())
                    inside = (math.isfinite(lo) and math.isfinite(hi)
                              and Fraction(math.nextafter(lo, -math.inf)) <= ref[j] <= Fraction(math.nextafter(hi, math.inf)))
                    row["truth_inside"] += inside
                    val = Fraction(float(got[j].real.mid()))
                else:
                    val = Fraction(str(got[j])) if name.startswith("mpmath") else Fraction(float(got[j]))
                err = abs(val - ref[j])
                row["max_error"] = max(row["max_error"], float(err))
                bad += err > TOL
            row["wrong_levels"] += bad
            row["cases_wrong"] += bad > 0
    med = lambda x: statistics.median(x) if x else None          # noqa: E731
    out = {"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "platform": platform.platform(),
           "python": sys.version.split()[0], "rigorous_levels": rigorous_levels.__version__,
           "rigorous_levels_file": rigorous_levels.__file__, "cases": len(cases), "levels": len(cases) * K,
           "positive_controls": {"numpy_ncut3_cases_wrong": control_ncut3_wrong,
                                 "truth_plus_1e-9_outside_cases": control_shift_outside},
           "ours": {m: {"median_s": med(v["times"]), "truth_inside": v["inside"], "max_width": v["max_width"]}
                    for m, v in ours.items()},
           "ours_predicted_same_ends_as_bisect": same_ends, "ours_predicted_same_prec": same_prec,
           "ours_float_spectrum": {"median_s": med(flt["times"]), "wrong_levels": flt["wrong_levels"],
                                   "error_beyond_declared": flt["error_beyond_declared"]},
           "others": {k: dict({x: y for x, y in v.items() if x != "times"}, median_s=med(v["times"]))
                      for k, v in rows.items()}}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20)
