# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""bench/speed_lehmann_20261229.py — the three methods of guaranteed_levels and scqubits on the same seeded transmons:
200 with E_J/E_C from 1 to 1e5 and 200 of the device regime (E_J/E_C 20 to 100), 6 levels, width 1e-12, and a sweep of
1000 values of n_g. Counted: GUARANTEED results, pairs of enclosures without a common point (must be 0), scqubits' levels
(ncut 30) farther than 1e-6 from the interval. Positive control: an enclosure moved by 1e-11 must have no common point."""
import platform
import statistics
import time
import warnings
from dataclasses import replace
from fractions import Fraction

import numpy as np

from rigorous_levels import Rotor, guaranteed_levels
from rigorous_levels.guaranteed_intervals import METHODS

try:
    import scqubits as sq
except ImportError:
    sq = None


def meet(a, b):
    return all(max(x, y) <= min(z, t) for x, y, z, t in zip(a.low, b.low, a.high, b.high))


def timed(f):
    t = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t


def line(name, t):
    print(f"  {name:<10} median {1e3 * statistics.median(t):8.3f} ms   total {sum(t):8.3f} s   max {1e3 * max(t):10.2f} ms")


def main():
    warnings.simplefilter("ignore")
    print(platform.platform(), "Python", platform.python_version(), "numpy", np.__version__,
          "scqubits", sq.__version__ if sq else "missing")
    rng = np.random.default_rng(20261229)
    move = Fraction(1, 10 ** 11)
    for title, lo, hi in (("E_J/E_C 1 to 1e5", 0.0, 5.0), ("E_J/E_C 20 to 100", np.log10(20), 2.0)):
        T = {m: [] for m in (*METHODS, "scqubits")}
        guaranteed = {m: 0 for m in METHODS}
        apart = seen = wrong = 0
        for _ in range(200):
            ej, ng = float(10 ** rng.uniform(lo, hi)), float(rng.uniform(0, 0.5))
            r = Rotor.transmon(1.0, ej, ng)
            iv = {}
            for m in METHODS:
                iv[m], t = timed(lambda: guaranteed_levels(r, 6, method=m))
                T[m].append(t)
                guaranteed[m] += iv[m].state == "GUARANTEED"
            a, b = iv["bisect"], iv["lehmann"]
            apart += not meet(a, b)
            seen += not meet(a, replace(b, low=tuple(x + move for x in b.low), high=tuple(x + move for x in b.high)))
            if sq:
                e, t = timed(lambda: sq.Transmon(EJ=ej, EC=1.0, ng=ng, ncut=30, truncated_dim=6).eigenvals(6))
                T["scqubits"].append(t)
                wrong += any(max(float(l) - x, x - float(h)) > 1e-6 for l, h, x in zip(b.low, b.high, e))
        print(f"{title}: 200 transmons, 6 levels, width 1e-12")
        print(f"  GUARANTEED {guaranteed}; bisect and lehmann without a common point: {apart}; positive control seen: {seen} of 200")
        if sq:
            print(f"  scqubits ncut 30 with a level off by more than 1e-6: {wrong} of 200")
        for m, t in T.items():
            if t:
                line(m, t)
    ngs = np.linspace(0, 1, 1000)
    _, t = timed(lambda: [guaranteed_levels(Rotor.transmon(0.3, 15.0, float(x)), 6, method="lehmann") for x in ngs])
    print(f"sweep of 1000 n_g, E_C = 0.3, E_J = 15: lehmann {t:.2f} s", end="")
    if sq:
        q = sq.Transmon(EJ=15.0, EC=0.3, ng=0.0, ncut=30, truncated_dim=6)

        def sweep():
            for x in ngs:
                q.ng = float(x)
                q.eigenvals(6)
        print(f", scqubits {timed(sweep)[1]:.2f} s", end="")
    print()


if __name__ == "__main__":
    main()
