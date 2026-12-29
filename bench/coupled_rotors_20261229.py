# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""bench/coupled_rotors_20261229.py — two coupled transmons: (1) the static ZZ of the README example, (2) 60 seeded pairs:
ZZ intervals against a float64 matrix of a larger basis (positive control: a value moved by 1 kHz is outside)."""
import platform
import random
import statistics
import time

import numpy as np

from rigorous_levels import OutOfDomain, Rotor, guaranteed_zz


def zz_float(r1, r2, g, n=16):
    """ZZ (GHz) from float64 on |n| ≤ n, labels by the largest overlap with the bare products."""
    ns = np.arange(-n, n + 1)
    bare = []
    for r in (r1, r2):
        H = np.diag(4 * r.E_C * (ns - r.n_g) ** 2) + r.cosines[0][1] / 2 * (np.eye(len(ns), k=1) + np.eye(len(ns), k=-1))
        E, V = np.linalg.eigh(H)
        bare.append((E[:16], (V.T @ (ns[:, None] * V))[:16, :16]))
    (e1, q1), (e2, q2) = bare
    E, V = np.linalg.eigh(np.diag(np.add.outer(e1, e2).ravel()) + g * np.kron(q1, q2))
    lev = {(i, j): E[np.argmax(np.abs(V[i * 16 + j]))] for i in (0, 1) for j in (0, 1)}
    return lev[1, 1] - lev[1, 0] - lev[0, 1] + lev[0, 0]


def main():
    print(platform.platform(), "Python", platform.python_version(), "numpy", np.__version__)
    a, b, g = Rotor.transmon(0.30, 15.0), Rotor.transmon(0.28, 13.0), 0.02
    z = guaranteed_zz(a, b, g)
    print(f"(1) ZZ, E_J 15 and 13, E_C 0.30 and 0.28, g 0.02: [{1e6 * float(z.low):.4f}, {1e6 * float(z.high):.4f}] kHz "
          f"({z.seconds:.2f} s)")
    rng = random.Random(20261229)
    inside = seen = refused = 0
    times, reasons = [], {}
    for _ in range(60):
        r1 = Rotor.transmon(rng.uniform(0.15, 0.35), rng.uniform(8, 25), rng.uniform(0, 0.5))
        r2 = Rotor.transmon(rng.uniform(0.15, 0.35), rng.uniform(8, 25), rng.uniform(0, 0.5))
        g = rng.uniform(-0.05, 0.05)
        t = time.perf_counter()
        try:
            z = guaranteed_zz(r1, r2, g)
        except OutOfDomain as e:
            refused += 1
            key = str(e).split(": ")[-1].split(" ")[0] if "overlap" not in str(e) else "mixed"
            reasons[key] = reasons.get(key, 0) + 1
            continue
        times.append(time.perf_counter() - t)
        x = zz_float(r1, r2, g)
        inside += float(z.low) - 1e-11 <= x <= float(z.high) + 1e-11
        seen += not float(z.low) - 1e-11 <= x + 1e-6 <= float(z.high) + 1e-11
    print(f"(2) 60 pairs: {len(times)} ZZ intervals, {inside} contain the float value (+-1e-11 GHz), positive control seen "
          f"{seen}; labels refused {refused} {reasons}; median {statistics.median(times):.2f} s, max {max(times):.2f} s")


if __name__ == "__main__":
    main()
