# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""bench/coupled_rotors_20261229.py — what the usual truncations of a scqubits HilbertSpace cost, against guaranteed
intervals: (1) transmon + oscillator, (2) the static ZZ of two transmons, (3) 60 seeded pairs of transmons: ZZ
intervals against a float64 matrix of a larger basis (positive control: a value moved by 1 kHz is outside)."""
import platform
import random
import statistics
import time
import warnings

import numpy as np
import scqubits as sq

from rigorous_levels import OutOfDomain, Rotor, guaranteed_from_scqubits, guaranteed_zz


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
    warnings.simplefilter("ignore")
    print(platform.platform(), "Python", platform.python_version(), "scqubits", sq.__version__)
    print("(1) Transmon(E_J 20, E_C 0.25) + Oscillator(6 GHz), g 0.12, 12 levels: photons, qubit levels, verdict, worst error")
    for photons, dim in ((4, 5), (6, 6), (10, 10), (20, 16)):
        q = sq.Transmon(EJ=20.0, EC=0.25, ng=0.0, ncut=30, truncated_dim=dim)
        o = sq.Oscillator(E_osc=6.0, truncated_dim=photons)
        hs = sq.HilbertSpace([q, o])
        hs.add_interaction(g=0.12, op1=q.n_operator, op2=o.creation_operator, add_hc=True)
        t = time.perf_counter()
        c = guaranteed_from_scqubits(hs, 12, 1e-9)
        t = time.perf_counter() - t
        worst = max(max(float(l) - x, x - float(h), 0.0) for l, h, x in zip(c.intervals.low, c.intervals.high, c.levels))
        print(f"    {photons:3d} {dim:3d}  {c.verdict.overall:<17} {1e6 * worst:12.4f} kHz   ({t:.2f} s)")
    a, b, g = Rotor.transmon(0.30, 15.0), Rotor.transmon(0.28, 13.0), 0.02
    z = guaranteed_zz(a, b, g)
    print(f"(2) ZZ, E_J 15 and 13, E_C 0.30 and 0.28, g 0.02: [{1e6 * float(z.low):.4f}, {1e6 * float(z.high):.4f}] kHz "
          f"({z.seconds:.2f} s); scqubits, levels kept per qubit:")
    for dim in (3, 4, 5, 6, 8, 16):
        q1 = sq.Transmon(EJ=15.0, EC=0.30, ng=0.0, ncut=30, truncated_dim=dim)
        q2 = sq.Transmon(EJ=13.0, EC=0.28, ng=0.0, ncut=30, truncated_dim=dim)
        hs = sq.HilbertSpace([q1, q2])
        hs.add_interaction(g=g, op1=q1.n_operator, op2=q2.n_operator)
        hs.generate_lookup()
        e = {ij: float(hs.energy_by_bare_index(ij)) for ij in ((0, 0), (0, 1), (1, 0), (1, 1))}
        x = e[1, 1] - e[1, 0] - e[0, 1] + e[0, 0]
        off = max(float(z.low) - x, x - float(z.high), 0.0)
        print(f"    {dim:3d}  {1e6 * x:12.4f} kHz   outside by {1e6 * off:.4f} kHz")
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
    print(f"(3) 60 pairs: {len(times)} ZZ intervals, {inside} contain the float value (+-1e-11 GHz), positive control seen "
          f"{seen}; labels refused {refused} {reasons}; median {statistics.median(times):.2f} s, max {max(times):.2f} s")


if __name__ == "__main__":
    main()
