# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Roberto Locatelli
"""Speed of guaranteed_levels against an older tree, and the identity of its results (prototype, 2026-12-19).

    python bench/speed_20261219.py OLD_SRC NEW_SRC OUT.json [N]

OLD_SRC, NEW_SRC: two `src` folders (for example of a `git worktree add --detach` of 0.5.2 and of this tree). Each is
run in its own interpreter (this one), on the same seeded transmons: N of the device regime, N of the wide range as
-E_J cos(phi) and N of it as -E_J cos(2 phi) (the generators of bench/readme_numbers.py), 6 levels. The old tree
runs the default; the new one the default ("bisect") and method="predicted". Reported: for each case, whether the
strings, N, prec and state of the new default are those of the old tree (they must be: the change of 2026-12-19 to
_round_dyadic is exact), and whether the predicted ends and prec are those of the default; the median time of each,
the trees being run in the order old, new, new, old and each case keeping its shorter time."""
import json
import os
import statistics
import subprocess
import sys

CHILD = r"""
import json, sys, time
import numpy as np
import rigorous_levels
from rigorous_levels import Rotor, guaranteed_levels
n, methods = int(sys.argv[1]), sys.argv[2].split(",")
rng = np.random.default_rng(20261108)
dev = []
for _ in range(200):
    ec = float(rng.uniform(0.05, 1.0)); rap = float(10 ** rng.uniform(0, 3)); ng = float(rng.uniform(0, 1))
    dev.append((ec, {1: -ec * rap}, ng))
rng = np.random.default_rng(7)
for _ in range(200):
    rng.uniform(-1, 6); rng.integers(1, 5)
wide = [(float(10 ** rng.uniform(-1, 6)), float(rng.uniform(0, 1))) for _ in range(200)]
cases = ([("device", c) for c in dev[:n]] + [("wide cos", (1.0, {1: -ej}, ng)) for ej, ng in wide[:n]]
         + [("wide cos2", (1.0, {2: -ej}, ng)) for ej, ng in wide[:n]])
guaranteed_levels(Rotor.transmon(0.3, 15.0), 1)          # flint imported before the clock starts
out = {"file": rigorous_levels.__file__, "version": rigorous_levels.__version__, "rows": []}
for kind, (ec, harm, ng) in cases:
    for m in methods:
        kw = {} if m == "default" else {"method": m}
        t = time.perf_counter()
        iv = guaranteed_levels(Rotor(ec, harm, n_g=ng), 6, **kw)
        out["rows"].append({"kind": kind, "method": m, "s": time.perf_counter() - t, "strings": iv.strings,
                            "N": iv.N, "prec": iv.prec, "state": iv.state})
print(json.dumps(out))
"""


def run(src, n, methods):
    env = dict(os.environ, PYTHONPATH=os.path.abspath(src), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([sys.executable, "-c", CHILD, str(n), ",".join(methods)], env=env, capture_output=True,
                       text=True, check=True)
    return json.loads(p.stdout)


def key(r):
    return r["strings"], r["N"], r["prec"], r["state"]


def main(old_src, new_src, path, n):
    # order old, new, new, old; each case keeps its shorter time (the load of the machine changes during a run)
    old = run(old_src, n, ["default"])
    new = run(new_src, n, ["default", "predicted"])
    new2 = run(new_src, n, ["default", "predicted"])
    old2 = run(old_src, n, ["default"])
    for first, again in ((old, old2), (new, new2)):
        for a, b in zip(first["rows"], again["rows"]):
            if key(a) != key(b):
                raise SystemExit("two runs of one tree differ: not deterministic")
            a["s"] = min(a["s"], b["s"])
    nd = [r for r in new["rows"] if r["method"] == "default"]
    npred = [r for r in new["rows"] if r["method"] == "predicted"]
    out = {"python": sys.version.split()[0], "old": old["file"], "old_version": old["version"], "new": new["file"],
           "cases": len(nd),
           "new_default_identical_to_old": sum(key(a) == key(b) for a, b in zip(old["rows"], nd)),
           "predicted_same_ends_as_default": sum(a["strings"] == b["strings"] and a["N"] == b["N"]
                                                 for a, b in zip(nd, npred)),
           "predicted_same_prec_as_default": sum(a["prec"] == b["prec"] for a, b in zip(nd, npred)),
           "median_s": {}}
    for kind in ("device", "wide cos", "wide cos2"):
        for name, rows in (("old", old["rows"]), ("new default", nd), ("new predicted", npred)):
            out["median_s"][f"{kind}: {name}"] = statistics.median(r["s"] for r in rows if r["kind"] == kind)
    for name, rows in (("old", old["rows"]), ("new default", nd), ("new predicted", npred)):
        out["median_s"][f"all: {name}"] = statistics.median(r["s"] for r in rows)
        out["median_s"][f"all, total: {name}"] = sum(r["s"] for r in rows)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 40)
