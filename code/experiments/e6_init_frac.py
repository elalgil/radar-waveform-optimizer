"""E6: re-tune init_frac (the share of the time budget given to the spectral start) after the O1 fix.

    python experiments/e6_init_frac.py [instances...]     (default B_1 C_1 D_1), from code/

    # E6b: the same on the v2 (complex64) GD of D11, with plain GD from x0 run back to back as a reference (O5)
    python experiments/e6_init_frac.py --out e6b_init_frac_v2 --with-gd --short 0.15 0.25 0.35 0.5 --long 0.1 0.3 0.5

Options: --out NAME (results/NAME.json), --with-gd (also run `baselines.run_gd` from x0 in every repeat, in the
same position of the sequence), --short / --long FRACS (override the grids), --repeats R.
E6 itself (results/e6_init_frac.*) ran with the v1 complex128 GD (started 13:13, before D11 reached this
checkout).

Why again: E3 tuned init_frac with the old LOBPCG, which overshot its budget on D (7.15 s for 5.4 s) and
under-used it in the D short run. It also ran in parallel with E2, so its rows carry ±10% or more of noise. Now
that the start respects its budget (D10, E5), the frac curve should be smooth and its optimum trustworthy.

Setup:
  * Full solver: spectral start + GD baseline (`run_init_local(init="spectral", local="gd", init_frac=...)`).
  * Short run (5 s): frac in {0.15, 0.25, 0.35, 0.5, 0.65}. Long run (20 s): frac in {0.05, 0.1, 0.2, 0.3, 0.5}.
    The grids are centered where E3 suggested the optimum.
  * Two repeats. The second runs the grid in reverse order, so a slow drift in machine speed does not favour
    one end of the grid. Seeds are 0 and 1.
  * One process, back to back, nothing else running (AGENTS.md timing discipline).
  * Health check: every run records `evals`, the number of best-point updates, which counts GD iterations. A
    run with far fewer evals than its neighbours was slowed by the machine and should not be trusted.

Output: results/e6_init_frac.json and the printed log (redirect it to results/e6_init_frac.log).
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402
from baselines import run_gd  # noqa: E402
from improved_baseline.solvers import run_init_local  # noqa: E402

RUNS = {"short": 5.0, "long": 20.0}
GRID = {"short": [0.15, 0.25, 0.35, 0.5, 0.65], "long": [0.05, 0.1, 0.2, 0.3, 0.5]}
REPEATS = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instances", nargs="*", default=["B_1.npz", "C_1.npz", "D_1.npz"])
    ap.add_argument("--out", default="e6_init_frac")
    ap.add_argument("--with-gd", action="store_true", help="also run plain GD from x0 (key 'gd') in every repeat")
    ap.add_argument("--short", nargs="+", type=float, default=GRID["short"])
    ap.add_argument("--long", nargs="+", type=float, default=GRID["long"])
    ap.add_argument("--repeats", type=int, default=REPEATS)
    a = ap.parse_args()
    grids = {"short": a.short, "long": a.long}
    path = os.path.join(CODE, "results", f"{a.out}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name in a.instances:
        t = time.perf_counter()
        p = problem.load(os.path.join(PKG, "public", name))
        print(f"--- {name}: N={p.N} (load {time.perf_counter() - t:.0f} s)", flush=True)
        out = res.setdefault(name, {})
        for rep in range(a.repeats):
            for run, T in RUNS.items():
                keys = (["gd"] if a.with_gd else []) + grids[run]       # the gd reference runs first in rep 0 ...
                if rep % 2 == 1:
                    keys = keys[::-1]                                   # ... and last in rep 1
                for fr in keys:
                    t0 = time.perf_counter()
                    if fr == "gd":
                        best = run_gd(p, T)
                        i = {"t_after_init": 0.0, "f_start": float(p.objective(p.x0)), "eig_method": "x0"}
                    else:
                        best = run_init_local(p, T, init="spectral", local="gd", init_frac=fr, seed=rep)
                        i = best.info
                    el = time.perf_counter() - t0
                    f = float(problem.objective(problem.project(best.x, p), p))
                    row = {"f": f, "time": el, "evals": len(best.hist), "t_after_init": i["t_after_init"],
                           "f_start": i.get("f_start"), "eig": i.get("eig_method"), "seed": rep}
                    out.setdefault(run, {}).setdefault(str(fr), []).append(row)
                    print(f"  rep{rep} {run:5s} frac={str(fr):<5} f={f:.6f} t={el:5.2f}s evals={row['evals']:5d} "
                          f"start {row['f_start']:.4f} ended {row['t_after_init']:.2f}s [{row['eig']}]", flush=True)
                    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
