"""O1 check: does the spectral start now respect its time budget, and is the start still as good?

    python experiments/o1_lobpcg_timing.py [instances...]        (default A_1 B_1 D_1), from code/

For each instance, `spectral_start(method="lobpcg")` runs with budgets of 0.4, 1.35, 2.25 and 5.4 s, three times
each (different seeds). 1.35 s and 5.4 s are init_frac 0.3 of the short and long runs; 2.25 s is frac 0.5 of the
short run. We record:
  * the time used and the ratio time / budget (target: <= 1.0);
  * f(start), to compare with E1, which used the old maxiter-based LOBPCG;
  * the LOBPCG iterations and chunks.
The full solver (spectral + GD, init_frac 0.3) is also run once in the short run, to see where the start ends
and what the final value is. On A (N = 64) LOBPCG is forced, which was the worst case of O1 (32 s for a 0.4 s
budget); the production path uses the dense eigh there.

Output: results/o1_lobpcg_timing.json, plus the printed log (redirect it to results/o1_lobpcg_timing.log).
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402
from improved_baseline.init_spectral import spectral_start  # noqa: E402
from improved_baseline.solvers import run_spectral_gd  # noqa: E402

BUDGETS = (0.4, 1.35, 2.25, 5.4)
REPEATS = 3


def main():
    names = sys.argv[1:] or ["A_1.npz", "B_1.npz", "D_1.npz"]
    path = os.path.join(CODE, "results", "o1_lobpcg_timing.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name in names:
        t = time.perf_counter()
        p = problem.load(os.path.join(PKG, "public", name))
        print(f"--- {name}: N={p.N} (load {time.perf_counter() - t:.0f} s)", flush=True)
        out = {"starts": {}}
        for b in BUDGETS:
            rows = []
            for seed in range(REPEATS):
                x, info = spectral_start(p, b, np.random.default_rng(seed), method="lobpcg")
                rows.append({"t": info["t_init"], "ratio": info["t_init"] / b, "f_start": info["f_start"],
                             "eig": info["eig_method"]})
            out["starts"][str(b)] = rows
            ts = [r["t"] for r in rows]
            fs = [r["f_start"] for r in rows]
            print(f"  budget {b:4.2f}s: time {min(ts):.2f}-{max(ts):.2f}s (max ratio {max(ts) / b:.2f})  "
                  f"f_start {min(fs):.4f}-{max(fs):.4f}  [{rows[0]['eig']}]", flush=True)
        t0 = time.perf_counter()
        best = run_spectral_gd(p, 5.0)
        el = time.perf_counter() - t0
        f = float(problem.objective(problem.project(best.x, p), p))
        out["solver_short"] = {"f": f, "time": el, "t_after_init": best.info["t_after_init"],
                               "eig": best.info.get("eig_method"), "evals": len(best.hist)}
        print(f"  solver spec_gd short: f={f:.6f} t={el:.2f}s start ended at {best.info['t_after_init']:.2f}s "
              f"(budget 1.35 s) [{best.info.get('eig_method')}] evals={len(best.hist)}", flush=True)
        res[name] = out
        json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
