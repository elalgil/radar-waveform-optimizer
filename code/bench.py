"""Benchmark: run several solvers on the public instances, on one thread, and record objective vs. time.

    python3 bench.py --solvers gd power                 # all 12 instances, short and long run
    python3 bench.py --solvers gd --only A_1.npz --runs short

Each solver is given as a short name from SOLVERS below (a function run(param, max_time) -> core.Best).
Every instance is loaded once (not timed); each (solver, run) gets a fresh clock, exactly like grading.
The final value is recomputed with problem.objective(problem.project(x)), as the grader does.
Results are merged into results/bench.json:  {instance: {run: {solver: {"f", "time", "hist"}}}}.
For the official check, also run the grading script on the wrapper files (baseline_gd.py, ...).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import glob  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", "radar_package"))
sys.path.insert(0, HERE)
sys.path.insert(1, PKG)
import problem  # noqa: E402

RUNS = {"short": 5.0, "long": 20.0}
SOLVERS = {                      # name -> "module:function"
    "gd": "baselines:run_gd",
    "power": "baselines:run_power",
    # stage 1 (improved_baseline/): better starting point + the same baseline local solver
    "spec_gd": "improved_baseline.solvers:run_spectral_gd",
    "spec_power": "improved_baseline.solvers:run_spectral_power",
    "sdr_gd": "improved_baseline.solvers:run_sdr_gd",
    "sdr_power": "improved_baseline.solvers:run_sdr_power",
    # model v0.1 (model_v0_1/): the research-summary algorithms, see model_v0_1/README.md
    "v01_gd": "model_v0_1.pipeline:run_v01_gd",
    "v01_cd": "model_v0_1.pipeline:run_v01_cd",
    "v01_lbfgs": "model_v0_1.pipeline:run_v01_lbfgs",
    "v01_gmm": "model_v0_1.pipeline:run_v01_gmm",
    "v01_cd_lbfgs": "model_v0_1.pipeline:run_v01_cd_lbfgs",
    "v01_summary": "model_v0_1.pipeline:run_v01_summary",
    "v01_lbfgs_spec": "model_v0_1.pipeline:run_v01_lbfgs_spec",      # v0.1 default (D15)
    # time-dependent workflows (D16): dispatch by max_time, or force one workflow
    "v01_timed": "model_v0_1.workflows:run_by_time",
    "v01_short": "model_v0_1.workflows:run_short",
    "v01_long": "model_v0_1.workflows:run_long",
}


def get(name):
    mod, fn = SOLVERS[name].split(":")
    return getattr(importlib.import_module(mod), fn)


def thin(hist, k=400):
    """Keep at most ~k points of the history (always the first and last)."""
    if len(hist) <= k:
        return hist
    idx = np.unique(np.linspace(0, len(hist) - 1, k).astype(int))
    return [hist[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solvers", nargs="+", default=list(SOLVERS))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--runs", nargs="+", default=["short", "long"], choices=list(RUNS))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "bench.json"))
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(PKG, "public", "*.npz")))
    if a.only:
        files = [f for f in files if os.path.basename(f) in a.only]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    fns = {s: get(s) for s in a.solvers}          # import before timing, as the grader does
    for f in files:
        name = os.path.basename(f)
        param = problem.load(f)
        for r in a.runs:
            for s in a.solvers:
                np.random.seed(0)
                t0 = time.perf_counter()
                best = fns[s](param, RUNS[r])
                el = time.perf_counter() - t0
                val = float(problem.objective(problem.project(best.x, param), param))
                ok = el <= RUNS[r]
                res.setdefault(name, {}).setdefault(r, {})[s] = {
                    "f": val, "time": el, "ok": ok, "iters": len(best.hist), "hist": thin(best.hist),
                    "info": getattr(best, "info", None)}          # start diagnostics (improved_baseline)
                print(f"{name:8s} {r:5s} {s:12s} f={val:+.8f}  t={el:6.2f}s  evals={len(best.hist):6d}"
                      f"{'' if ok else '  LATE'}", flush=True)
        json.dump(res, open(a.out, "w"))
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
