"""Stage 1 experiments on the starting points (E1, E3, E4 of improved_baseline/PLAN.md).

E2 (end-to-end, all solvers x all instances) is run with bench.py:
    python bench.py --solvers gd power spec_gd spec_power sdr_gd sdr_power --out results/bench_stage1.json

This script, from code/:
    python experiments/stage1_init.py e1 [instances...]   start quality and cost, every instance
    python experiments/stage1_init.py e3 [instances...]   sensitivity: init_frac, eigensolver, SDR rank (default B_1 C_1 D_1)
    python experiments/stage1_init.py e4 [instances...]   type A: many starts -> distinct local minima; SDP value (default A_*)

Results are merged into results/stage1_<exp>.json, and a readable log is printed (redirect it to results/*.log).
Everything runs on one BLAS thread, as in grading.

E1  For each instance and each start, f(start) and the time spent:
      * chirp x0;
      * spectral via LOBPCG with budgets 0.4 s and 1.3 s (1.3 s = 0.3 of the short run);
      * spectral via dense eigh (exact bottom eigenvectors; skipped for N > 2048, where it takes ~42 s);
      * sdr with r in {2, 4, 8, 16} and a 1.3 s budget;
      * sdr r = 8 with a 5.4 s budget (= 0.3 of the long run). The Burer-Monteiro value F(V) estimates the SDP
        bound.
E3  The full solver (start + baseline GD) in both runs:
      * spectral + GD with init_frac in {0.05, 0.1, 0.2, 0.3, 0.5};
      * spectral forced to LOBPCG in the long run (by default it uses the dense eigh on N = 2048);
      * sdr + GD with r in {4, 16}.
E4  Type A (N = 64): is the baselines' common point (e.g. -3.650 on A_1) the global minimum?
      * Run the monotone power iteration from many starts at once (batched: X <- phase((lam I - A) X)) until it
        stalls. Starts: 8 spectral, 500 SDR roundings, 500 random.
      * Count the distinct local minima found and record the best.
      * Compare with the SDP value from a full-rank Burer-Monteiro solve (r = 16 >= sqrt(64)), which is a
        valid lower bound when it reaches the SDP optimum.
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
from core import phase  # noqa: E402
from improved_baseline.init_sdr import gaussian_rounding, sdr_start, solve_burer_monteiro  # noqa: E402
from improved_baseline.init_spectral import bottom_eigvecs, spectral_start  # noqa: E402
from improved_baseline.solvers import run_init_local  # noqa: E402
from improved_baseline.utils import column_objectives, random_complex  # noqa: E402

RUNS = {"short": 5.0, "long": 20.0}


def load(name):
    t = time.perf_counter()
    p = problem.load(os.path.join(PKG, "public", name))
    print(f"--- {name}: N={p.N} K={p.K} J={p.J} (load {time.perf_counter() - t:.0f} s)", flush=True)
    return p


def final_value(p, x):
    """The grader's value: objective of the projected point."""
    return float(problem.objective(problem.project(x, p), p))


def e1(p):
    """Start quality and cost."""
    out = {"f_chirp": p.objective(p.x0)}
    rng = np.random.default_rng(0)
    for b in (0.4, 1.3):
        x, info = spectral_start(p, b, rng, method="lobpcg")
        out[f"spectral_lobpcg_{b}s"] = {k: info[k] for k in ("f_start", "t_init", "eig_method", "chosen", "ritz")}
        out[f"spectral_lobpcg_{b}s"]["f_v1"] = info["f_cands"]["v1"]
    if p.N <= 2048:
        x, info = spectral_start(p, 1e9, rng, method="dense")
        out["spectral_dense"] = {k: info[k] for k in ("f_start", "t_init", "chosen", "ritz")}
        out["spectral_dense"]["f_v1"] = info["f_cands"]["v1"]
    for r in (2, 4, 8, 16):
        x, info = sdr_start(p, 1.3, np.random.default_rng(0), r=r)
        out[f"sdr_r{r}_1.3s"] = {k: info[k] for k in ("f_start", "t_init", "bm_value", "bm_iters", "f_round_mean",
                                                      "f_svd1", "chosen")}
    x, info = sdr_start(p, 5.4, np.random.default_rng(0), r=8)
    out["sdr_r8_5.4s"] = {k: info[k] for k in ("f_start", "t_init", "bm_value", "bm_iters", "f_round_mean",
                                               "f_svd1", "chosen")}
    for k, v in out.items():
        if isinstance(v, dict):
            extra = f"  bm={v['bm_value']:.5f} ({v['bm_iters']} it)" if "bm_value" in v else ""
            print(f"  {k:22s} f_start={v['f_start']:.5f}  t={v['t_init']:.2f}s  chosen={v['chosen']}{extra}", flush=True)
        else:
            print(f"  {k:22s} {v:.5f}", flush=True)
    return out


def e3(p):
    """Sensitivity of the full solver (start + GD) to init_frac, the eigensolver, and the SDR rank."""
    out = {}
    configs = [(f"spec_gd_frac{fr}", dict(init="spectral", local="gd", init_frac=fr))
               for fr in (0.05, 0.1, 0.2, 0.3, 0.5)]
    configs += [("spec_gd_lobpcg_frac0.1", dict(init="spectral", local="gd", init_frac=0.1,
                                                init_kw={"method": "lobpcg"})),
                ("spec_gd_lobpcg_frac0.3", dict(init="spectral", local="gd", init_frac=0.3,
                                                init_kw={"method": "lobpcg"})),
                ("sdr_gd_r4", dict(init="sdr", local="gd", init_kw={"r": 4})),
                ("sdr_gd_r16", dict(init="sdr", local="gd", init_kw={"r": 16}))]
    for run, T in RUNS.items():
        for label, kw in configs:
            t0 = time.perf_counter()
            best = run_init_local(p, T, **kw)
            el = time.perf_counter() - t0
            v = final_value(p, best.x)
            info = best.info
            out.setdefault(run, {})[label] = {"f": v, "time": el, "f_start": info.get("f_start"),
                                              "t_init": info.get("t_init"), "eig": info.get("eig_method")}
            print(f"  {run:5s} {label:24s} f={v:.6f}  t={el:5.2f}s  start f={info.get('f_start', float('nan')):.4f} "
                  f"in {info.get('t_init', 0):.2f}s {info.get('eig_method', '')}", flush=True)
    return out


def batched_power(A, X, lam, iters=20000, tol=1e-13):
    """Monotone power iteration on all columns of X at once; stops when no column improves by > tol."""
    N = A.shape[0]
    f_old = column_objectives(A, X)
    for it in range(iters):
        X = phase(lam * X - A @ X)
        if it % 200 == 199:
            f = column_objectives(A, X)
            if np.max(f_old - f) < tol:
                break
            f_old = f
    return X, column_objectives(A, X), it + 1


def e4(p):
    """Type A: distinct local minima from many starts, and the SDP value."""
    A, N = p.A, p.N
    rng = np.random.default_rng(0)
    lam = float(np.linalg.eigvalsh(A)[-1])
    w, V, _ = bottom_eigvecs(A, 8, 1.0, rng, method="dense")
    Vbm, Fbm, it_bm = solve_burer_monteiro(A, 16, 10.0, rng)
    starts = {"spectral": phase(V),
              "sdr_round": phase(Vbm @ random_complex(rng, (16, 500))),
              "random": np.exp(2j * np.pi * rng.random((N, 500))),
              "chirp": p.x0[:, None].astype(complex)}
    if p.J:
        starts["wanted"] = phase(p.S)
    out = {"lambda_min": float(w[0]), "sdp_value_bm_r16": Fbm, "bm_iters": it_bm, "by_start": {}}
    allf = []
    for lab, X in starts.items():
        t = time.perf_counter()
        Xf, f, iters = batched_power(A, X, lam)
        allf.append(f)
        uniq = np.unique(np.round(f, 6))
        out["by_start"][lab] = {"n": int(X.shape[1]), "best": float(f.min()), "median": float(np.median(f)),
                                "frac_at_best": float(np.mean(f <= f.min() + 1e-6)), "n_distinct": int(len(uniq)),
                                "iters": iters}
        print(f"  {lab:10s} n={X.shape[1]:4d} best={f.min():.6f} median={np.median(f):.6f} "
              f"at best={np.mean(f <= f.min() + 1e-6):.0%} distinct={len(uniq)} ({iters} it, "
              f"{time.perf_counter() - t:.1f}s)", flush=True)
    allf = np.concatenate(allf)
    vals, counts = np.unique(np.round(allf, 6), return_counts=True)
    out["local_minima"] = [[float(v), int(c)] for v, c in zip(vals[:15], counts[:15])]
    out["best"] = float(allf.min())
    print(f"  lambda_min={w[0]:.6f}  SDP (BM r=16, {it_bm} it) ~ {Fbm:.6f}  best found={allf.min():.6f}", flush=True)
    print(f"  lowest local minima (value, count): {out['local_minima'][:8]}", flush=True)
    return out


def main():
    exp = sys.argv[1]
    names = sys.argv[2:] or {"e1": [f"{t}_{i}.npz" for t in "ABCD" for i in (1, 2, 3)],
                             "e3": ["B_1.npz", "C_1.npz", "D_1.npz"],
                             "e4": ["A_1.npz", "A_2.npz", "A_3.npz"]}[exp]
    fn = {"e1": e1, "e3": e3, "e4": e4}[exp]
    path = os.path.join(CODE, "results", f"stage1_{exp}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name in names:
        p = load(name)
        res[name] = fn(p)
        json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
