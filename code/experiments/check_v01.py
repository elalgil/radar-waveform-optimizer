"""V3: correctness checks for model v0.1 (before any performance experiment). From code/:

    python experiments/check_v01.py [instances...]          (default A_1 B_1 C_1)

What is checked, per instance:
  1. Coordinate descent (local_cd):
     * f is non-increasing from sweep to sweep (tolerance 1e-6 relative, for float32 rounding);
     * at the end, x is a coordinate-wise fixed point: x_n = -r_n/|r_n| for all n (max residual reported);
     * on A, it reaches the certified global optimum of D6/E4.
  2. Gershgorin MM (local_mm):
     * D - A is PSD (dense eigvalsh; skipped for N > 2048);
     * f is non-increasing;
     * the ratio of the Gershgorin diagonal to lambda_max is reported.
  3. L-BFGS (local_lbfgs): f(best) <= f(start), and the run returns within its budget (overshoot reported).
  4. Starts (inits): f and time of the chirp, the quiet tones, the quiet paths and the spectral start.
  5. Every pipeline configuration, in the short run: time <= 4.5 s and the final value. These are single runs
     on a possibly busy machine, for safety only, not a ranking.
Output: results/check_v01.json and the printed log (redirect it to results/check_v01.log).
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
from baselines import lam_max_upper  # noqa: E402
from core import Clock  # noqa: E402
from model_v0_1.inits import portfolio  # noqa: E402
from model_v0_1.local_cd import run_cd  # noqa: E402
from model_v0_1.local_lbfgs import run_lbfgs  # noqa: E402
from model_v0_1.local_mm import gershgorin_diag, run_gmm  # noqa: E402
from model_v0_1.pipeline import CONFIGS, run_config  # noqa: E402
from model_v0_1.utils import as_c64  # noqa: E402

A_OPT = {"A_1.npz": -3.650097928, "A_2.npz": -3.971315535, "A_3.npz": -3.864359296}   # E4 / D6, certified


def monotone(trace):
    """Largest relative increase between consecutive values (0 if non-increasing)."""
    t = np.asarray(trace)
    if len(t) < 2:
        return 0.0
    inc = np.diff(t) / np.maximum(np.abs(t[:-1]), 1e-12)
    return float(max(0.0, inc.max()))


def final(p, x):
    return float(problem.objective(problem.project(x, p), p))


def main():
    names = sys.argv[1:] or ["A_1.npz", "B_1.npz", "C_1.npz"]
    path = os.path.join(CODE, "results", "check_v01.json")
    res = {}
    for name in names:
        t = time.perf_counter()
        p = problem.load(os.path.join(PKG, "public", name))
        print(f"--- {name}: N={p.N} (load {time.perf_counter() - t:.0f} s)", flush=True)
        A64 = as_c64(p.A)
        out = {}

        # 1. coordinate descent
        b = run_cd(p, 2.0, A64=A64)
        x = b.x.astype(np.complex64)
        Ax = A64 @ x
        r = Ax - np.real(np.diag(A64)) * x
        fp = float(np.max(np.abs(x + r / np.abs(r))))
        out["cd"] = {"f": final(p, b.x), "sweeps": b.info["sweeps"], "max_increase": monotone(b.info["f_trace"]),
                     "fixed_point_residual": fp, "t_sweep": b.info["t_last_sweep"]}
        if name in A_OPT:
            out["cd"]["gap_to_certified_opt"] = out["cd"]["f"] - A_OPT[name]
        print(f"  CD 2 s: f={out['cd']['f']:.6f} sweeps={b.info['sweeps']} sweep={b.info['t_last_sweep'] * 1e3:.0f} ms "
              f"max rel. increase={out['cd']['max_increase']:.1e} fixed-point residual={fp:.1e}"
              + (f" gap to optimum={out['cd']['gap_to_certified_opt']:.1e}" if name in A_OPT else ""), flush=True)

        # 2. Gershgorin MM
        D = gershgorin_diag(A64)
        lam = lam_max_upper(A64)
        g = {"D_over_lam_min": float(D.min() / lam), "D_over_lam_median": float(np.median(D) / lam)}
        if p.N <= 2048:
            g["lambda_min_D_minus_A"] = float(np.linalg.eigvalsh(np.diag(D) - p.A)[0])
        b = run_gmm(p, 2.0, A64=A64)
        g.update({"f": final(p, b.x), "iters": b.info["iters"], "max_increase": monotone(b.info["f_trace"])})
        out["gmm"] = g
        print(f"  GMM 2 s: f={g['f']:.6f} iters={g['iters']} max rel. increase={g['max_increase']:.1e} "
              f"D/lambda_max median={g['D_over_lam_median']:.1f} (min {g['D_over_lam_min']:.1f})"
              + (f" lambda_min(D-A)={g['lambda_min_D_minus_A']:.2e}" if "lambda_min_D_minus_A" in g else ""),
              flush=True)

        # 3. L-BFGS
        t0 = time.perf_counter()
        b = run_lbfgs(p, 2.0, A64=A64)
        el = time.perf_counter() - t0
        out["lbfgs"] = {"f": final(p, b.x), "f_x0": p.objective(p.x0), "elapsed": el, "budget": 0.9 * 2.0,
                        "evals": b.info["evals"], "restarts": b.info["restarts"], "message": b.info["message"]}
        print(f"  L-BFGS 2 s: f={out['lbfgs']['f']:.6f} (x0 {out['lbfgs']['f_x0']:.4f}) evals={b.info['evals']} "
              f"restarts={b.info['restarts']} returned at {el:.2f}s (budget 1.80 s) [{b.info['message']}]", flush=True)

        # 4. starts
        cands, pinfo = portfolio(p, 1.5, np.random.default_rng(0), A64=A64)
        out["starts"] = {"f": pinfo["f"], "times": pinfo["times"], "t_portfolio": pinfo["t_portfolio"]}
        print("  starts: " + ", ".join(f"{lab}={fv:.4f}" for fv, lab, _ in cands), flush=True)
        print("  start times: " + ", ".join(f"{k}={v:.2f}s" for k, v in pinfo["times"].items())
              + f", portfolio total {pinfo['t_portfolio']:.2f}s", flush=True)

        # 5. every configuration, short run
        out["configs"] = {}
        for cfg in CONFIGS:
            t0 = time.perf_counter()
            b = run_config(p, 5.0, cfg)
            el = time.perf_counter() - t0
            out["configs"][cfg] = {"f": final(p, b.x), "time": el, "start": b.info.get("start"),
                                   "error": b.info.get("error")}
            print(f"  {cfg:13s} short: f={out['configs'][cfg]['f']:.6f} t={el:.2f}s "
                  f"start={b.info.get('start', {}).get('label')}" + ("  ERROR" if b.info.get("error") else ""),
                  flush=True)
            if b.info.get("error"):
                print(b.info["error"], flush=True)
        res[name] = out
        json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
