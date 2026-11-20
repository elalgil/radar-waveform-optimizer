"""O6 diagnosis: why does L-BFGS stop early in the long run on N = 2048, and is the stall a real local minimum?

Question (work_process.md O6): on B_1/C_1 the default solver (spectral start + L-BFGS, D15) returns at 8.7-12.1 s of
an 18 s budget. The suspected cause is float32: near the end the decrease per step falls below single-precision
resolution, scipy's line search fails, and every restart fails the same way. If so, is the stall point already a
local minimum (then the idle time must go to *exploration*), or would double precision keep descending (then the fix
is a complex128 continuation)?

What it does, per instance and seed:
  1. Runs the default pipeline (`v01_lbfgs_spec`, max_time 20) with scipy's `minimize` wrapped, so that every
     L-BFGS call (the first run and each restart) is logged: message, iterations, evaluations, f, time.
  2. At the returned point x*: the float64 objective, the float64 gradient norm ||g|| and max |g_n| (the phase
     gradient; zero at a stationary point), the gradient at the start for scale, and the float32 rounding noise of f
     (|f32 - f64|), the resolution below which the float32 line search cannot see a decrease.
  3. Continues from x* for `--cont` seconds in two ways, on a fresh clock: L-BFGS in complex128 (A in double), and,
     as a control, L-BFGS in complex64 (the same as the default). Records the float64 f gained and why each stopped.

Reading the result: if the complex128 continuation gains much less than the grader's tie tolerance (1e-4 relative),
the stall is a local minimum for all practical purposes, and a precision fix is useless for the score.

    python experiments/o6_diagnose.py                      # B_1, C_1, seed 0, 5 s continuations
    python experiments/o6_diagnose.py --only B_1.npz --seeds 0 1 --cont 8

Writes results/o6_diagnose.{json,log} (the log is the printed output; pipe it with tee).
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402
import model_v0_1.local_lbfgs as LL  # noqa: E402
from core import Clock, grad_theta  # noqa: E402
from model_v0_1.pipeline import run_config  # noqa: E402

CALLS = []                                   # one entry per scipy L-BFGS call, filled by the wrapper below
_scipy_minimize = LL.minimize


def _logged_minimize(*args, **kw):
    """scipy.optimize.minimize, logging every call. An _OutOfTime abort is logged as such and re-raised."""
    t = time.perf_counter()
    try:
        res = _scipy_minimize(*args, **kw)
    except LL._OutOfTime:
        CALLS.append({"message": "out of time", "t_start": t, "t_end": time.perf_counter()})
        raise
    CALLS.append({"message": str(res.message), "nit": int(res.nit), "nfev": int(res.nfev), "f": float(res.fun),
                  "t_start": t, "t_end": time.perf_counter()})
    return res


LL.minimize = _logged_minimize


def f64_stats(A, x, N):
    """float64 objective and phase-gradient size at x, plus the float32 rounding noise of f there."""
    x = np.asarray(x, dtype=np.complex128)
    Ax = A @ x
    f = float(np.real(np.vdot(x, Ax))) / N
    g = grad_theta(x, Ax, N)
    x32 = x.astype(np.complex64)
    f32 = float(np.real(np.vdot(x32, A.astype(np.complex64) @ x32))) / N
    return {"f64": f, "gnorm": float(np.linalg.norm(g)), "gmax": float(np.max(np.abs(g))),
            "f32_noise": abs(f32 - f)}


def continue_lbfgs32(param, x, seconds):
    """The control: the default complex64 L-BFGS (local_lbfgs.run_lbfgs) from x, on a fresh clock of `seconds`."""
    clock = Clock(seconds, frac=1.0)
    n0 = len(CALLS)
    best = LL.run_lbfgs(param, None, x_init=x, clock=clock)
    return best, CALLS[n0:], clock.elapsed()


def run_lbfgs_double(param, x, seconds):
    """Complex128 L-BFGS from x. A copy of local_lbfgs.run_lbfgs's loop, with every array in double precision
    (run_lbfgs itself casts x to complex64, so it cannot be reused for this)."""
    from scipy.optimize import minimize
    clock = Clock(seconds, frac=1.0)
    A, N = param.A, param.N
    st = {"best_f": np.inf, "best_x": np.asarray(x, dtype=np.complex128), "evals": 0}

    class Out(Exception):
        pass

    def fun(theta):
        if clock.left() <= 0:
            raise Out
        xx = np.exp(1j * theta)
        Ax = A @ xx
        f = float(np.real(np.vdot(xx, Ax))) / N
        if f < st["best_f"]:
            st["best_f"], st["best_x"] = f, xx
        st["evals"] += 1
        return f, grad_theta(xx, Ax, N)

    theta = np.angle(st["best_x"])
    calls = []
    while clock.left() > 0 and len(calls) <= 20:
        t = time.perf_counter()
        try:
            res = minimize(fun, theta, jac=True, method="L-BFGS-B",
                           options={"maxcor": 10, "maxiter": 10 ** 9, "maxfun": 10 ** 9, "gtol": 0.0, "ftol": 0.0})
        except Out:
            calls.append({"message": "out of time", "t_start": t, "t_end": time.perf_counter()})
            break
        calls.append({"message": str(res.message), "nit": int(res.nit), "nfev": int(res.nfev), "f": float(res.fun),
                      "t_start": t, "t_end": time.perf_counter()})
        theta = np.angle(st["best_x"])
    return st["best_x"], calls, clock.elapsed(), st["evals"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["B_1.npz", "C_1.npz"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--cont", type=float, default=5.0, help="seconds for each continuation")
    ap.add_argument("--out", default=os.path.join(CODE, "results", "o6_diagnose.json"))
    a = ap.parse_args()
    out = {}
    for name in a.only:
        t = time.perf_counter()
        param = problem.load(os.path.join(PKG, "public", name))
        print(f"== {name}  N={param.N}  (load {time.perf_counter() - t:.1f} s)", flush=True)
        for seed in a.seeds:
            CALLS.clear()
            np.random.seed(seed)
            t0 = time.perf_counter()
            best = run_config(param, 20.0, "v01_lbfgs_spec", seed=seed)
            el = time.perf_counter() - t0
            calls = [dict(c, t_start=c["t_start"] - t0, t_end=c["t_end"] - t0) for c in CALLS]
            info = best.info.get("local", {})
            st_star = f64_stats(param.A, best.x, param.N)
            st_x0 = f64_stats(param.A, param.x0, param.N)
            print(f"  seed {seed}: returned at {el:.2f} s, f64 = {st_star['f64']:.8f}, "
                  f"L-BFGS evals {info.get('evals')}, restarts {info.get('restarts')}, last: {info.get('message')}",
                  flush=True)
            for k, c in enumerate(calls):
                print(f"    call {k}: {c['t_start']:6.2f}-{c['t_end']:6.2f} s  nit={c.get('nit', '-'):>5}  "
                      f"nfev={c.get('nfev', '-'):>5}  f={c.get('f', float('nan')):.8f}  {c['message']}", flush=True)
            print(f"    at x*: ||g|| = {st_star['gnorm']:.3e}  max|g_n| = {st_star['gmax']:.3e}  "
                  f"(at x0: ||g|| = {st_x0['gnorm']:.3e});  float32 noise of f = {st_star['f32_noise']:.2e} "
                  f"({st_star['f32_noise'] / st_star['f64']:.1e} relative)", flush=True)

            x128, c128, t128, ev128 = run_lbfgs_double(param, best.x, a.cont)
            s128 = f64_stats(param.A, x128, param.N)
            CALLS.clear()
            b32, c32, t32 = continue_lbfgs32(param, best.x, a.cont)
            s32 = f64_stats(param.A, b32.x, param.N)
            rows = {}
            for lab, s, cl, tt, ev in (("complex128", s128, c128, t128, ev128),
                                       ("complex64", s32, c32, t32, b32.info["evals"])):
                gain = (st_star["f64"] - s["f64"]) / st_star["f64"]
                rows[lab] = {"stats": s, "calls": cl, "time": tt, "evals": ev, "rel_gain": gain}
                print(f"    continue {lab:10s} {a.cont:g} s: f64 = {s['f64']:.8f}  gain = {gain:.2e} relative  "
                      f"||g|| = {s['gnorm']:.3e}  evals {ev}, used {tt:.2f} s, "
                      f"{len(cl)} call(s), last: {cl[-1]['message'] if cl else '-'}", flush=True)
            out.setdefault(name, {})[str(seed)] = {"returned": el, "lbfgs_info": info, "calls": calls,
                                                   "at_xstar": st_star, "at_x0": st_x0, "continue": rows}
            json.dump(out, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
