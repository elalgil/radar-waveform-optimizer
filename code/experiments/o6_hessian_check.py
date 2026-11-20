"""O6 diagnosis: why does L-BFGS stop early in the long run on N = 2048?  (investigation only, no solver changes)

For each instance and seed:
  1. reproduce v01_lbfgs_spec on a 20 s run: spectral portfolio with init_frac 0.35, then L-BFGS (complex64),
     instrumented: every scipy.minimize call logs message, nit, nfev, f before/after, time;
  2. at the stall point: float32 vs float64 f and gradient, Hessian extreme eigenvalues (complex128, offline);
  3. continuation from the stall point, 8 s each: L-BFGS complex128, CD complex128, L-BFGS complex64 (control).
E9b in work_process.md; full write-up in docs/O6_LBFGS_STALL_DIAGNOSIS.md.
Usage, from code/: python experiments/o6_hessian_check.py . results/o6_hessian_check.json B_1.npz:0 C_1.npz:0 B_1.npz:1 C_1.npz:1
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.sparse.linalg import LinearOperator, eigsh  # noqa: E402

CODE = os.path.abspath(sys.argv[1])
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402
from core import Clock, grad_theta  # noqa: E402
from model_v0_1.inits import portfolio  # noqa: E402
from model_v0_1.local_cd import run_cd  # noqa: E402
from model_v0_1.utils import as_c64  # noqa: E402


class OutOfTime(Exception):
    pass


def lbfgs_logged(A, N, x_init, deadline_left, dtype, max_restarts=20, memory=10):
    """Same loop as model_v0_1.local_lbfgs.run_lbfgs, with a log per scipy call. dtype: complex64 or complex128."""
    t0 = time.perf_counter()
    st = {"evals": 0, "best_f": np.inf, "best_x": None, "trace": []}

    def fun(theta):
        if time.perf_counter() - t0 > deadline_left:
            raise OutOfTime
        x = np.exp(1j * theta).astype(dtype)
        Ax = A @ x
        f = float(np.real(np.vdot(x, Ax))) / N
        st["evals"] += 1
        if f < st["best_f"]:
            st["best_f"], st["best_x"] = f, x.astype(complex)
        st["trace"].append((time.perf_counter() - t0, f))
        return f, grad_theta(x, Ax, N).astype(np.float64)

    theta = np.angle(x_init).astype(np.float64)
    calls, restarts = [], 0
    while time.perf_counter() - t0 < deadline_left and restarts <= max_restarts:
        e0, f0, tc = st["evals"], st["best_f"], time.perf_counter() - t0
        try:
            res = minimize(fun, theta, jac=True, method="L-BFGS-B",
                           options={"maxcor": memory, "maxiter": 10 ** 9, "maxfun": 10 ** 9, "gtol": 0.0, "ftol": 0.0})
            msg, nit = str(res.message), int(res.nit)
        except OutOfTime:
            msg, nit = "out of time", -1
        calls.append({"msg": msg, "nit": nit, "nfev": st["evals"] - e0, "f_before": f0, "f_after": st["best_f"],
                      "t_start": tc, "t_end": time.perf_counter() - t0})
        if msg == "out of time":
            break
        restarts += 1
        theta = np.angle(st["best_x"]).astype(np.float64)
    return st, calls, time.perf_counter() - t0


def exact(A128, x, N):
    x = np.asarray(x, dtype=complex)
    Ax = A128 @ x
    return float(np.real(np.vdot(x, Ax))) / N, grad_theta(x, Ax, N), Ax


def hessian_extremes(A128, x, N):
    """Hessian of f(theta) (real N x N): H v = (2/N) [Re(conj(x) * A (x * v)) - Re(conj(x) * A x) * v].
    It has an exact zero mode (global phase, v = 1); we deflate it by working orthogonal to 1."""
    x = np.asarray(x, dtype=complex)
    dg = np.real(np.conj(x) * (A128 @ x))
    one = np.ones(N) / np.sqrt(N)

    def mv(v):
        v = np.real(np.ravel(v))
        v = v - one * (one @ v)
        w = (2.0 / N) * (np.real(np.conj(x) * (A128 @ (x * v))) - dg * v)
        return w - one * (one @ w)

    H = LinearOperator((N, N), matvec=mv, dtype=float)
    out = {}
    t = time.perf_counter()
    lam_max = float(eigsh(H, k=1, which="LA", tol=1e-4, return_eigenvectors=False)[0])
    out["lam_max"] = lam_max
    # smallest via the shifted operator lam_max I - H (largest of that), far better conditioned for Lanczos
    S = LinearOperator((N, N), matvec=lambda v: lam_max * (np.ravel(v) - one * (one @ np.ravel(v))) - mv(v), dtype=float)
    try:
        vals = eigsh(S, k=3, which="LA", tol=1e-6, maxiter=20000, return_eigenvectors=False)
        out["lam_min_3"] = sorted(float(lam_max - v) for v in vals)
    except Exception as e:      # ArpackNoConvergence: keep partial
        ev = getattr(e, "eigenvalues", None)
        out["lam_min_3"] = sorted(float(lam_max - v) for v in ev) if ev is not None and len(ev) else None
        out["lam_min_err"] = type(e).__name__
    out["t"] = time.perf_counter() - t
    return out


def one(p, name, seed, cont_time=8.0):
    N = p.N
    A128 = p.A
    rec = {"inst": name, "seed": seed, "N": N}
    clock = Clock(20.0)
    A64 = as_c64(p.A)
    rng = np.random.default_rng(seed)
    cands, pinfo = portfolio(p, 0.35 * clock.left(), rng, inits=("spectral",), A64=A64)
    f0, lab0, x0 = cands[0]
    rec["start"] = {"label": lab0, "f32": f0, "t_end": clock.elapsed()}
    st, calls, el = lbfgs_logged(A64, N, x0, clock.left(), np.complex64)
    rec["lbfgs"] = {"calls": calls, "evals": st["evals"], "t_lbfgs": el, "t_return": clock.elapsed(),
                    "f32_best": st["best_f"]}
    xb = st["best_x"]
    # milestones of the c64 trace: f after k evals, and how much the last evaluations improved
    tr = st["trace"]
    fb = np.minimum.accumulate([f for _, f in tr])
    rec["lbfgs"]["f_at_frac"] = {str(q): float(fb[int(q * (len(fb) - 1))]) for q in (0.25, 0.5, 0.75, 0.9, 1.0)}
    # 2. precision at the stall point
    f64, g64, _ = exact(A128, xb, N)
    x32 = xb.astype(np.complex64)
    Ax32 = A64 @ x32
    f32 = float(np.real(np.vdot(x32, Ax32))) / N
    g32 = grad_theta(x32, Ax32, N).astype(float)
    # float32 noise floor of f: f32 at 20 tiny perturbations (1e-6 rad) vs their exact f64
    noise = []
    r = np.random.default_rng(0)
    for _ in range(20):
        xp = xb * np.exp(1j * 1e-6 * r.standard_normal(N))
        a = float(np.real(np.vdot(xp.astype(np.complex64), A64 @ xp.astype(np.complex64)))) / N
        b = exact(A128, xp, N)[0]
        noise.append(a - b)
    rec["stall"] = {"f64": f64, "f32": f32, "f32_minus_f64": f32 - f64, "f32_noise_std": float(np.std(noise)),
                    "f32_noise_maxabs": float(np.max(np.abs(noise))),
                    "gnorm64": float(np.linalg.norm(g64)), "gnorm32": float(np.linalg.norm(g32)),
                    "g_rel_err": float(np.linalg.norm(g32 - g64) / np.linalg.norm(g64)),
                    "gnorm_start64": float(np.linalg.norm(exact(A128, x0, N)[1]))}
    # 3. continuation from the stall point, cont_time each
    cont = {}
    st2, c2, _ = lbfgs_logged(A128, N, xb, cont_time, np.complex128)
    cont["lbfgs_c128"] = {"f64": exact(A128, st2["best_x"], N)[0], "evals": st2["evals"],
                          "msgs": [c["msg"][:60] for c in c2][:6], "n_calls": len(c2),
                          "f_at_1s": float(min([f for t, f in st2["trace"] if t <= 1.0] or [np.inf])),
                          "f_at_4s": float(min([f for t, f in st2["trace"] if t <= 4.0] or [np.inf]))}
    st3, c3, _ = lbfgs_logged(A64, N, xb, cont_time, np.complex64)
    cont["lbfgs_c64_control"] = {"f64": exact(A128, st3["best_x"], N)[0], "evals": st3["evals"],
                                 "msgs": [c["msg"][:60] for c in c3][:3], "n_calls": len(c3)}
    bcd = run_cd(p, cont_time / 0.9, x_init=xb, A64=A128, seed=seed)
    cont["cd_c128"] = {"f64": exact(A128, bcd.x, N)[0], "sweeps": bcd.info["sweeps"],
                       "trace": [float(v) for v in bcd.info["f_trace"][:12]]}
    rec["cont"] = cont
    # 4. Hessian at the stall point (offline)
    rec["hess"] = hessian_extremes(A128, xb, N)
    return rec


def main():
    out = sys.argv[2]
    res = json.load(open(out)) if os.path.exists(out) else []
    loaded = {}
    for spec in sys.argv[3:]:
        name, _, seed = spec.partition(":")
        if name not in loaded:
            t = time.perf_counter()
            loaded[name] = problem.load(os.path.join(PKG, "public", name))
            print(f"--- {name} loaded in {time.perf_counter() - t:.0f}s", flush=True)
        rec = one(loaded[name], name, int(seed or 0))
        res.append(rec)
        json.dump(res, open(out, "w"), indent=1)
        L, S = rec["lbfgs"], rec["stall"]
        print(f"{name} seed{rec['seed']}: start end {rec['start']['t_end']:.1f}s f={rec['start']['f32']:.5f}; "
              f"L-BFGS returned at {L['t_return']:.1f}s, {len(L['calls'])} scipy calls, {L['evals']} evals", flush=True)
        for c in L["calls"][:4] + (["..."] if len(L["calls"]) > 5 else []) + L["calls"][-1:]:
            if c == "...":
                print("     ...")
                continue
            print(f"     [{c['t_start']:5.2f}-{c['t_end']:5.2f}s] nit={c['nit']:5d} nfev={c['nfev']:5d} "
                  f"f {c['f_before']:.7f} -> {c['f_after']:.7f}  {c['msg']}", flush=True)
        print(f"   stall: f64={S['f64']:.7f} f32-f64={S['f32_minus_f64']:+.1e} noise std={S['f32_noise_std']:.1e} "
              f"|g|64={S['gnorm64']:.2e} (start {S['gnorm_start64']:.2e}) g32 rel err={S['g_rel_err']:.1e}")
        for k, v in rec["cont"].items():
            print(f"   cont {k}: f64={v['f64']:.7f}  {({kk: vv for kk, vv in v.items() if kk != 'f64'})}")
        print(f"   hessian: {rec['hess']}", flush=True)


if __name__ == "__main__":
    main()
