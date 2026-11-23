"""L-BFGS on the phases (research summary, section 6).

Same parametrization as the GD baseline: x = exp(i theta), theta in R^N (unconstrained), with

    f(theta) = x^H A x / N,   grad_theta f = (2/N) Im(conj(x) * (A x))     (core.grad_theta, checked in V1).

L-BFGS builds a low-rank estimate of the inverse Hessian from the last m (theta, gradient) pairs. Its steps
follow the curvature, instead of using one scalar step for all directions like GD with Armijo. That matters
here: the problem is badly conditioned (curvature from ~0.01 to ~10, D3), and GD's single step size is the bottleneck.
One function evaluation is one matvec (f and the gradient come from the same A x). The L-BFGS overhead is O(m N),
negligible next to the matvec.

Implementation notes
--------------------
* `scipy.optimize.minimize(method="L-BFGS-B")`, with no bounds, so it is plain L-BFGS. The line search is
  scipy's (Wolfe conditions).
* scipy has no time limit, so the objective function itself checks the clock and raises `_OutOfTime`. The best
  point is recorded on every evaluation, so nothing is lost when the exception aborts the optimizer. The
  summary suggests a callback for this. A check inside the objective is tighter, because the callback runs only
  once per iteration, after the line search.
* The matvecs are complex64 (D11), and theta, f and the gradient are passed to scipy in float64.
* Tolerances are set to zero (gtol, ftol), so scipy stops only on time, or when it can no longer make progress
  (line-search failure, which happens near float32 resolution). If it stops early with time left, it is
  restarted from the best point (the memory is reset).
* scipy is imported at module level: an import inside the timed window once cost 0.9 s (AGENTS.md).
"""
import numpy as np
from scipy.optimize import minimize

from core import Best, Clock, fval, grad_theta

from .utils import as_c64


class _OutOfTime(Exception):
    pass


# Number of L-BFGS correction pairs (scipy's maxcor) for every run that does not pass `memory` itself. All solver
# stages (regime.run_regime, after.starts/perturb, regime.sdr_multistart) call run_lbfgs without `memory`, so this
# one constant sets it for the whole solver. scipy's default is 10, and so far nothing was tuned (D14). Experiment
# E17 sweeps it by setting this constant; change it here only through a decision (AGENTS.md).
DEFAULT_MEMORY = 10


PRECOND_FLOOR = 1e-3   # diag preconditioner: d_n >= PRECOND_FLOOR * median(|d|) (the Hessian diagonal can be <= 0)


def diag_scale(A, x, N, kind="diag"):
    """Scale s for the variable change z = s * theta (E21b, queue item 6): s_n = sqrt(d_n / median d), where
    d_n = (2/N) (A_nn - Re(conj(x_n) (A x)_n)) is the exact theta-Hessian diagonal at x, floored at
    PRECOND_FLOOR * median |d| because it can be <= 0 away from a minimum.

    Why: on inputs with a few very strong sources (E21a: T6 dominant, T3 spot, lambda_max 583-702 vs 14 for B), the
    curvature differs by orders of magnitude between samples, and the strong sources sit on A's diagonal. L-BFGS on
    z sees a Hessian with diagonal ~ median d everywhere (a Jacobi preconditioner), so its first steps are not
    limited by the stiffest samples. One matvec; the diagonal of A is free.
    Two kinds: "diag" uses the exact theta-Hessian diagonal at x (above); "jacobi" uses only (2/N) A_nn, A's own
    diagonal: positive, independent of x, and exactly where strong sources concentrate (the x-dependent term of the
    exact diagonal is negative for about half the samples away from a minimum, so its floor dominates).
    """
    dA = np.real(np.diagonal(A)).astype(np.float64)
    if kind == "jacobi":
        d = (2.0 / N) * dA
    else:
        x = np.asarray(x)
        d = (2.0 / N) * (dA - np.real(np.conj(x) * (A @ x)).astype(np.float64))
    med = float(np.median(np.abs(d))) or 1.0
    d = np.maximum(d, PRECOND_FLOOR * med)
    return np.sqrt(d / float(np.median(d)))


def run_lbfgs(param, max_time, x_init=None, clock=None, A64=None, memory=None, max_restarts=20,
              double_on_stall=False, stop_on_stall=False, precond=None):
    """L-BFGS on theta from x_init (default param.x0) until the clock runs out.

    Parameters
    ----------
    A64 : complex64 copy of A, if available.
    memory : number of correction pairs (scipy's maxcor); None means DEFAULT_MEMORY, read at call time.
    max_restarts : how many times to restart if scipy stops before the time is up.
    double_on_stall : when the complex64 run stalls (scipy returns with time left), continue from the best point
        with every matvec in complex128 (param.A itself, no copy). Why (E9): the float32 stall is a resolution
        limit, not a local minimum. On B_1 a complex128 continuation still gained 0.2-1.1% in under 3 s, while
        complex64 restarts gained nothing. A complex128 matvec costs ~2x a complex64 one, so single precision is
        kept for the bulk of the descent.
    stop_on_stall : return as soon as the final precision stalls, instead of up to `max_restarts` restarts. The
        restarts of the default gained < 1e-6 relative in E9, so a caller with something better to do with the
        time (the pipeline's exploration) returns early. Defaults False/False keep the original behaviour (D15).
    precond : None (default, unchanged behaviour), "diag" or "jacobi": run L-BFGS on z = s * theta with
        s = diag_scale(kind=precond) at the
        start point of each run (recomputed at every restart and at the complex128 switch; one matvec each).
        Same objective and points; only the metric L-BFGS works in changes (E21b arm W7).

    Returns
    -------
    core.Best with `.info`: function evaluations, restarts, the last scipy message, and the time of each stall
    ("t_stall64", "t_stall128", on the solver's clock) when the options are used.
    """
    clock = clock or Clock(max_time)
    memory = DEFAULT_MEMORY if memory is None else memory
    N = param.N
    best = Best(clock, N)
    x0 = np.array(param.x0 if x_init is None else x_init, dtype=np.complex64)
    # The precision in use; fun() reads it, so switching precision needs no new closure.
    prec = {"A": as_c64(param.A) if A64 is None else A64, "dtype": np.complex64}
    state = {"evals": 0, "evals128": 0}
    sc = {"s": None}                      # diag preconditioner scale (None: plain L-BFGS on theta)

    def fun(z):
        if clock.left() <= 0:
            raise _OutOfTime
        theta = z if sc["s"] is None else z / sc["s"]
        x = np.exp(1j * theta).astype(prec["dtype"])
        Ax = prec["A"] @ x
        f = fval(x, Ax, N)
        best.offer(x, f)
        state["evals"] += 1
        if prec["dtype"] is np.complex128:
            state["evals128"] += 1
        g = grad_theta(x, Ax, N).astype(np.float64)
        return f, (g if sc["s"] is None else g / sc["s"])          # chain rule: d f / d z = (d f / d theta) / s

    def start(theta):
        """The variable of the next scipy run: theta itself, or z = s * theta with s at this point."""
        if precond not in ("diag", "jacobi"):
            return theta
        sc["s"] = diag_scale(prec["A"], np.exp(1j * theta).astype(prec["dtype"]), N, kind=precond)
        return sc["s"] * theta

    theta = np.angle(x0).astype(np.float64)
    restarts, msg, info = 0, "", {}
    while clock.left() > 0 and restarts <= max_restarts:
        try:
            res = minimize(fun, start(theta), jac=True, method="L-BFGS-B",
                           options={"maxcor": memory, "maxiter": 10 ** 9, "maxfun": 10 ** 9,
                                    "gtol": 0.0, "ftol": 0.0})
            msg = str(res.message)
        except _OutOfTime:
            msg = "out of time"
            break
        # scipy returned with time left: it cannot make progress at the current precision.
        if double_on_stall and prec["dtype"] is np.complex64:
            info["t_stall64"] = clock.elapsed()
            prec["A"], prec["dtype"] = param.A, np.complex128
            # O7: best.f is a complex64 value (relative error up to ~2e-6). From here on best.offer compares exact
            # complex128 values, so make the incumbent exact too; otherwise a real complex128 gain smaller than
            # the complex64 error would be rejected. One complex128 matvec, and there is time left (we stalled).
            best.f = float(np.real(np.vdot(best.x, param.A @ best.x))) / N
        elif stop_on_stall:
            info["t_stall" + ("128" if prec["dtype"] is np.complex128 else "64")] = clock.elapsed()
            break
        else:
            restarts += 1                                # restart from the best (memory reset)
        theta = np.angle(best.x).astype(np.float64)
    best.info = dict(info, local="lbfgs", evals=state["evals"], evals128=state["evals128"], restarts=restarts,
                     message=msg, memory=memory, precond=precond)
    return best
