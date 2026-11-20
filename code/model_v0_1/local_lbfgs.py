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


def run_lbfgs(param, max_time, x_init=None, clock=None, A64=None, memory=10, max_restarts=20):
    """L-BFGS on theta from x_init (default param.x0) until the clock runs out.

    Parameters
    ----------
    A64 : complex64 copy of A, if available. memory : number of correction pairs (scipy's maxcor).
    max_restarts : how many times to restart if scipy stops before the time is up.

    Returns
    -------
    core.Best with `.info`: function evaluations, restarts, and the last scipy message.
    """
    clock = clock or Clock(max_time)
    N = param.N
    A = as_c64(param.A) if A64 is None else A64
    best = Best(clock, N)
    x0 = np.array(param.x0 if x_init is None else x_init, dtype=np.complex64)
    state = {"evals": 0}

    def fun(theta):
        if clock.left() <= 0:
            raise _OutOfTime
        x = np.exp(1j * theta).astype(np.complex64)
        Ax = A @ x
        f = fval(x, Ax, N)
        best.offer(x, f)
        state["evals"] += 1
        return f, grad_theta(x, Ax, N).astype(np.float64)

    theta = np.angle(x0).astype(np.float64)
    restarts, msg = 0, ""
    while clock.left() > 0 and restarts <= max_restarts:
        try:
            res = minimize(fun, theta, jac=True, method="L-BFGS-B",
                           options={"maxcor": memory, "maxiter": 10 ** 9, "maxfun": 10 ** 9,
                                    "gtol": 0.0, "ftol": 0.0})
            msg = str(res.message)
        except _OutOfTime:
            msg = "out of time"
            break
        restarts += 1                                    # scipy gave up with time left: restart from the best
        theta = np.angle(best.x).astype(np.float64)
    best.info = {"local": "lbfgs", "evals": state["evals"], "restarts": restarts, "message": msg,
                 "memory": memory}
    return best
