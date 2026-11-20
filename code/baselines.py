"""The two baselines from the handout, implemented as faithfully (and simply) as possible.

1. gd_phases:  gradient descent on the phases theta (x = e^{i theta}) with Armijo backtracking.
2. power_mm:   x <- phase((lam I - A) x) with lam = lambda_max(A) from eigsh.  This is a
               majorization-minimization step: lam I - A is PSD, so the objective never increases.

Both start from param.x0 (the linear chirp), check the clock every iteration and return the best feasible x by
0.9 * max_time.  `run_*` return the Best tracker (with the history for plots).

Precision: both iterate in complex64 (single precision).  A matvec on a complex64 copy of A moves half the bytes and
is ~2x faster (the loop is memory-bound).  The copy A.astype(complex64) is made inside the timed call.  The objective
values they track are single-precision estimates; the grader re-evaluates the returned x in double precision.
"""
import numpy as np
from scipy.sparse.linalg import eigsh

from core import Best, Clock, fval, grad_theta


def run_gd(param, max_time, x_init=None, clock=None, c1=1e-4, shrink=0.5, grow=2.0):
    clock = clock or Clock(max_time)
    N = param.N
    A = param.A.astype(np.complex64)             # timed: part of the method
    best = Best(clock, N)
    x = np.array(param.x0 if x_init is None else x_init, dtype=np.complex64)
    theta = np.angle(x).astype(np.float64)       # phases kept in double, x in single
    Ax = A @ x
    f = fval(x, Ax, N)
    best.offer(x, f)
    t = None                                     # step size, carried over between iterations
    while clock.left() > 0:
        g = grad_theta(x, Ax, N)
        gg = float(g @ g)
        if gg < 1e-30:
            break                                # stationary point
        if t is None:
            t = 1.0 / np.sqrt(gg)                # first step: move phases by about 1 radian in total
        else:
            t *= grow                            # try a larger step first, then backtrack
        while clock.left() > 0:
            th_new = theta - t * g
            x_new = np.exp(1j * th_new).astype(np.complex64)
            Ax_new = A @ x_new
            f_new = fval(x_new, Ax_new, N)
            if f_new <= f - c1 * t * gg:         # Armijo condition
                break
            t *= shrink
            if t < 1e-20:
                break
        else:
            break
        if f_new > f:                            # backtracking failed
            break
        theta, x, Ax, f = th_new, x_new, Ax_new, f_new
        best.offer(x, f)
    return best


def lam_max_upper(A, tol=1e-3, inflate=1.01):
    """Cheap upper estimate of lambda_max(A): loose Lanczos (tol=1e-3), then inflate by 1%.
    Lanczos (Ritz values) approaches lambda_max from below, so the raw estimate may be slightly too small; the MM step
    only needs lam >= lambda_max for lam I - A to be PSD (monotone descent), and a slightly larger lam costs almost
    nothing in speed.  With the default tol (machine precision) eigsh took 0.8-1.4 s on type D."""
    lam = float(eigsh(A, k=1, which="LA", tol=tol, return_eigenvectors=False)[0])
    return lam * inflate if lam > 0 else lam / inflate


def run_power(param, max_time, x_init=None, clock=None, callback=None, max_iter=None):
    """callback(x) is called on every iterate (for the monotonicity check); max_iter caps the iterations."""
    clock = clock or Clock(max_time)
    N = param.N
    A = param.A.astype(np.complex64)                         # timed: part of the method
    best = Best(clock, N)
    x = np.array(param.x0 if x_init is None else x_init, dtype=np.complex64)
    lam = lam_max_upper(A)                                   # counted in the time
    it = 0
    while clock.left() > 0 and (max_iter is None or it < max_iter):
        Ax = A @ x
        best.offer(x, fval(x, Ax, N))
        if callback is not None:
            callback(x)
        y = lam * x - Ax
        r = np.abs(y)
        x = np.where(r > 0, y / np.where(r > 0, r, 1.0), x)               # keep x_n where y_n = 0
        it += 1
    # The last update produced an x that has not been evaluated yet: evaluate and offer it too
    # (one extra matvec, ~10 ms on type D; the deadline is already 0.9 * max_time).
    Ax = A @ x
    best.offer(x, fval(x, Ax, N))
    if callback is not None:
        callback(x)
    return best


def solver_gd(param, max_time):
    return run_gd(param, max_time).x


def solver_power(param, max_time):
    return run_power(param, max_time).x
