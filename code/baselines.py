"""The two baselines from the handout, implemented as faithfully (and simply) as possible.

1. gd_phases:  gradient descent on the phases theta (x = e^{i theta}) with Armijo backtracking.
2. power_mm:   x <- phase((lam I - A) x) with lam = lambda_max(A) from eigsh.  This is a
               majorization-minimization step: lam I - A is PSD, so the objective never increases.

Both start from param.x0 (the linear chirp), use complex128, check the clock every iteration and return the
best feasible x by 0.9 * max_time.  `run_*` return the Best tracker (with the history for plots).
"""
import numpy as np
from scipy.sparse.linalg import eigsh

from core import Best, Clock, fval, grad_theta


def run_gd(param, max_time, x_init=None, clock=None, c1=1e-4, shrink=0.5, grow=2.0):
    clock = clock or Clock(max_time)
    A, N = param.A, param.N
    best = Best(clock, N)
    x = np.array(param.x0 if x_init is None else x_init, dtype=complex)
    theta = np.angle(x)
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
            x_new = np.exp(1j * th_new)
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


def run_power(param, max_time, x_init=None, clock=None):
    clock = clock or Clock(max_time)
    A, N = param.A, param.N
    best = Best(clock, N)
    x = np.array(param.x0 if x_init is None else x_init, dtype=complex)
    lam = float(eigsh(A, k=1, which="LA", return_eigenvectors=False)[0])   # counted in the time
    while clock.left() > 0:
        Ax = A @ x
        best.offer(x, fval(x, Ax, N))
        y = lam * x - Ax
        r = np.abs(y)
        x = np.where(r > 0, y / np.where(r > 0, r, 1.0), x)               # keep x_n where y_n = 0
    return best


def solver_gd(param, max_time):
    return run_gd(param, max_time).x


def solver_power(param, max_time):
    return run_power(param, max_time).x
