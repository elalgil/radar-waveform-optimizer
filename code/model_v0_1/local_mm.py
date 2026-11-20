"""Gershgorin-weighted MM (research summary, section 6): the power baseline with a per-row diagonal.

The idea
--------
On the torus, x^H D x = sum_n D_n is constant for any real diagonal D. So minimizing x^H A x is the same as
maximizing x^H (D - A) x. If D - A is PSD, the convex function x^H (D - A) x lies above its linearization at x_k,
and maximizing that linear lower bound over the torus gives the MM step

    x <- phase((D - A) x) = phase(D x - A x),

which never increases f. The power baseline is the special case D = lambda_max I. Per coordinate the step reads
phase(x_n - (A x)_n / D_n): projected gradient with step 1/D_n. So **a smaller D_n means a longer step**.

Gershgorin's theorem gives a D that is guaranteed to work with no eigensolver:
D_n = A_nn + sum_{k != n} |A_nk| makes D - A diagonally dominant, hence PSD.

Expected behaviour (measured before writing this, B_1)
-------------------------------------------------------
D_n ranges over 60-72 on B_1, against lambda_max ~ 14. Every row bound is larger than the global one, because
|A_nk| ignores the phase cancellations that make lambda_max small. So the steps are ~5x shorter than the power
baseline's, and this method is expected to be *slower* than the power baseline on B/C/D. It is implemented to
measure exactly that (summary experiment 3), and because the per-row idea would pay off on matrices with very
uneven row activity and weak cancellation.

The option `scale` multiplies D by a factor: scale < 1 is no longer guaranteed monotone (D - A may stop being
PSD), so it is only for experiments. The best point is kept either way.

References
----------
* Soltanalian, Stoica, "Designing unimodular codes via quadratic optimization", IEEE TSP 2014. Source of the
  power baseline (their PMLI, s <- exp(j arg(R s))), of the diagonal-loading argument (adding lambda I does not
  change the optimum on the torus) and of its monotonicity proof. The per-row diagonal D (Gershgorin) is our
  generalization (research summary, section 6), not part of the paper.
"""
import time

import numpy as np

from core import Best, Clock, fval, phase

from .utils import as_c64


def gershgorin_diag(A, block=512):
    """D_n = sum_k |A_nk| (the diagonal A_nn is real and >= 0 for our A, so this equals A_nn + sum_{k!=n} |A_nk|).

    Computed in row blocks so that |A| (an N x N float array) never exists in full: at N = 4096 that would be
    64-128 MB of temporaries.
    """
    N = A.shape[0]
    D = np.empty(N)
    for i in range(0, N, block):
        D[i:i + block] = np.abs(A[i:i + block]).sum(axis=1)
    return D


def run_gmm(param, max_time, x_init=None, clock=None, A64=None, scale=1.0, max_iter=None):
    """Gershgorin-weighted MM from x_init (default param.x0) until the clock runs out.

    Parameters
    ----------
    A64 : complex64 copy of A, if available. scale : multiplies the Gershgorin diagonal (1.0 = guaranteed
    monotone). max_iter : optional cap (for tests).

    Returns
    -------
    core.Best with `.info`: iterations, the Gershgorin diagonal's min/median/max, and its computing time.
    """
    clock = clock or Clock(max_time)
    N = param.N
    A = as_c64(param.A) if A64 is None else A64
    t = time.perf_counter()
    D = (scale * gershgorin_diag(A)).astype(np.float32)
    t_diag = time.perf_counter() - t
    best = Best(clock, N)
    x = np.array(param.x0 if x_init is None else x_init, dtype=np.complex64)
    it = 0
    Ax = A @ x
    best.offer(x, fval(x, Ax, N))
    trace = [fval(x, Ax, N)]                        # raw f per iteration (for the monotonicity check V3)
    while clock.left() > 0 and (max_iter is None or it < max_iter):
        x = phase(D * x - Ax).astype(np.complex64)
        Ax = A @ x
        f = fval(x, Ax, N)
        best.offer(x, f)
        if len(trace) < 5000:
            trace.append(f)
        it += 1
    best.info = {"local": "gmm", "iters": it, "scale": scale, "t_diag": t_diag, "f_trace": trace,
                 "D_min": float(D.min()), "D_median": float(np.median(D)), "D_max": float(D.max())}
    return best
