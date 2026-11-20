"""Cyclic coordinate descent (CD) with exact per-coordinate minimization (research summary, section 6).

The update
----------
Fix every phase except x_n. With r_n = (A x)_n - A_nn x_n (the field that the other samples produce at n):

    x^H A x = A_nn |x_n|^2 + 2 Re(conj(x_n) r_n) + (terms without x_n).

|x_n| = 1 makes the first term constant. The second term is minimized exactly by

    x_n <- -r_n / |r_n|,

which lowers x^H A x by 2 (|r_n| + Re(conj(x_n_old) r_n)) >= 0. So every single coordinate step is monotone and
*exact*: it is the true minimizer along that coordinate, not a majorizer bound as in MM. This is the
Gauss-Seidel idea (week 1). The power method / PMLI (Soltanalian & Stoica, IEEE TSP 2014) updates all coordinates at once from the old x (Jacobi
style, damped by lambda); CD uses every new value immediately.

Cost and implementation
-----------------------
After changing x_n by d, A x changes by d * A[:, n]. A is Hermitian, so A[:, n] = conj(A[n, :]). We keep
z = conj(A x) instead of A x, so the update reads z += conj(d) * A[n, :]: a *row* of A, which is contiguous in
memory, and one BLAS axpy (in place, no temporary). A full sweep over n = 0..N-1 reads A once, like one matvec,
plus Python overhead per coordinate. Measured on B_1 (complex64): one sweep 27 ms vs 2.9 ms for a matvec. From
the chirp, one sweep takes f from 0.995 to 0.224.

Details:
  * Coordinates whose change is negligible (|d| < skip_tol) skip the axpy. Near convergence most coordinates
    are skipped, so later sweeps get cheaper.
  * A fresh A x is recomputed after every sweep (one matvec). That removes the float32 drift of the incremental
    updates (8e-6 after one sweep on B_1) and gives the exact f for the Best tracker.
  * The sweep order is a random permutation each sweep (the summary's suggestion; it avoids systematic bias).
    `order="cyclic"` keeps 0..N-1.
  * Time: the clock is checked between sweeps. A sweep is not started unless 1.2x the last sweep's time is
    left. On D a sweep is ~0.1 s, so the overshoot past our own deadline is bounded by that.
"""
import time

import numpy as np
from scipy.linalg.blas import get_blas_funcs

from core import Best, Clock, fval

from .utils import as_c64


def run_cd(param, max_time, x_init=None, clock=None, A64=None, order="random", seed=0, skip_tol=1e-7,
           max_sweeps=None):
    """Coordinate descent from x_init (default param.x0) until the clock runs out.

    Parameters
    ----------
    param, max_time : the instance and the run length (used only if no clock is given).
    x_init : starting point (made unimodular by the caller). clock : a core.Clock or utils.SubClock.
    A64 : a complex64 copy of param.A, if the caller already has one (the pipeline does).
    order : "random" (new permutation each sweep) or "cyclic". seed : for the permutations.
    skip_tol : skip the update of A x when the coordinate moves by less than this.
    max_sweeps : optional cap (for tests).

    Returns
    -------
    core.Best: the best point, its value, the history (one entry per sweep), and `.info` (sweeps, skipped share).
    """
    clock = clock or Clock(max_time)
    N = param.N
    A = as_c64(param.A) if A64 is None else A64
    axpy = get_blas_funcs("axpy", (A,))
    rows = list(A)                                   # row views: A[n] without re-indexing cost in the loop
    diag = np.real(np.diagonal(A)).astype(float).tolist()
    rng = np.random.default_rng(seed)
    best = Best(clock, N)
    x = np.array(param.x0 if x_init is None else x_init, dtype=np.complex64)
    Ax = A @ x
    best.offer(x, fval(x, Ax, N))
    trace = [fval(x, Ax, N)]                        # raw f after each sweep (for the monotonicity check V3)
    sweeps, skipped, t_sweep = 0, 0, 0.0
    while clock.left() > 1.2 * t_sweep and (max_sweeps is None or sweeps < max_sweeps):
        t = time.perf_counter()
        z = np.conj(Ax)                               # z = conj(A x), updated in place by axpy
        xs = x.tolist()                               # Python complex: much faster scalar arithmetic than numpy
        idx = rng.permutation(N) if order == "random" else range(N)
        for n in idx:
            xn = xs[n]
            r = complex(z[n]).conjugate() - diag[n] * xn          # r_n = (A x)_n - A_nn x_n
            a = abs(r)
            if a == 0.0:
                continue
            new = -r / a
            d = new - xn
            if abs(d) < skip_tol:
                skipped += 1
                continue
            z = axpy(rows[n], z, a=d.conjugate())                 # conj(A x) += conj(d) * A[n, :]
            xs[n] = new
        x = np.array(xs, dtype=np.complex64)
        Ax = A @ x                                    # exact refresh: no drift, exact f for the tracker
        f = fval(x, Ax, N)
        best.offer(x, f)
        if len(trace) < 5000:
            trace.append(f)
        sweeps += 1
        t_sweep = time.perf_counter() - t
    best.info = {"local": "cd", "sweeps": sweeps, "skipped_share": skipped / max(1, sweeps * N),
                 "t_last_sweep": t_sweep, "f_trace": trace}
    return best
