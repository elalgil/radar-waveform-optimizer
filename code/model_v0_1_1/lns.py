"""Window large-neighbourhood search (window LNS) from a stuck point x* (model v0.2; experiment E15).

Idea (docs/literature_escape_survey.md, idea 1; large neighbourhood search: Pisinger & Ropke 2010,
doi:10.1007/978-1-4419-1665-5_13; De Maio et al. 2008's similarity constraint is the radar version of
"optimize only near a reference code")
------------------------------------------------------------------------------------------------------
L-BFGS stops at a true local minimum x* (positive definite theta-Hessian, E9b). Small moves of all phases cannot
escape it, and restarting throws x* away. LNS keeps most of x* fixed and *re-solves a block globally*:

  1. choose a window W of m samples (m << N), keep x fixed outside W;
  2. solve the sub-problem in x_W exactly as well as we can (it is small, so the SDR multistart works there:
     E13/E14 showed it is strong and seed-independent at N = 64-512);
  3. accept the new x_W only if f decreases (so f is monotone), then go to 1.

The sub-problem is again a unimodular quadratic program. With b = A_{W,rest} x_rest = (A x)_W - A_WW x_W,

    x^H A x = x_W^H A_WW x_W + 2 Re(x_W^H b) + const.

The linear term is removed by one extra unimodular variable t (homogenization): z = [x_W; t], and

    M = [[A_WW, b], [b^H, 0]],   z^H M z = x_W'^H A_WW x_W' + 2 Re(x_W'^H b)  with x_W' = z_W * conj(t).

So the sub-problem is min z^H M z over |z_n| = 1, size m + 1, and z0 = [x*_W; 1] is its current value. Because
x* is a local minimum of the full problem, z0 is a local minimum of the sub-problem too: only a *different* basin
of the sub-problem can improve, which is why the sub-solver must be global-ish (sampling), not local.

Why it might work where kicks did not (E10/E11): a kick perturbs and then lets L-BFGS fall back into a basin near
x*. LNS instead searches the sub-problem's basins at the cost of an m x m problem (m^2 per matvec, ~1/1000 of a
full matvec at m = 64, N = 2048), and V4 found that the escape directions concentrate (64-68% of their energy in
10% of the samples). It is also the one escape idea that needs no full restart, so it could work on D, where
restarts do not fit.

After a run of accepted windows the full point is no longer stationary near the window edges, so `lns_search`
can polish it with full L-BFGS (the E10 `_polish` setting) every `polish_every` accepted windows and at the end.

Functions
---------
window_problem   M and z0 for one window (from x and A x)
solve_window     SDR multistart on M: Burer-Monteiro rank r, Gaussian rounding, small L-BFGS on theta
lns_search       the LNS loop (used by after.py strategy "lns")
"""
import time

import numpy as np
from scipy.optimize import minimize

from core import phase
from improved_baseline.init_sdr import solve_burer_monteiro

SUB_RANK = 16          # rank of the sub-problem's Burer-Monteiro factor (as regime.BM_RANK)


def window_problem(A, x, Ax, W):
    """The homogenized sub-problem of window W.

    Parameters
    ----------
    A : (N, N) complex Hermitian (complex128 for exact values).
    x : (N,) current unimodular point.  Ax : A @ x (complex128).  W : (m,) index array.

    Returns
    -------
    M : (m+1, m+1) complex128 Hermitian.  z0 : (m+1,) the current point [x_W; 1].
    """
    AWW = np.asarray(A[np.ix_(W, W)], dtype=complex)
    xW = np.asarray(x[W], dtype=complex)
    b = Ax[W] - AWW @ xW
    m = len(W)
    M = np.empty((m + 1, m + 1), dtype=complex)
    M[:m, :m] = AWW
    M[:m, m] = b
    M[m, :m] = np.conj(b)
    M[m, m] = 0.0
    return M, np.append(xW, 1.0 + 0j)


def _qval(M, z):
    return float(np.real(np.vdot(z, M @ z)))


def small_lbfgs(M, z, maxiter=300):
    """Local minimum of z^H M z on |z_n| = 1 from z (L-BFGS on the phases, complex128, scipy).

    Why plain scipy here and not model_v0_1_1.local_lbfgs.run_lbfgs: the sub-problem is tiny (m + 1 <= ~300), so one
    evaluation costs microseconds and a fixed iteration cap is a safe time limit; run_lbfgs is built around a
    param object, a clock and the complex64 -> complex128 switch, none of which helps at this size.
    """
    def fun(th):
        u = np.exp(1j * th)
        Mu = M @ u
        return float(np.real(np.vdot(u, Mu))), 2.0 * np.imag(np.conj(u) * Mu)

    r = minimize(fun, np.angle(z), jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-10})
    u = np.exp(1j * r.x)
    return u, _qval(M, u)


def solve_window(M, z0, budget, rng, r=SUB_RANK, bm_frac=0.3):
    """SDR multistart on the sub-problem (the regime.sdr_multistart recipe at size m + 1).

    Burer-Monteiro rank-r factor V for bm_frac * budget, then Gaussian roundings phase(V g), each polished by
    small_lbfgs, until the budget ends. Returns (best z, its value, number of roundings). The value of z0 is the
    bar to beat, so a result equal to z0 means "no better basin found".
    """
    t_end = time.perf_counter() + budget
    f0 = _qval(M, z0)
    best_z, best_f = z0, f0
    n = M.shape[0]
    V = solve_burer_monteiro(M, min(r, n), bm_frac * budget, rng)[0]
    k = 0
    while time.perf_counter() < t_end:
        g = (rng.standard_normal(V.shape[1]) + 1j * rng.standard_normal(V.shape[1])) / np.sqrt(2.0)
        z, f = small_lbfgs(M, phase(V @ g))
        k += 1
        if f < best_f:
            best_z, best_f = z, f
    return best_z, best_f, k


def pick_window(N, m, rng, kind="contig"):
    """A window of m samples. 'contig': a random contiguous block of time samples (the pulse is a time sequence
    and the interferers are localized chirps, so neighbouring samples interact most). 'scatter': m random
    samples, the control for whether contiguity matters."""
    if kind == "contig":
        s = int(rng.integers(0, N - m + 1))
        return np.arange(s, s + m)
    return np.sort(rng.choice(N, size=m, replace=False))


def lns_search(param, x_star, clock, rng, polish, m=128, sub_t=0.2, kind="contig", polish_every=5,
               min_left=0.3, on_point=None):
    """The window-LNS loop from x_star until clock.left() <= min_left.

    Parameters
    ----------
    polish : function x -> core.Best, a full L-BFGS polish within `clock` (after._polish).
    m : window size.  sub_t : seconds per window sub-solve.  kind : 'contig' or 'scatter' (pick_window).
    polish_every : polish with full L-BFGS after this many accepted windows (0: only at the end).
    on_point : callback(x, f_exact) for every new best point (after.py's tracker).

    Every value is exact: A x is kept in complex128 and updated by A[:, W] (x_W' - x_W) after each accepted window
    (O(N m)), and recomputed after every polish. The decrease in N f of an accepted window is exactly
    z^H M z - z0^H M z0, so f is monotone.

    Returns a dict of counters: windows tried / accepted, polishes, roundings, total window gain, polish gain.
    """
    A = param.A
    N = param.N
    m = min(m, N - 1)
    x = np.asarray(x_star, dtype=complex).copy()
    Ax = A @ x
    f = float(np.real(np.vdot(x, Ax))) / N
    st = {"tried": 0, "accepted": 0, "polishes": 0, "roundings": 0, "gain_windows": 0.0, "gain_polish": 0.0}
    since = 0

    def do_polish():
        nonlocal x, Ax, f, since
        b = polish(x)
        since = 0
        st["polishes"] += 1
        if b is not None and b.x is not None:
            xn = np.asarray(b.x, dtype=complex)
            Axn = A @ xn
            fn = float(np.real(np.vdot(xn, Axn))) / N
            if fn < f:
                st["gain_polish"] += f - fn
                x, Ax, f = xn, Axn, fn
                if on_point:
                    on_point(x, f)

    while clock.left() > min_left:
        W = pick_window(N, m, rng, kind)
        M, z0 = window_problem(A, x, Ax, W)
        q0 = _qval(M, z0)
        z, q, k = solve_window(M, z0, min(sub_t, max(0.0, clock.left() - min_left)), rng)
        st["tried"] += 1
        st["roundings"] += k
        if q < q0 - 1e-12 * max(1.0, abs(q0)):
            xW = z[:-1] * np.conj(z[-1])
            xW = phase(xW)
            Ax = Ax + A[:, W] @ (xW - x[W])
            x[W] = xW
            fn = float(np.real(np.vdot(x, Ax))) / N
            st["accepted"] += 1
            st["gain_windows"] += f - fn
            f = fn
            since += 1
            if on_point:
                on_point(x, f)
            if polish_every and since >= polish_every and clock.left() > min_left:
                do_polish()
    if since and clock.left() > 0.05:
        do_polish()
    return st
