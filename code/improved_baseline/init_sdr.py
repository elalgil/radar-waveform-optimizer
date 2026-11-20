"""Initialization method 2: low-rank SDP relaxation (Burer-Monteiro) + Gaussian randomization.

The relaxation
--------------
Replacing x x^H by a matrix X >= 0 with X_nn = 1 gives the convex SDP

    min  tr(A X) / N   s.t.  X >= 0 (PSD),  X_nn = 1.

This is the approach of De Maio et al. (2008) and Aubry et al. (2014). If the optimal X has rank one, X = x x^H,
then x solves our problem exactly. Otherwise a pulse is extracted by Gaussian randomization: draw
xi ~ CN(0, X), take x = phase(xi), and keep the best of many draws.

Making it affordable
--------------------
X has N^2 unknowns (16.7 M for N = 4096), so interior-point solvers are impossible in seconds. We use the
Burer-Monteiro factorization X = V V^H with V in C^{N x r}:

    min  F(V) = tr(V^H A V) / N   s.t.  ||V[n, :]|| = 1 for every row n.

Facts about this formulation:
  * The constraint set is a product of N complex unit spheres (a smooth manifold).
  * For r = 1 it is exactly our original problem; a larger r gives the problem more room to move.
  * Some optimal X has rank r with r^2 <= N (Pataki/Barvinok bound), so r ~ sqrt(N) suffices in theory. In
    practice a small r (4-16) already gives a good relaxed point.
  * One iteration costs one block product A @ V (N x N times N x r). That is cheaper per column than r
    separate matvecs.

Algorithm: Riemannian gradient descent with Armijo backtracking (the same scheme as the GD baseline):
  * Euclidean gradient: G = 2 A V / N.
  * Riemannian gradient: remove from every row its component along the row itself,
    G_n <- G_n - Re(<G_n, V_n>) V_n.
  * Retraction: V <- rownorm(V - t G).

Rounding: xi = V g with g ~ CN(0, I_r) has covariance V V^H = X, which is exactly the Gaussian randomization
above. We evaluate m draws with one block product and keep the best. Two deterministic candidates are added:
  * phase of the dominant left singular vector of V,
  * the chirp x0, as a safety net.

Diagnostic: F(V) estimates the SDP value. It is a lower bound on our problem's optimum only when V is a global
minimizer of the factorized problem, which is not guaranteed after a few seconds. Log it as an estimate of how
much room is left above the bound, not as a certified bound.
"""
import time

import numpy as np

from core import phase

from .utils import column_objectives, random_complex, rownorm


def bm_value(V, AV, N):
    """F(V) = tr(V^H A V) / N, given AV = A @ V. np.vdot flattens, giving sum(conj(V) * AV) = the trace."""
    return float(np.real(np.vdot(V, AV))) / N


def solve_burer_monteiro(A, r, budget, rng, V0=None, c1=1e-4, grow=2.0, shrink=0.5):
    """Riemannian gradient descent with Armijo backtracking for min tr(V^H A V)/N, unit-norm rows.

    Parameters
    ----------
    A : (N, N) complex Hermitian.
    r : rank of the factorization (number of columns of V).
    budget : seconds. The loop stops at the first check after the budget. A check happens before every block
        product, so the overshoot is at most one block product.
    rng : numpy Generator, for the random V0.
    V0 : optional (N, r) starting factor (rows are normalized). Default: random.
    c1, grow, shrink : Armijo constant; step growth per iteration (tries a larger step first); backtracking
        factor.

    Returns
    -------
    V : (N, r) the final factor, with unit-norm rows.
    F : its value F(V).
    iters : number of accepted steps.
    """
    deadline = time.perf_counter() + budget
    N = A.shape[0]
    V = rownorm(random_complex(rng, (N, r)) if V0 is None else np.asarray(V0, dtype=complex))
    AV = A @ V
    F = bm_value(V, AV, N)
    t = None
    iters = 0
    while time.perf_counter() < deadline:
        G = (2.0 / N) * AV                                            # Euclidean gradient
        G -= np.real(np.sum(np.conj(V) * G, axis=1, keepdims=True)) * V   # project onto the tangent space
        gg = float(np.real(np.vdot(G, G)))
        if gg < 1e-30:
            break                                                     # stationary
        t = 1.0 / np.sqrt(gg) if t is None else t * grow
        accepted = False
        while time.perf_counter() < deadline:
            V_new = rownorm(V - t * G)                                # retraction onto the spheres
            AV_new = A @ V_new
            F_new = bm_value(V_new, AV_new, N)
            if F_new <= F - c1 * t * gg:                              # Armijo sufficient decrease
                accepted = True
                break
            t *= shrink
            if t < 1e-20:
                break
        if not accepted:
            break
        V, AV, F = V_new, AV_new, F_new
        iters += 1
    return V, F, iters


def gaussian_rounding(A, V, m, rng, extra=None):
    """Best unimodular point among phase(V g_j), j = 1..m, g_j ~ CN(0, I_r), and a few fixed candidates.

    Parameters
    ----------
    A : (N, N) Hermitian. V : (N, r) factor with unit-norm rows. m : number of random draws.
    rng : numpy Generator. extra : optional list of (label, unimodular vector) candidates to include.

    Returns
    -------
    x : the best candidate. f_best : its objective. stats : dict with the mean, the minimum and the label of
        the chosen candidate.
    """
    r = V.shape[1]
    X = phase(V @ random_complex(rng, (r, m)))                       # Gaussian randomization, cov = V V^H
    U = np.linalg.svd(V, full_matrices=False)[0]
    cols = [X, phase(U[:, :1])]                                      # + dominant direction of V
    labels = [f"g{j + 1}" for j in range(m)] + ["svd1"]
    for lab, x in (extra or []):
        cols.append(np.asarray(x, dtype=complex)[:, None])
        labels.append(lab)
    Xc = np.concatenate(cols, axis=1)
    f = column_objectives(A, Xc)
    j = int(np.argmin(f))
    stats = {"f_round_mean": float(np.mean(f[:m])) if m else None, "f_round_min": float(np.min(f[:m])) if m else None,
             "f_svd1": float(f[m]), "chosen": labels[j]}
    return Xc[:, j].copy(), float(f[j]), stats


def sdr_start(param, budget, rng, r=8, m=32, round_frac=0.15):
    """Starting point from the low-rank SDP relaxation + Gaussian randomization.

    Parameters
    ----------
    param : the instance (uses param.A, param.N, param.x0).
    budget : seconds for the whole function. A fraction (1 - round_frac) goes to the Burer-Monteiro solve; the
        rest is left for the rounding, which is one block product with m + 2 columns.
    rng : numpy Generator.
    r : rank of the factorization. m : number of Gaussian draws.

    Returns
    -------
    x : (N,) unimodular complex vector. info : dict for the experiment logs.
    """
    t0 = time.perf_counter()
    A, N = param.A, param.N
    r = int(min(r, N))
    V, F, iters = solve_burer_monteiro(A, r, (1.0 - round_frac) * budget, rng)
    x, f, stats = gaussian_rounding(A, V, m, rng, extra=[("x0", param.x0)])
    info = {"init": "sdr", "rank": r, "bm_iters": iters, "bm_value": F, "f_start": f,
            "t_init": time.perf_counter() - t0, **stats}
    return x, info
