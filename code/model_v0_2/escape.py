"""Escaping a local minimum without restarting (model v0.2; docs/local_minima_research.md; experiment E11).

Setting: L-BFGS (with the complex128 continuation, E9) has converged to x*, a true local minimum of
f(x) = x^H A x / N on the torus |x_n| = 1. Every small change of the phases raises f. The question is how to leave
the basin while keeping what is good about x*.

The certificate matrix (Boumal 2015, arXiv 1506.00575, Thm 3.3; complex form derived in the research note)
--------------------------------------------------------------------------------------------------------
    y_n = Re(conj(x_n) (A x)_n)          (the KKT multipliers of |x_n| = 1 at x)
    S   = A - Diag(y)
* S PSD: x is a *global* minimizer, and there is nothing to escape (the E4 certificate on type A).
* lambda_min(S) < 0: x is not global. V4 measured lambda_min(S) = -0.048 to -0.059 at our stuck points on B/C/D,
  with at least 5 negative eigenvalues. The eigenvectors u of the negative eigenvalues are the escape directions.

Why the escape needs a second column ("rank 2")
-----------------------------------------------
For tangent moves of the phases (rank 1), x* is a minimum: no direction goes down. The relaxation with two complex
values per sample, Y in C^{N x 2} with unit-norm rows (x x^H relaxed to Y Y^H), has more room. At Y = [x*, 0] the
direction [0, u] has second-order change proportional to u^H S u = lambda_min(S) < 0 (Boumal, Thm 3.9 / Cor. 3.10).
So Y_t = rownorm([x*, t sqrt(N) u]) lowers tr(Y^H A Y)/N below f(x*) for small t: a strict descent, out of the
rank-1 minimum. This is the step of the "Riemannian staircase". We then descend further in rank 2, and round back
to a unimodular x = phase(Y w), w in C^2.

Methods here (all start from x*; the caller runs L-BFGS afterwards):
  escape_vectors        lowest eigenpairs of S (timed LOBPCG on a complex64 copy of S)
  rank2_lift            Y_t and the check of the strict decrease (used by the tests)
  rank2_escape          lift along u, descend in rank 2 (Burer-Monteiro, Riemannian GD), round back
  guided_kick_candidates  the cheap version: rank-1 moves x' = phase(x + tau sqrt(N) e^{i phi} u). They change the
                        samples where u is large (65% of its energy sits in 10% of the samples, V4), i.e. the
                        "trapped" part of the pulse, and leave the rest.
  window_kick           control for the guided kick: phase noise in a *random* time window of the same size
"""
import time

import numpy as np

from core import phase
from improved_baseline.init_sdr import solve_burer_monteiro
from improved_baseline.init_spectral import lobpcg_timed
from improved_baseline.utils import column_objectives, random_complex, rownorm


def multipliers(A, x):
    """y_n = Re(conj(x_n) (A x)_n) and f(x). A may be complex64 or complex128."""
    x = np.asarray(x)
    Ax = A @ x.astype(A.dtype)
    y = np.real(np.conj(x) * Ax).astype(float)
    return y, float(np.sum(y)) / len(x)        # sum_n y_n = x^H A x, so f = sum(y) / N


def escape_vectors(A64, x, k, budget, rng, X0=None):
    """The k lowest eigenpairs of S = A - Diag(y(x)), within `budget` seconds.

    Builds a complex64 copy of S (one pass over A; 64 MB at N = 2048, 128 MB at N = 4096) and runs the time-checked
    LOBPCG of stage 1 (D10) with a block of max(k, 4) columns. A rough eigenvector is enough: any u with u^H S u < 0
    gives a descent direction in rank 2.

    Ritz values are *upper* bounds of the eigenvalues, so a Ritz value >= 0 does not prove optimality. It may just
    mean too little time. Callers must treat it as "no direction found", not as a certificate. The selftest saw
    exactly this: 0.3 s of LOBPCG found nothing on B_1, where 1.5 s found lambda_min = -0.056.

    X0 : optional warm start (N x m). After an escape improves the point, the escape directions at the new point
        are close to the old ones, so passing the previous U makes LOBPCG converge in a fraction of the time.
        Missing columns are filled with random ones.

    Returns
    -------
    w : (k,) Ritz values, ascending (w[0] < 0 means x is provably not a global minimizer).
    U : (N, k) unit-norm vectors, complex128.
    info : dict (time, LOBPCG iterations).
    """
    t0 = time.perf_counter()
    y, _ = multipliers(A64, x)
    S = A64.copy()
    S[np.diag_indices_from(S)] -= y.astype(np.float32)
    b = max(int(k), 4)
    X = random_complex(rng, (S.shape[0], b)).astype(np.complex64)
    if X0 is not None:
        m = min(b, X0.shape[1])
        X[:, :m] = X0[:, :m]
    w, V, iters, chunks = lobpcg_timed(S, X, budget)
    order = np.argsort(w)[:k]
    U = np.asarray(V[:, order], dtype=complex)
    U /= np.linalg.norm(U, axis=0, keepdims=True)
    return np.asarray(w)[order], U, {"t": time.perf_counter() - t0, "iters": iters, "chunks": chunks}


def rank2_lift(x, u, t):
    """Y_t = rownorm([x, t sqrt(N) u]): the rank-2 point at distance ~t from the rank-1 point [x, 0]."""
    N = len(x)
    return rownorm(np.stack([np.asarray(x, dtype=complex), t * np.sqrt(N) * np.asarray(u, dtype=complex)], axis=1))


def rank2_value(A, Y):
    """F(Y) = tr(Y^H A Y) / N, the rank-2 relaxed objective (equals f(x) at Y = [x, 0])."""
    return float(np.real(np.vdot(Y, A @ Y.astype(A.dtype)))) / Y.shape[0]


def rounding_weights(rng, n_alpha=9, n_beta=8, n_random=16):
    """Unit vectors w in C^2 for rounding x = phase(Y w): a grid w = (cos a, e^{ib} sin a), a in [0, pi/2],
    b in [0, 2 pi), plus random complex Gaussian directions. The grid covers "mostly column 1" (a = 0: the old
    solution) to "mostly column 2" (a = pi/2: the escape direction), and every relative phase between them."""
    W = [np.array([1.0 + 0j, 0.0])]
    for a in np.linspace(0, np.pi / 2, n_alpha)[1:]:
        for b in np.linspace(0, 2 * np.pi, n_beta, endpoint=False):
            W.append(np.array([np.cos(a), np.exp(1j * b) * np.sin(a)]))
    G = random_complex(rng, (n_random, 2))
    W += list(G / np.linalg.norm(G, axis=1, keepdims=True))
    return np.stack(W, axis=1)                    # 2 x m


LIFT_STEPS = (0.003, 0.01, 0.02, 0.03, 0.05)   # candidate lift sizes t; see rank2_escape


def rank2_escape(A64, x, u, budget, rng, t=None):
    """Lift along the escape direction u, descend in rank 2 for `budget` seconds, round back to unimodular.

    1. Y0 = rank2_lift(x, u, t): strict descent from [x, 0] when u^H S u < 0. The descent region is *small*
       (selftest on B_1: F(Y_t) - f* = -5e-6 at t = 0.01, -3e-5 at t = 0.03, but +6e-4 at t = 0.1 and +1.5e-2 at
       t = 0.3). So by default t is chosen by a line search over LIFT_STEPS (the t with the lowest F(Y_t); each
       costs one N x 2 block product). A fixed t = 0.5, as in the first version, starts the rank-2 descent uphill.
    2. Riemannian gradient descent on the rows of Y (stage 1's Burer-Monteiro solver, r = 2, warm start Y0).
    3. Rounding: x = phase(Y w) for every w of `rounding_weights`, scored with one block product; the best is
       returned. It may be worse than f(x): it is a *starting point* for L-BFGS, in a new basin.

    Returns
    -------
    x_new : (N,) unimodular. info : dict (t, F(Y0), F after descent, BM iterations, f of the best rounding).
    """
    if t is None:
        t = min(LIFT_STEPS, key=lambda s: rank2_value(A64, rank2_lift(x, u, s)))
    Y0 = rank2_lift(x, u, t)
    F0 = rank2_value(A64, Y0)
    # complex64 like A64: a complex128 Y would make NumPy convert A to complex128 on every product (a full copy of A,
    # 128 MB at N = 4096, each time)
    Y, F, iters = solve_burer_monteiro(A64, 2, budget, rng, V0=Y0.astype(np.complex64))
    W = rounding_weights(rng)
    X = phase(Y @ W).astype(np.complex64)
    f = column_objectives(A64, X)
    j = int(np.argmin(f))
    return X[:, j].astype(complex), {"t": t, "F_lift": F0, "F_rank2": float(F), "bm_iters": int(iters),
                                     "f_round": float(f[j]), "w_index": j}


def guided_kick_candidates(x, U, taus=(0.5, 1.0, 2.0), n_phi=4):
    """Rank-1 kicks along the escape directions: x' = phase(x + tau sqrt(N) e^{i phi} u_j) for every column u_j of U,
    every tau and n_phi global phases (an eigenvector is defined only up to a phase). Returns an N x m matrix.

    |sqrt(N) u_n| is large exactly where the escape direction concentrates (V4: 10% of the samples hold 65% of the
    energy), so these kicks rewrite the trapped part of the pulse and leave the rest almost unchanged.
    """
    N = len(x)
    x = np.asarray(x, dtype=complex)
    cols = []
    for j in range(U.shape[1]):
        for tau in taus:
            for phi in np.linspace(0, 2 * np.pi, n_phi, endpoint=False):
                cols.append(phase(x + tau * np.sqrt(N) * np.exp(1j * phi) * U[:, j]))
    return np.stack(cols, axis=1)


def window_kick(x, frac, sigma, rng):
    """Phase noise N(0, sigma^2) on a random contiguous window of round(frac * N) samples; the rest unchanged.
    The control for the guided kick: same amount of the pulse changed, but in a random place."""
    N = len(x)
    L = max(1, int(round(frac * N)))
    s = int(rng.integers(0, N - L + 1))
    out = np.array(x, dtype=complex)
    out[s:s + L] *= np.exp(1j * sigma * rng.standard_normal(L))
    return out
