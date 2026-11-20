"""Initialization method 1: the spectral start, phase(v) for v a bottom eigenvector of A.

Why
---
For every x with ||x||^2 = N (in particular every feasible pulse), x^H A x >= lambda_min(A) * N, with equality
only for x in the eigenspace of lambda_min. The ideal pulse is therefore a unimodular vector that lies in, or
close to, the span of the eigenvectors of the smallest eigenvalues: the time-frequency cells that no
interference source covers.

Soltanalian & Stoica (2014, Thm. 2) state the exact version: if the extreme eigenspace contains a unimodular
vector, that vector is a global optimum. In general no eigenvector is unimodular, so we take its phase. That is
the closest unimodular vector, entry by entry.

Measured on the public instances (see radar_package/BASELINE_REVIEW.md):
  * f(phase(v_min)) ~ 0.22, against ~1.0 for the chirp x0.
  * 5 s of the GD baseline from phase(v_min) beats 20 s (B_1) or 60 s (C_1) of GD from x0.

Cost
----
A dense eigendecomposition is O(N^3) and does not fit the short run for N >= 2048:
  * ~3.5 s for N = 2048,
  * ~42 s for N = 4096 (one core).
A subset `eigh` (only k vectors) costs about the same, because the tridiagonal reduction dominates. So the
default is LOBPCG, a block iterative method:
  * one iteration costs about one block product A @ X (X has b columns), plus O(N b^2) dense work;
  * we run as many iterations as the time budget allows.

A rough eigenvector is enough, because it is only a starting point. On B_1, 20 LOBPCG iterations (0.36 s) give
f(phase(v)) = 0.225, against 0.233 for the exact v_min.

Candidates
----------
From the k approximate bottom eigenvectors we form the candidates phase(v_1), ..., phase(v_k). We add the
phases of a few random combinations of them (the subspace is near-degenerate, so any combination is about as
good), and the chirp x0 as a safety net. All candidates are evaluated with one block product, and the best is
returned.
"""
import time
import warnings

import numpy as np
import scipy.linalg as sla
from scipy.sparse.linalg import lobpcg

from core import phase

from .utils import column_objectives, random_complex, time_block_product

DENSE_N_MAX = 512          # up to this N a dense eigh costs < 0.1 s: always use it
DENSE_REF_SECONDS = 3.5    # measured: eigh of N = 2048 on one core; the cost scales like N^3
DENSE_SAFETY = 1.5         # use the dense solver only if 1.5 x its estimated time fits the budget
LOBPCG_ITER_COST = 1.5     # one LOBPCG iteration ~ 1.5 block products (measured ~1.1; conservative)


def estimate_dense_eigh_seconds(N):
    """Estimated time of a dense Hermitian eigendecomposition of size N on one core (N^3 scaling)."""
    return DENSE_REF_SECONDS * (N / 2048.0) ** 3


def bottom_eigvecs(A, k, budget, rng, block=None, method="auto"):
    """Approximate eigenpairs of the k smallest eigenvalues of the Hermitian matrix A.

    Parameters
    ----------
    A : (N, N) complex Hermitian ndarray.
    k : number of eigenvectors wanted.
    budget : time budget in seconds. Used to choose dense vs. LOBPCG and the number of LOBPCG iterations.
    rng : numpy Generator, for the random initial block of LOBPCG.
    block : LOBPCG block size (default max(k, 4)). A larger block converges in fewer iterations, but each
        iteration costs more.
    method : "auto" (dense if it fits the budget, else LOBPCG), "dense" or "lobpcg".

    Returns
    -------
    w : (k,) eigenvalue estimates (Ritz values), ascending.
    V : (N, k) the corresponding unit-norm vectors.
    how : a short string, e.g. "dense" or "lobpcg(23 it)", for the experiment logs.
    """
    N = A.shape[0]
    k = int(min(k, N))
    if method == "dense" or (method == "auto" and (
            N <= DENSE_N_MAX or DENSE_SAFETY * estimate_dense_eigh_seconds(N) <= budget)):
        w, V = sla.eigh(A, subset_by_index=[0, k - 1], driver="evr")
        return w, V, "dense"

    b = int(max(k, 4) if block is None else max(block, k))
    X = random_complex(rng, (N, b))
    t_it = LOBPCG_ITER_COST * time_block_product(A, X)
    maxiter = int(max(3, (budget - t_it) / max(t_it, 1e-9)))
    with warnings.catch_warnings():             # LOBPCG warns when it stops before tol; that is intended here
        warnings.simplefilter("ignore")
        w, V = lobpcg(A, X, largest=False, tol=1e-10, maxiter=maxiter)
    order = np.argsort(w)[:k]
    return np.asarray(w)[order], V[:, order], f"lobpcg({maxiter} it)"


def spectral_start(param, budget, rng, k=4, n_mix=8, block=None, method="auto"):
    """Spectral starting point: the best of phase(v_j), phase(random mix of v_j), and x0.

    Parameters
    ----------
    param : the instance (uses param.A, param.N, param.x0).
    budget : seconds allowed for this whole function. The eigensolver gets most of it; evaluating the
        candidates costs one block product with k + n_mix + 1 columns.
    rng : numpy Generator.
    k : number of bottom eigenvectors whose phases are candidates.
    n_mix : number of extra candidates phase(V z), z ~ CN(0, I_k), i.e. random vectors in the bottom subspace.
    block, method : passed to `bottom_eigvecs`.

    Returns
    -------
    x : (N,) unimodular complex vector, the best candidate.
    info : dict for the experiment logs. Keys: method, eigenvalue estimates, f of every candidate, the chosen
        candidate, time spent.
    """
    t0 = time.perf_counter()
    A = param.A
    w, V, how = bottom_eigvecs(A, k, 0.9 * budget, rng, block=block, method=method)
    cands = [phase(V)]                                       # phase of each eigenvector (column-wise)
    labels = [f"v{j + 1}" for j in range(V.shape[1])]
    if n_mix > 0:
        cands.append(phase(V @ random_complex(rng, (V.shape[1], n_mix))))
        labels += [f"mix{j + 1}" for j in range(n_mix)]
    cands.append(np.asarray(param.x0, dtype=complex)[:, None])
    labels.append("x0")
    Xc = np.concatenate(cands, axis=1)
    f = column_objectives(A, Xc)
    j = int(np.argmin(f))
    info = {"init": "spectral", "eig_method": how, "ritz": [float(v) for v in w],
            "f_cands": dict(zip(labels, map(float, f))), "chosen": labels[j], "f_start": float(f[j]),
            "t_init": time.perf_counter() - t0}
    return Xc[:, j].copy(), info
