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

Measured on the public instances (see docs/BASELINE_REVIEW.md):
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

Enforcing the time budget (fix for open issue O1)
-------------------------------------------------
SciPy's `lobpcg` has no callback and no time limit. The first version derived `maxiter` from the time of one
block product, and that overshot badly:
  * 7.15 s for a 5.4 s budget on D_1;
  * up to 32 s for a 0.4 s budget on N = 64.

The real cost per iteration includes Rayleigh-Ritz and orthogonalization, and the machine speed itself varies
2-4x over minutes. So we now run LOBPCG in **chunks** of a few iterations:
  * Each chunk is warm-started from the previous chunk's Ritz vectors.
  * The clock is checked between chunks.
  * The chunk length is chosen from the *measured* time per iteration, so that the next chunk is predicted to end
    before the deadline.
  * The overshoot is therefore at most the misprediction of one chunk, not of the whole run.

The price is that a restart drops LOBPCG's search directions (the P block), which costs a little convergence.
For a starting point that is irrelevant: we need a vector with a low Rayleigh quotient, not an accurate
eigenvector.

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

from .utils import column_objectives, random_complex

DENSE_N_MAX = 512          # up to this N a dense eigh costs < 0.1 s: always use it
DENSE_REF_SECONDS = 3.5    # measured: eigh of N = 2048 on one core; the cost scales like N^3
DENSE_SAFETY = 1.5         # use the dense solver only if 1.5 x its estimated time fits the budget
CHUNK_FIRST = 3            # iterations in the first LOBPCG chunk (to measure the cost per iteration)
CHUNK_MAX = 40             # longest chunk: limits the damage if the machine slows down during a chunk
CHUNK_MIN = 2              # do not start a chunk shorter than this (restart overhead ~ one iteration)


def estimate_dense_eigh_seconds(N):
    """Estimated time of a dense Hermitian eigendecomposition of size N on one core (N^3 scaling)."""
    return DENSE_REF_SECONDS * (N / 2048.0) ** 3


def bottom_eigvecs(A, k, budget, rng, block=None, method="auto"):
    """Approximate eigenpairs of the k smallest eigenvalues of the Hermitian matrix A.

    Parameters
    ----------
    A : (N, N) complex Hermitian ndarray.
    k : number of eigenvectors wanted.
    budget : time budget in seconds. Used to choose dense vs. LOBPCG. LOBPCG stops at the end of the chunk
        predicted to finish within the budget (see "Enforcing the time budget" above). The dense path is only
        taken when its estimated time fits with a 1.5x margin.
    rng : numpy Generator, for the random initial block of LOBPCG.
    block : LOBPCG block size (default max(k, 4)). A larger block converges in fewer iterations, but each
        iteration costs more.
    method : "auto" (dense if it fits the budget, else LOBPCG), "dense" or "lobpcg".

    Returns
    -------
    w : (k,) eigenvalue estimates (Ritz values), ascending.
    V : (N, k) the corresponding unit-norm vectors.
    how : a short string, e.g. "dense" or "lobpcg(23 it, 4 chunks)", for the experiment logs.
    """
    N = A.shape[0]
    k = int(min(k, N))
    if method == "dense" or (method == "auto" and (
            N <= DENSE_N_MAX or DENSE_SAFETY * estimate_dense_eigh_seconds(N) <= budget)):
        w, V = sla.eigh(A, subset_by_index=[0, k - 1], driver="evr")
        return w, V, "dense"

    b = int(max(k, 4) if block is None else max(block, k))
    w, X, iters, chunks = lobpcg_timed(A, random_complex(rng, (N, b)), budget)
    order = np.argsort(w)[:k]
    return np.asarray(w)[order], X[:, order], f"lobpcg({iters} it, {chunks} chunks)"


def lobpcg_timed(A, X, budget):
    """LOBPCG for the smallest eigenpairs of A, stopped by wall-clock time instead of by an iteration count.

    Runs `scipy.sparse.linalg.lobpcg` in chunks. Each chunk is warm-started from the Ritz vectors of the previous
    one, and the clock is checked between chunks:
      * the first chunk has CHUNK_FIRST iterations and measures the time per iteration (one iteration's worth
        of restart overhead is counted with it);
      * each later chunk gets as many iterations as are predicted to fit in the remaining time, capped at
        CHUNK_MAX;
      * the loop stops when fewer than CHUNK_MIN iterations would fit.
    The per-iteration estimate is updated after every chunk, so a slowdown of the machine shortens the next
    chunks.

    The first chunk always runs, even if it does not fit: there must be some eigenvector estimate to return. Its
    cost is ~4 block products, i.e. ~0.1-0.2 s at N = 4096.

    Parameters
    ----------
    A : (N, N) Hermitian. X : (N, b) initial block. budget : seconds.

    Returns
    -------
    w : (b,) Ritz values. X : (N, b) Ritz vectors. iters : total LOBPCG iterations. chunks : number of chunks.
    """
    t0 = time.perf_counter()
    deadline = t0 + budget
    n, iters, chunks, per_it = CHUNK_FIRST, 0, 0, None
    w = None
    with warnings.catch_warnings():             # LOBPCG warns when it stops before tol; that is intended here
        warnings.simplefilter("ignore")
        while True:
            t = time.perf_counter()
            w, X = lobpcg(A, X, largest=False, tol=1e-10, maxiter=n)
            dt = time.perf_counter() - t
            iters += n
            chunks += 1
            est = dt / (n + 1)                  # +1: the restart (initial A @ X, Rayleigh-Ritz) ~ one iteration
            per_it = est if per_it is None else max(est, 0.5 * per_it + 0.5 * est)   # react fast to slowdowns
            fits = int((deadline - time.perf_counter()) / per_it) - 1
            if fits < CHUNK_MIN:
                break
            n = min(CHUNK_MAX, fits)
    return np.asarray(w), X, iters, chunks


def spectral_start(param, budget, rng, k=4, n_mix=8, block=None, method="auto", keep=None):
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
    keep : optional list. If given, every candidate is appended to it as (f, label, x), so a caller can start
        more local runs from the runners-up (model_v0_1 pipeline, leftover-time exploration, E10). Default None:
        the behaviour of stage 1 (D9) is unchanged.

    Returns
    -------
    x : (N,) unimodular complex vector, the best candidate.
    info : dict for the experiment logs. Keys: method, eigenvalue estimates, f of every candidate, the chosen
        candidate, time spent.
    """
    t0 = time.perf_counter()
    A = param.A
    # 10% of the budget is kept for evaluating the candidates: one block product with k + n_mix + 1 columns,
    # about 2 LOBPCG iterations' worth.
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
    if keep is not None:
        keep.extend((float(f[i]), labels[i], Xc[:, i].copy()) for i in range(Xc.shape[1]))
    info = {"init": "spectral", "eig_method": how, "ritz": [float(v) for v in w],
            "f_cands": dict(zip(labels, map(float, f))), "chosen": labels[j], "f_start": float(f[j]),
            "t_init": time.perf_counter() - t0}
    return Xc[:, j].copy(), info
