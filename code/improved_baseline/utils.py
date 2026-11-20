"""Small helpers shared by the initialization methods.

All functions work on blocks of vectors (the columns of an N x m matrix), because one block product A @ X is
much cheaper than m separate matvecs: BLAS-3 instead of BLAS-2. Evaluating many candidate starting points
at once is therefore almost free compared with evaluating them one by one.
"""
import time

import numpy as np


def random_complex(rng, shape):
    """Standard circular complex Gaussian entries, CN(0, 1): real and imaginary parts have variance 1/2."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)


def column_objectives(A, X):
    """f(x_j) = x_j^H A x_j / N for every column x_j of X (N x m), with one block product.

    The columns must already be unimodular for these to be values of the real objective.
    """
    N = A.shape[0]
    return np.real(np.sum(np.conj(X) * (A @ X), axis=0)) / N


def rownorm(V):
    """Scale every row of V to unit Euclidean norm (rows equal to zero become e_1).

    The row norms play the role of |x_n| in the rank-r relaxation: X = V V^H has diagonal X_nn = ||V[n, :]||^2.
    """
    r = np.linalg.norm(V, axis=1, keepdims=True)
    out = V / np.where(r > 0, r, 1.0)
    zero = r[:, 0] == 0
    if np.any(zero):
        out[zero] = 0.0
        out[zero, 0] = 1.0
    return out


def time_block_product(A, X):
    """Wall time of one product A @ X, in seconds. Used to turn a time budget into an iteration count."""
    t = time.perf_counter()
    A @ X
    return time.perf_counter() - t
