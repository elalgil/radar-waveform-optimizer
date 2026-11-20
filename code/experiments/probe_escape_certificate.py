"""V4 probe: is the point where L-BFGS gets stuck a true local trap, and where are the escape directions?

    python experiments/probe_escape_certificate.py [instances...]     (default B_1 C_1), from code/

Theory (Boumal 2015, arXiv 1506.00575, Thm 3.3 / Cor. 3.10; complex form derived for our problem): at a point
x with |x_n| = 1, set y_n = Re(conj(x_n) (A x)_n) (the KKT multipliers) and S = A - Diag(y).
  * S PSD           -> x is a global minimizer (the E4 certificate on type A).
  * lambda_min(S) < 0 -> x is not global, and the eigenvector u of lambda_min(S) gives a strict-descent direction
    in the rank-2 relaxation: Y = [x, t u] (rows renormalized) lowers tr(A Y Y^H) for small t. This is the
    "Riemannian staircase" escape step.
  * f* >= sum(y)/N + lambda_min(S) always (a certified lower bound).

Setup: spectral start (1.3 s), then L-BFGS with the complex128 continuation (run_lbfgs double_on_stall,
stop_on_stall), so the point is a converged local minimum. Then a dense subset eigh of S for the 5 lowest
eigenpairs (offline, ~2 s at N = 2048), and how concentrated the escape vector is (the share of |u|^2 held by the
10% largest samples). Output: printed log (redirect it to results/probe_escape_certificate.log).
"""
import os
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402
from improved_baseline.init_spectral import spectral_start  # noqa: E402
from model_v0_1.local_lbfgs import run_lbfgs  # noqa: E402


def main():
    for name in sys.argv[1:] or ["B_1.npz", "C_1.npz"]:
        p = problem.load(os.path.join(PKG, "public", name))
        A, N = p.A, p.N
        x0, _ = spectral_start(p, 1.3, np.random.default_rng(0))
        b = run_lbfgs(p, 20.0, x_init=x0, double_on_stall=True, stop_on_stall=True)
        x = b.x.astype(complex)
        Ax = A @ x
        f = float(np.real(np.vdot(x, Ax))) / N
        y = np.real(np.conj(x) * Ax)
        g = float(np.linalg.norm(2 * np.imag(np.conj(x) * Ax) / N))
        t = time.perf_counter()
        w, U = sla.eigh(A - np.diag(y), subset_by_index=[0, 4])
        te = time.perf_counter() - t
        lb = (y.sum() + N * w[0]) / N
        s = np.sort(np.abs(U[:, 0]) ** 2)[::-1]
        print(f"{name}: f*={f:.6f} |grad|={g:.1e} lambda_min(S)={w[0]:.4e} 5 lowest={np.round(w, 4).tolist()} "
              f"certified lower bound={lb:.6f} escape vector: top 10% samples hold {100 * s[:N // 10].sum():.0f}% "
              f"of its energy (eigh {te:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
