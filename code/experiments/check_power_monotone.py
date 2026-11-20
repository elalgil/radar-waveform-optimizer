"""Check of the power-method baseline (baselines.run_power) after the eigsh change (tol=1e-3, lam *= 1.01):

  1. lam (the loose, inflated estimate) >= lambda_max(A) (computed with the default, full-precision eigsh);
  2. the objective never increases across iterations.  Every iterate is re-evaluated in double precision with the
     original complex128 A (the solver itself runs in complex64).

    python3 experiments/check_power_monotone.py B_1.npz C_1.npz D_1.npz --iters 300
"""
import argparse, os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from scipy.sparse.linalg import eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(1, os.path.join(HERE, "..", "..", "radar_package"))
import problem
from baselines import lam_max_upper, run_power

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--iters", type=int, default=300)
a = ap.parse_args()
for name in a.names:
    p = problem.load(os.path.join(HERE, "..", "..", "radar_package", "public", name))
    t = time.perf_counter(); lam_exact = float(eigsh(p.A, k=1, which="LA", return_eigenvectors=False)[0])
    t_exact = time.perf_counter() - t
    A32 = p.A.astype(np.complex64)
    t = time.perf_counter(); lam = lam_max_upper(A32); t_loose = time.perf_counter() - t
    fs = []
    run_power(p, 1e9, callback=lambda x: fs.append(p.objective(x.astype(complex))), max_iter=a.iters)
    fs = np.array(fs)
    d = np.diff(fs)
    worst = float(d.max())
    print(f"{name}: lam_max exact {lam_exact:.6f} ({t_exact:.2f}s) | loose*1.01 {lam:.6f} ({t_loose:.2f}s) "
          f"| lam >= lam_max: {lam >= lam_exact} | {len(fs)} iterates, f {fs[0]:.6f} -> {fs[-1]:.6f} | "
          f"increases: {(d > 0).sum()} (max increase {max(worst, 0):.2e}, rel {max(worst, 0) / abs(fs[-1]):.1e})",
          flush=True)
