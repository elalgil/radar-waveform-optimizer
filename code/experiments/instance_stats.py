"""Per-instance statistics: sizes, spectrum, matvec cost (single thread), x0 objective."""
import os, sys, time, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import scipy.linalg as sla
from scipy.sparse.linalg import eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", "..", "radar_package"))
sys.path.insert(0, PKG)
import problem


def timeit(fn, reps=5):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


rows = {}
names = sys.argv[1:] or sorted(f for f in os.listdir(os.path.join(PKG, "public")) if f.endswith(".npz"))
for name in names:
    t = time.perf_counter()
    p = problem.load(os.path.join(PKG, "public", name))
    tload = time.perf_counter() - t
    N = p.N
    A = p.A
    A64 = A.astype(np.complex64)
    x = p.x0
    x64 = x.astype(np.complex64)
    X8 = np.exp(2j * np.pi * np.random.rand(N, 8))
    r = dict(N=N, K=p.K, J=p.J, kind=str(p.kind), load_s=round(tload, 2),
             f_x0=p.objective(x), trace_over_N=float(np.real(np.trace(A))) / N)
    r["mv128_ms"] = 1e3 * timeit(lambda: A @ x)
    r["mv64_ms"] = 1e3 * timeit(lambda: A64 @ x64)
    r["mm8_128_ms"] = 1e3 * timeit(lambda: A @ X8, 3)
    t = time.perf_counter(); lmax = eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]
    r["eigsh_max_s"] = time.perf_counter() - t
    r["lam_max"] = float(lmax)
    if True:   # offline only: full spectrum (N=4096 takes ~1 min; eigsh SA / shift-invert are far slower here)
        t = time.perf_counter(); w = sla.eigvalsh(A); r["eigh_s"] = time.perf_counter() - t
        r["lam_min"] = float(w[0])
        r["n_neg"] = int((w < 0).sum())
        r["frac_eig_below_1e-3"] = float((w < 1e-3).mean())
        r["frac_eig_below_1e-2"] = float((w < 1e-2).mean())
    else:
        t = time.perf_counter(); lmin = eigsh(A, k=1, sigma=-1.0, which="LM", return_eigenvectors=False)[0]  # shift-invert: SA is very slow (clustered spectrum)
        r["eigsh_min_s"] = time.perf_counter() - t
        r["lam_min"] = float(lmin)
    rows[name] = r
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    out = os.path.join(HERE, "..", "results", "instance_stats.json")
    old = json.load(open(out)) if os.path.exists(out) else {}
    old.update(rows)
    json.dump(old, open(out, "w"), indent=1)
