"""Finite-difference check of core.grad_theta on A_1 (N=64).

f(theta) = x^H A x / N with x = e^{i theta};  grad_theta f = (2/N) Im(conj(x) * (A x)).
Central differences (f(theta + h e_n) - f(theta - h e_n)) / (2h) for every n, in double precision, at x0 and at
random points.  Reported: max_n |g_n - fd_n| / max(max_n |fd_n|, 1e-12)  (relative to the gradient's scale), and the
same with the gradient evaluated in complex64 (as the baselines do).

    python3 experiments/check_gradient.py [A_1.npz] [--points 5] [--h 1e-6]
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(1, os.path.join(HERE, "..", "..", "radar_package"))
import problem
from core import grad_theta

ap = argparse.ArgumentParser()
ap.add_argument("name", nargs="?", default="A_1.npz")
ap.add_argument("--points", type=int, default=5)
ap.add_argument("--h", type=float, default=1e-6)
a = ap.parse_args()
p = problem.load(os.path.join(HERE, "..", "..", "radar_package", "public", a.name))
N, A = p.N, p.A
A32 = A.astype(np.complex64)
f = lambda th: p.objective(np.exp(1j * th))
rng = np.random.default_rng(0)
points = [("x0", np.angle(p.x0))] + [(f"random {k}", rng.uniform(-np.pi, np.pi, N)) for k in range(a.points)]
worst64 = worst32 = 0.0
for label, th in points:
    x = np.exp(1j * th)
    g = grad_theta(x, A @ x, N)
    x32 = x.astype(np.complex64)
    g32 = grad_theta(x32, A32 @ x32, N).astype(float)
    fd = np.empty(N)
    for n in range(N):
        e = np.zeros(N); e[n] = a.h
        fd[n] = (f(th + e) - f(th - e)) / (2 * a.h)
    scale = max(np.abs(fd).max(), 1e-12)
    r64 = np.abs(g - fd).max() / scale
    r32 = np.abs(g32 - fd).max() / scale
    worst64, worst32 = max(worst64, r64), max(worst32, r32)
    print(f"{label:9s} f={f(th):+.6f} |grad|max={scale:.3e}  rel.err complex128 {r64:.2e}  complex64 {r32:.2e}")
print(f"max relative error over {len(points)} points: complex128 {worst64:.2e}, complex64 {worst32:.2e} (h={a.h})")
