"""Shared helpers: the clock, the best-so-far tracker, and the objective/gradient on the phases.

Every solver in this folder follows the same rules:
  * time is measured from the call to solver(param, max_time);
  * it returns by `deadline_frac * max_time` (0.9 by default);
  * it always keeps the best feasible x seen so far (|x_n| = 1) and returns that one.
"""
import time

import numpy as np


class Clock:
    """Wall clock started at the solver call. `left()` is the time until our own deadline."""

    def __init__(self, max_time, frac=0.9, t0=None):
        self.t0 = time.perf_counter() if t0 is None else t0
        self.deadline = frac * max_time

    def elapsed(self):
        return time.perf_counter() - self.t0

    def left(self):
        return self.deadline - self.elapsed()


class Best:
    """Best feasible point seen so far, plus a history of (elapsed time, best value) for plots."""

    def __init__(self, clock, N):
        self.clock = clock
        self.N = N
        self.f = np.inf
        self.x = None
        self.hist = []          # list of (t, f_best)

    def offer(self, x, f):
        """x must already be unimodular, f its exact objective."""
        if f < self.f:
            self.f = float(f)
            self.x = np.array(x, dtype=complex, copy=True)
        self.hist.append((self.clock.elapsed(), self.f))


def phase(y):
    """Entry-wise projection onto |x_n| = 1 (0 -> 1), as in problem.project."""
    r = np.abs(y)
    out = np.ones_like(y)
    nz = r > 0
    out[nz] = y[nz] / r[nz]
    return out


def fval(x, Ax, N):
    """f(x) = x^H A x / N, given A x."""
    return float(np.real(np.vdot(x, Ax))) / N


def grad_theta(x, Ax, N):
    """Gradient of f(e^{i theta}) w.r.t. theta: d/d theta_n x^H A x = 2 Im(conj(x_n) (A x)_n)."""
    return (2.0 / N) * np.imag(np.conj(x) * Ax)
