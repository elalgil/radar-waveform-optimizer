"""Helpers shared by the model v0.1 modules: time budgets inside one solver call, and merging results.

Why a SubClock: the pipeline splits one call (one `core.Clock`, deadline 0.9 * max_time) into stages: the
portfolio, the exploration, the local solver and the polish. Every local solver in this repo stops when
`clock.left() <= 0`, so giving a stage its own budget is just a matter of passing an object with the same two
methods (`elapsed`, `left`) whose `left()` ends at the stage's end. `elapsed()` stays the time since the solver
call, so the histories of all stages share one time axis (needed for the objective-vs-time plots).
"""
import time

import numpy as np

from core import Best


class SubClock:
    """A budget of `seconds` inside a parent clock: left() = min(parent.left(), time until this budget ends)."""

    def __init__(self, parent, seconds):
        self.parent = parent
        self.t0 = parent.t0
        self.deadline = parent.deadline
        self.end = time.perf_counter() + max(0.0, seconds)

    def elapsed(self):
        return self.parent.elapsed()

    def left(self):
        return min(self.parent.left(), self.end - time.perf_counter())


def merge_best(clock, N, parts):
    """One `core.Best` from several stage results: the best point overall, and one history on one time axis.

    parts : list of core.Best (any of them may be None or empty). The merged history is sorted by time and made
    monotone (running minimum), so it reads as "best value found so far by the whole pipeline".

    This runs *after* the solver's deadline, so it must be cheap. On type A a stage can record 300k history
    entries, and merging them in full took ~0.1 s (V3: returns at 4.56-4.61 s against a 4.5 s deadline). Each
    history is therefore thinned to at most `keep` points (always keeping the first and the last) before merging.
    """
    keep = 500
    out = Best(clock, N)
    hist = []
    for b in parts:
        if b is None or b.x is None:
            continue
        if b.f < out.f:
            out.f, out.x = b.f, b.x
        h = b.hist
        if len(h) > keep:
            step = len(h) / (keep - 1)
            h = [h[int(i * step)] for i in range(keep - 1)] + [h[-1]]
        hist.extend(h)
    hist.sort(key=lambda h: h[0])
    fmin = np.inf
    for t, f in hist:
        fmin = min(fmin, f)
        out.hist.append((t, fmin))
    return out


def as_c64(A):
    """complex64 copy of A (one pass over A; ~0.1 s at N = 4096). Matvecs are memory-bound, so single precision
    is ~2x faster (D11). Made inside the timed call, once per pipeline, and passed to every stage."""
    return np.ascontiguousarray(A, dtype=np.complex64)
